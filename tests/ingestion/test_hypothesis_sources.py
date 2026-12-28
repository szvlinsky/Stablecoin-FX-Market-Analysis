"""Źródła do testów hipotez: kursy oficjalne, dane MFW, Boliwia i P2P."""

import io
import json
import zipfile
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import pytest

from fxstable.config import Settings
from fxstable.ingestion.http import NotFoundError
from fxstable.ingestion.sources import bolivia, fixings, imf, p2p

NOW = datetime(2026, 1, 12, 15, 0, tzinfo=UTC)


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


# --- Kursy oficjalne --------------------------------------------------------------------


def ecb_zip(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("eurofxref-hist.csv", text)
    return buffer.getvalue()


def test_ecb_rates_carry_the_concertation_time_in_winter_and_summer() -> None:
    text = "Date,USD,TRY,\n2025-07-15,1.17,47.0,\n2025-01-15,1.03,N/A,\n2016-01-04,1.09,3.2,\n"
    rows = fixings.parse_ecb(ecb_zip(text), ["USD", "TRY"], date(2017, 1, 1))
    by_key = {(r["quote_ccy"], r["date"]): r for r in rows}
    assert set(by_key) == {
        ("USD", date(2025, 7, 15)), ("TRY", date(2025, 7, 15)), ("USD", date(2025, 1, 15)),
    }  # fmt: skip
    summer, winter = by_key["TRY", date(2025, 7, 15)], by_key["USD", date(2025, 1, 15)]
    assert summer["quoted_to_utc"] == utc(2025, 7, 15, 12, 10)  # 14:10 we Frankfurcie
    assert winter["quoted_to_utc"] == utc(2025, 1, 15, 13, 10)
    assert winter["available_at_utc"] == utc(2025, 1, 15, 15, 0)
    with pytest.raises(ValueError, match="brak waluty XXX"):
        fixings.parse_ecb(ecb_zip(text), ["XXX"], date(2017, 1, 1))


def test_ptax_window_ends_with_the_last_poll_and_never_after_publication() -> None:
    def record(stamp: str) -> dict[str, Any]:
        return {"cotacaoCompra": 5.0, "cotacaoVenda": 5.2, "dataHoraCotacao": stamp}

    stamps = ["2025-12-23 14:30:00.5", "2025-12-24 11:05:00"]  # opóźniona publikacja i Wigilia
    late, short = fixings.parse_ptax({"value": [record(stamp) for stamp in stamps]})
    assert late["value"] == pytest.approx(5.1)
    assert (late["quoted_from_utc"], late["quoted_to_utc"]) == (
        utc(2025, 12, 23, 13, 0),
        utc(2025, 12, 23, 16, 10),
    )
    assert late["available_at_utc"].replace(microsecond=0) == utc(2025, 12, 23, 17, 30)
    assert short["quoted_to_utc"] == short["available_at_utc"] == utc(2025, 12, 24, 14, 5)


def test_trm_is_dated_by_the_day_of_trading_not_by_the_day_of_validity() -> None:
    (row,) = fixings.parse_trm([{"valor": "4100.5", "vigenciadesde": "2026-01-09T00:00:00.000"}])
    assert row["date"] == date(2026, 1, 8)
    assert (row["quoted_from_utc"], row["quoted_to_utc"]) == (
        utc(2026, 1, 8, 12, 30),
        utc(2026, 1, 8, 18, 0),
    )
    assert row["available_at_utc"] == utc(2026, 1, 9, 5, 0)


def test_nbp_history_is_split_into_ranges_and_an_empty_range_is_not_an_error(
    make_settings: Callable[..., Settings],
) -> None:
    urls: list[str] = []

    def fetch_json(url: str, params: Mapping[str, str] | None = None) -> Any:
        urls.append(url)
        if url.endswith("2025-10-03/"):
            return {"rates": [{"effectiveDate": "2025-07-15", "mid": 3.65}]}
        raise NotFoundError("HTTP 404")  # NBP: w zakresie nie ma ani jednej tabeli

    settings = make_settings(ingest={"history_start": "2025-07-03"}, sample={"start": "2026-01-05"})
    jobs = fixings.plan(
        settings, now=NOW, fetch_json=fetch_json, fetch_bytes=lambda url, params: b""
    ).jobs
    output = next(j for j in jobs if j.label == "nbp").fetch(None)
    assert [url.split("/nbp/")[1] for url in urls] == [
        "2025-07-03/2025-10-03/",
        "2025-10-04/2026-01-04/",
        "2026-01-05/2026-01-12/",
    ]
    assert [(r["date"], r["value"]) for r in output.rows] == [(date(2025, 7, 15), 3.65)]
    assert output.rows[0]["quoted_to_utc"] == utc(2025, 7, 15, 9, 0)  # 11:00 w Warszawie


@pytest.mark.parametrize(
    "parse", [fixings.parse_ptax, fixings.parse_nbp, fixings.parse_trm], ids=["ptax", "nbp", "trm"]
)
def test_fixings_reject_unexpected_format(parse: Callable[[Any], Any]) -> None:
    with pytest.raises(ValueError, match="nieoczekiwany format"):
        parse({"value": [{"oops": 1}], "rates": [{"oops": 1}]})


# --- MFW --------------------------------------------------------------------------------


def series(indicator: str, body: str) -> str:
    return f'<Series CURRENCY="ARS" COUNTRY="ARG" INDICATOR="{indicator}">{body}</Series>'


def test_cper_joins_indicators_and_is_known_a_month_after_the_month_ends() -> None:
    premium = '<Obs TIME_PERIOD="2024-M11" OBS_VALUE="50.5"/><Obs TIME_PERIOD="2024-M12"/>'
    rate = '<Obs TIME_PERIOD="2024-M11" OBS_VALUE="1000"/>'
    (row,) = imf.parse_cper(series("BIT_SHD_PT", premium) + series("XDC_USD_RT", rate))
    assert (row["currency"], row["country"], row["month"]) == ("ARS", "ARG", date(2024, 11, 1))
    assert (row["premium_pct"], row["official_rate"], row["parallel_rate"]) == (50.5, 1000.0, None)
    assert row["available_at_utc"] == utc(2025, 1, 1)
    with pytest.raises(ValueError, match="nieznany wskaźnik"):
        imf.parse_cper(series("NEW", premium))
    with pytest.raises(ValueError, match="bez obserwacji"):
        imf.parse_cper("<html></html>")


def test_openness_index_is_known_long_after_its_year() -> None:
    buffer = io.BytesIO()
    frame = pd.DataFrame({"ccode": ["ARG", "POL"], "year": [2021, 2021], "ka_open": [0.0, None]})
    frame.to_stata(buffer, write_index=False)
    (row,) = imf.parse_kaopen(buffer.getvalue())
    assert (row["country"], row["year"], row["openness"]) == ("ARG", date(2021, 1, 1), 0.0)
    assert row["available_at_utc"] == utc(2023, 7, 1)


# --- Boliwia ----------------------------------------------------------------------------

OFFERS = """timestamp,low,high,median,vwap,naive
2026-01-08T10:00:00-04:00,9.0,9.9,9.5,9.6,
2026-01-09T10:00:00-04:00,9.0,9.9,9.7,,
"""


def bolivian_files(url: str, params: Mapping[str, str] | None = None) -> str:
    if "/binance/" in url:
        return OFFERS
    value = "9.8" if "/oficial/" in url else "9.1"
    return f"timestamp,value\n2025-11-30,6.9\n2026-01-09,{value}\n"


def test_bolivian_offers_and_rate_have_the_moment_they_became_known(
    make_settings: Callable[..., Settings],
) -> None:
    plan = bolivia.plan(make_settings(), now=NOW, fetch_text=bolivian_files)
    jobs = {j.label: j for j in plan.jobs}
    offers = jobs["P2P BOB buy"].fetch(None).rows
    assert [(r["time_utc"], r["median"], r["vwap"]) for r in offers] == [
        (utc(2026, 1, 8, 14), 9.5, 9.6),
        (utc(2026, 1, 9, 14), 9.7, None),
    ]
    fresh = jobs["P2P BOB sell"].fetch(utc(2026, 1, 9)).rows
    assert [r["side"] for r in fresh] == ["sell"]
    rates = jobs["kurs BCB"].fetch(None).rows
    # kurs z 30.11.2025 to jeszcze stały kurs sprzed publikacji referencyjnej; pliki dają dwie
    # wartości na 9.01, a zapisywana jest ostatnia (kurs oficjalny)
    assert [(r["date"], r["value"]) for r in rates] == [
        (date(2026, 1, 9), 9.1),
        (date(2026, 1, 9), 9.8),
    ]
    assert rates[-1]["quoted_from_utc"] == utc(2026, 1, 8, 4)
    assert rates[-1]["available_at_utc"] == rates[-1]["quoted_to_utc"] == utc(2026, 1, 9, 4)


@pytest.mark.parametrize("parse", [lambda t: bolivia.parse_side(t, "buy"), bolivia.parse_rate])
def test_bolivia_rejects_unexpected_format(parse: Callable[[str], Any]) -> None:
    with pytest.raises(ValueError, match="nieoczekiwany format"):
        parse("a,b\n1,2\n")


# --- P2P --------------------------------------------------------------------------------


def advert(price: str) -> dict[str, Any]:
    return {
        "adv": {
            "price": price, "tradableQuantity": "100", "minSingleTransAmount": "1000",
            "maxSingleTransAmount": "50000", "advNo": "secret-number",
        },
        "advertiser": {"nickName": "secret-name", "userType": "merchant", "monthOrderCount": 12},
    }  # fmt: skip


def test_p2p_snapshot_ranks_offers_and_never_stores_identities(
    make_settings: Callable[..., Settings],
) -> None:
    pages: list[tuple[str, int]] = []

    def post_json(url: str, body: Mapping[str, Any]) -> Any:
        pages.append((body["tradeType"], body["page"]))
        full = body["tradeType"] == "BUY" and body["page"] == 1
        return {"data": [advert("1750.5")] * (p2p.PAGE_ROWS if full else 3)}

    jobs = p2p.plan(
        make_settings(), now=NOW, fetch_json=lambda url, params: {}, post_json=post_json
    ).jobs
    rows = next(j for j in jobs if j.dataset.name == "p2p_ads").fetch(None).rows
    assert pages == [("BUY", 1), ("BUY", 2), ("SELL", 1)]  # niepełna strona kończy pobieranie
    buy = [r for r in rows if r["side"] == "buy"]
    assert [r["rank"] for r in buy] == list(range(1, p2p.PAGE_ROWS + 4))
    assert buy[0]["price"] == 1750.5 and buy[0]["merchant"] is True
    assert "secret" not in json.dumps(rows, default=str)


def test_p2p_daily_series_and_platform_quotes(make_settings: Callable[..., Settings]) -> None:
    quoted = int(utc(2026, 1, 12, 14, 58).timestamp())

    def fetch_json(url: str, params: Mapping[str, str] | None = None) -> Any:
        if url.endswith("/yadio/ARS"):
            return [{"date": "01/11/2026", "rate": 1500}, {"date": "01/12/2026", "rate": 1510}]
        assert url.endswith("/USDT/ARS/1")
        return {
            "binancep2p": {"ask": 1760, "bid": 1735, "time": quoted},
            "ripio": {"ask": 1755, "bid": 1740, "time": quoted},
        }

    jobs = {
        j.dataset.name: j
        for j in p2p.plan(
            make_settings(), now=NOW, fetch_json=fetch_json, post_json=lambda url, body: {}
        ).jobs
    }
    daily = jobs["p2p_prices"].fetch(None)
    assert [r["median"] for r in daily.rows] == [1500.0]  # dzisiejsza średnia jeszcze niepełna
    assert daily.notes == {"dropped_unavailable": 1}
    venues = jobs["p2p_venues"].fetch(None).rows
    assert [(r["venue"], r["p2p"]) for r in venues] == [("binancep2p", True), ("ripio", False)]
    assert venues[0]["quoted_utc"] == utc(2026, 1, 12, 14, 58) and venues[0]["time_utc"] == NOW


def test_p2p_rejects_unexpected_format() -> None:
    with pytest.raises(ValueError, match="Yadio"):
        p2p.parse_yadio([{"oops": 1}], "ARS")
    with pytest.raises(ValueError, match="CriptoYa"):
        p2p.parse_criptoya(["oops"], "ARS", NOW)
