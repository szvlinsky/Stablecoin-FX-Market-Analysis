from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import pytest

from fxstable.config import Settings
from fxstable.ingestion.sources import argentina, bis, bluelytics, defillama, fred, yahoo_fx

NOW = datetime(2026, 1, 12, 15, 0, tzinfo=UTC)


class FakeJson:
    """Atrapa klienta HTTP: odpowiedzi wg końcówki adresu, zapisuje wywołania."""

    def __init__(self, responses: Mapping[str, Any]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, Mapping[str, str] | None]] = []

    def __call__(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        self.calls.append((url, params))
        for suffix, payload in self.responses.items():
            if url.endswith(suffix):
                return payload
        raise AssertionError(f"nieoczekiwany adres {url}")


# --- Yahoo FX ---------------------------------------------------------------------------


def test_parse_ticker() -> None:
    assert yahoo_fx.parse_ticker("USDTRY=X") == ("USDTRY", "USD", "TRY")
    assert yahoo_fx.parse_ticker("EURUSD=X") == ("EURUSD", "EUR", "USD")
    with pytest.raises(ValueError, match="format tickera"):
        yahoo_fx.parse_ticker("^VIX")


def test_yahoo_job_drops_today_and_sets_available_at(
    make_settings: Callable[..., Settings],
) -> None:
    seen: list[tuple[str, date, date]] = []

    def download(ticker: str, start: date, end: date) -> list[yahoo_fx.Bar]:
        seen.append((ticker, start, end))
        return [
            (date(2026, 1, 9), 30.0, 31.0, 29.5, 30.5),
            (date(2026, 1, 12), 30.5, 31.5, 30.0, 31.0),  # dzisiejszy, niedomknięty kurs
        ]

    plan = yahoo_fx.plan(make_settings(), now=NOW, download=download)
    job = next(j for j in plan.jobs if j.label == "USDTRY=X")
    output = job.fetch(None)
    assert [r["date"] for r in output.rows] == [date(2026, 1, 9)]
    assert output.rows[0]["available_at_utc"] == datetime(2026, 1, 10, tzinfo=UTC)
    assert output.rows[0]["quote_ccy"] == "TRY"
    assert output.notes == {"dropped_unavailable": 1}
    assert seen[0][1] == date(2026, 1, 1)  # history_start, bo brak zapisanych danych
    assert job.partition == {"pair": "USDTRY"}


def test_yahoo_incremental_start_uses_since(make_settings: Callable[..., Settings]) -> None:
    starts: list[date] = []

    def download(ticker: str, start: date, end: date) -> list[yahoo_fx.Bar]:
        starts.append(start)
        return []

    plan = yahoo_fx.plan(make_settings(), now=NOW, download=download)
    plan.jobs[0].fetch(datetime(2026, 1, 7, tzinfo=UTC))
    assert starts == [date(2026, 1, 7)]


def test_yahoo_hourly_bars_are_known_after_they_close(
    make_settings: Callable[..., Settings],
) -> None:
    starts: list[date | None] = []
    london = timezone(timedelta(hours=1))

    def hourly(ticker: str, start: date | None) -> list[yahoo_fx.HourBar]:
        starts.append(start)
        opened = [datetime(2026, 1, 12, hour, tzinfo=london) for hour in (14, 15)]
        return [(moment, 30.0, 31.0, 29.5, 30.5) for moment in opened]

    settings = make_settings(yahoo_fx={"hourly": ["TRY"]})

    def fetch(now: datetime, since: datetime | None) -> list[dict[str, Any]]:
        plan = yahoo_fx.plan(settings, now=now, download=lambda t, s, e: [], download_hourly=hourly)
        return next(j for j in plan.jobs if j.label.endswith(" 1h")).fetch(since).rows

    rows = fetch(NOW, None)
    assert [r["open_time_utc"].hour for r in rows] == [13, 14]  # czas źródła -> UTC
    assert rows[1]["available_at_utc"] == NOW
    assert len(fetch(NOW - timedelta(minutes=1), NOW)) == 1  # druga świeca jeszcze trwa
    assert starts == [None, NOW.date()]  # bez zapisanej historii: wszystko, co Yahoo oddaje


def test_yahoo_plan_reports_invalid_ticker(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings(yahoo_fx={"tickers": {"VIX": "^VIX"}})
    plan = yahoo_fx.plan(settings, now=NOW, download=lambda t, s, e: [])
    assert all(j.label != "^VIX" for j in plan.jobs)
    assert "yahoo_fx:VIX" in plan.errors


def test_yahoo_weekend_bars_are_dropped() -> None:
    friday, saturday = date(2026, 1, 9), date(2026, 1, 10)
    bars = [(friday, 1.0, 1.0, 1.0, 1.0), (saturday, 1.0, 1.0, 1.0, 1.0)]
    assert [r["date"] for r in yahoo_fx.bars_to_rows("USDTRY=X", bars)] == [friday]


# --- Bluelytics -------------------------------------------------------------------------

BLUELYTICS_PAYLOAD = [
    {"date": "2026-01-09", "source": "Blue", "value_sell": 1500.0, "value_buy": 1480.0},
    {"date": "2026-01-09", "source": "Oficial", "value_sell": 1400.0, "value_buy": 1380.0},
    {"date": "2026-01-09", "source": "Blue Euro", "value_sell": 1700.0, "value_buy": 1650.0},
    {"date": "2026-01-12", "source": "Blue", "value_sell": 1510.0, "value_buy": 1490.0},
]


def test_bluelytics_keeps_oficial_and_blue_and_drops_unavailable(
    make_settings: Callable[..., Settings],
) -> None:
    fetch_json = FakeJson({"evolution.json": BLUELYTICS_PAYLOAD})
    (job,) = bluelytics.plan(make_settings(), now=NOW, fetch_json=fetch_json).jobs
    output = job.fetch(None)
    assert sorted((r["rate_type"], r["date"]) for r in output.rows) == [
        ("blue", date(2026, 1, 9)),
        ("oficial", date(2026, 1, 9)),
    ]
    assert output.notes == {"dropped_unavailable": 1}


@pytest.mark.parametrize("payload", [[], {"oops": 1}, [{"date": "2026-01-09", "source": "Blue"}]])
def test_bluelytics_rejects_unexpected_format(payload: Any) -> None:
    with pytest.raises(ValueError, match="Bluelytics"):
        bluelytics.parse_evolution(payload)


# --- DeFiLlama --------------------------------------------------------------------------

LISTING = {
    "peggedAssets": [
        {"id": "1", "symbol": "USDT", "circulating": {"peggedUSD": 180e9}},
        {"id": "2", "symbol": "USDC", "circulating": {"peggedUSD": 70e9}},
        {"id": "99", "symbol": "USDC", "circulating": {"peggedUSD": 1e6}},
    ]
}


def chart(day: date, value: float) -> dict[str, Any]:
    stamp = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
    return {"date": str(stamp), "totalCirculatingUSD": {"peggedUSD": value}}


def test_defillama_resolves_symbol_to_largest_asset() -> None:
    assert defillama.resolve_stablecoin_id(LISTING, "usdc") == "2"
    with pytest.raises(ValueError, match="brak stablecoina"):
        defillama.resolve_stablecoin_id(LISTING, "XYZ")


def test_defillama_jobs_cover_total_and_symbols_and_cache_ids(
    make_settings: Callable[..., Settings],
) -> None:
    payload = [chart(date(2026, 1, 9), 3.0e11), chart(date(2026, 1, 12), 3.1e11)]
    fetch_json = FakeJson({"/stablecoins": LISTING, "/stablecoincharts/all": payload})
    plan = defillama.plan(make_settings(), now=NOW, fetch_json=fetch_json)
    assert [j.label for j in plan.jobs] == ["total", "USDT", "USDC"]

    total = plan.jobs[0].fetch(None)
    assert fetch_json.calls[-1] == ("https://example.test/stablecoincharts/all", None)
    assert [r["date"] for r in total.rows] == [date(2026, 1, 9)]  # 12.01 jeszcze niedostępne

    usdc = plan.jobs[2]
    usdc.fetch(None)
    usdc.fetch(None)
    listing_calls = [c for c in fetch_json.calls if c[0].endswith("/stablecoins")]
    assert len(listing_calls) == 1  # id pobrane raz
    assert fetch_json.calls[-1][1] == {"stablecoin": "2"}


def test_defillama_chain_jobs_use_chain_endpoint(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(defillama={"chains": ["Tron"], "chain_symbols": ["USDT"]})
    fetch_json = FakeJson(
        {"/stablecoins": LISTING, "/stablecoincharts/Tron": [chart(date(2026, 1, 9), 6.0e10)]}
    )
    plan = defillama.plan(settings, now=NOW, fetch_json=fetch_json)
    job = plan.jobs[-1]
    assert job.label == "USDT_TRON"
    out = job.fetch(None)
    assert fetch_json.calls[-1] == (
        "https://example.test/stablecoincharts/Tron",
        {"stablecoin": "1"},
    )
    assert out.rows[0]["series"] == "USDT_TRON"


def test_defillama_rejects_unexpected_chart_format() -> None:
    with pytest.raises(ValueError, match="DeFiLlama"):
        defillama.parse_chart("total", [{"date": "x"}])


# --- FRED -------------------------------------------------------------------------------


def test_fred_parses_values_and_skips_missing() -> None:
    payload = {
        "observations": [
            {"date": "2026-01-05", "value": "14.2"},
            {"date": "2026-01-06", "value": "."},
        ]
    }
    (row,) = fred.parse_observations("VIXCLS", payload, "daily")
    assert row["value"] == 14.2
    assert row["available_at_utc"] == datetime(2026, 1, 7, tzinfo=UTC)


@pytest.mark.parametrize(
    ("day", "release", "known"),
    [
        (date(2026, 1, 9), "daily", date(2026, 1, 13)),  # piątek: wydanie w poniedziałek
        (date(2026, 1, 16), "daily", date(2026, 1, 21)),  # poniedziałek 19.01 to święto w USA
        (date(2026, 1, 6), "monday", date(2026, 1, 13)),  # tydzień 5-9.01: wydanie H.10 12.01
        (date(2026, 1, 9), "monday", date(2026, 1, 13)),
        (date(2026, 1, 14), "monday", date(2026, 1, 21)),  # święto przesuwa H.10 na wtorek
        (date(2026, 1, 6), "wednesday", date(2026, 1, 15)),
    ],
)
def test_fred_value_is_known_the_day_after_its_release(
    day: date, release: str, known: date
) -> None:
    assert fred.available_at(day, release) == datetime(
        known.year, known.month, known.day, tzinfo=UTC
    )


def test_fred_without_api_key_reports_plan_error(make_settings: Callable[..., Settings]) -> None:
    plan = fred.plan(make_settings(), now=NOW, fetch_json=FakeJson({}), api_key=None)
    assert plan.jobs == []
    assert "FRED_API_KEY" in plan.errors["fred"]


def test_fred_job_sends_key_and_start_date(make_settings: Callable[..., Settings]) -> None:
    fetch_json = FakeJson({"/series/observations": {"observations": []}})
    plan = fred.plan(make_settings(), now=NOW, fetch_json=fetch_json, api_key="secret-key")
    plan.jobs[0].fetch(datetime(2026, 1, 3, tzinfo=UTC))
    _, params = fetch_json.calls[0]
    assert params is not None
    assert params["series_id"] == "VIXCLS"
    assert params["observation_start"] == "2026-01-03"
    assert params["api_key"] == "secret-key"


def test_fred_rejects_unexpected_format() -> None:
    with pytest.raises(ValueError, match="FRED"):
        fred.parse_observations("VIXCLS", {"oops": []}, "daily")


# --- BIS ---------------------------------------------------------------------------------

BIS_CSV = """DATAFLOW,FREQ:Frequency,REF_AREA:Reference area,TIME_PERIOD:Time period,OBS_VALUE:Value
BIS:WS_CBPOL(1.0),D,TR,2026-01-08,38.0
BIS:WS_CBPOL(1.0),D,TR,2026-01-09,38.0
BIS:WS_CBPOL(1.0),D,TR,2026-01-10,
BIS:WS_CBPOL(1.0),D,TR,2026-01-12,37.5
"""


def test_bis_parse_csv_handles_labelled_headers_and_missing_values() -> None:
    rows = bis.parse_csv(BIS_CSV)
    assert [(r["area"], r["date"], r["value"]) for r in rows] == [
        ("TR", date(2026, 1, 8), 38.0),
        ("TR", date(2026, 1, 9), 38.0),
        ("TR", date(2026, 1, 12), 37.5),
    ]
    assert rows[0]["available_at_utc"] == datetime(2026, 1, 9, tzinfo=UTC)
    with pytest.raises(ValueError, match="brak kolumny"):
        bis.parse_csv("A,B\n1,2\n")


def test_bis_job_per_area_drops_unavailable_and_passes_period(
    make_settings: Callable[..., Settings],
) -> None:
    calls: list[tuple[str, Mapping[str, str] | None]] = []

    def fetch_text(url: str, params: Mapping[str, str] | None = None) -> str:
        calls.append((url, params))
        return BIS_CSV

    plan = bis.plan(make_settings(), now=NOW, fetch_text=fetch_text)
    assert [j.label for j in plan.jobs] == ["US", "TR"]
    job = next(j for j in plan.jobs if j.label == "TR")
    output = job.fetch(None)
    assert [r["date"] for r in output.rows] == [date(2026, 1, 8), date(2026, 1, 9)]
    # 12.01 jest dniem "teraz", ale dostępny dopiero 13.01
    assert output.notes == {"dropped_unavailable": 1}
    assert job.partition == {"area": "TR"}
    assert calls[0][0].endswith("/data/dataflow/BIS/WS_CBPOL/1.0/D.TR")
    assert calls[0][1] == {"format": "csv", "startPeriod": "2026-01-01"}


# --- ArgentinaDatos -----------------------------------------------------------------------


def test_argentina_rate_is_in_percent_and_quote_is_the_mid_price(
    make_settings: Callable[..., Settings],
) -> None:
    fetch = FakeJson(
        {
            "tasas/depositos": [
                {"fecha": "2025-12-31", "valor": 0.30},  # przed history_start
                {"fecha": "2026-01-05", "valor": 0.25},
                {"fecha": "2026-01-09", "valor": 0.26},  # publikacja 13.01: jeszcze nieznana
            ],
            "dolares/bolsa": [{"fecha": "2026-01-05", "compra": 1000, "venta": 1010}],
        }
    )
    jobs = {j.label: j for j in argentina.plan(make_settings(), now=NOW, fetch_json=fetch).jobs}
    rate = jobs["deposit_30d"].fetch(None)
    assert [(r["date"], r["value"]) for r in rate.rows] == [(date(2026, 1, 5), 25.0)]
    assert rate.rows[0]["available_at_utc"] == datetime(2026, 1, 9, tzinfo=UTC)
    assert rate.notes == {"dropped_unavailable": 1}
    assert jobs["mep"].fetch(None).rows[0]["value"] == 1005.0


def test_argentina_rejects_unexpected_format() -> None:
    with pytest.raises(ValueError, match="niepustej listy"):
        argentina.parse_series("mep", {"error": "x"}, 1)
    with pytest.raises(ValueError, match="format rekordu"):
        argentina.parse_series("mep", [{"fecha": "2026-01-05", "compra": None, "venta": 1}], 1)


def test_bis_skips_weekend_nan_observations() -> None:
    text = "REF_AREA,TIME_PERIOD,OBS_VALUE\nTR,2026-01-09,38\nTR,2026-01-10,NaN\n"
    assert [r["date"] for r in bis.parse_csv(text)] == [date(2026, 1, 9)]
