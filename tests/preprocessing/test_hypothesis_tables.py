import pandas as pd
import pytest

from fxstable.preprocessing import hypothesis_tables as ht
from fxstable.preprocessing.pipeline import MOMENTS, TABLE_KEYS
from fxstable.preprocessing.schemas import SCHEMAS
from fxstable.preprocessing.validate import check_order, check_unique


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def assert_contract(table: pd.DataFrame, name: str) -> None:
    assert list(table.columns) == list(SCHEMAS[name])
    assert check_unique(table, TABLE_KEYS[name], name) == []
    assert check_order(table, MOMENTS.get(name, []), name) == []


def test_hourly_tables_keep_only_hours_with_a_positive_price() -> None:
    opened = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    bars = pd.DataFrame(
        {
            "venue": "a", "symbol": "USDT/TRY", "base": "USDT", "quote": "TRY", "pair": "USDTRY",
            "timeframe": ["1h", "1h", "1d"], "open_time_utc": opened,
            "available_at_utc": opened + pd.Timedelta(hours=1), "open": 1.0, "high": 1.0,
            "low": 1.0, "close": [30.0, 0.0, 31.0], "volume": 1.0,
        }
    )  # fmt: skip
    crypto, fx = ht.crypto_hourly(bars), ht.fx_hourly(bars)
    assert crypto["close"].tolist() == [30.0]
    assert fx["close"].tolist() == [30.0, 31.0]
    assert_contract(crypto, "crypto_hourly")
    assert_contract(fx, "fx_hourly")


def test_euro_fixings_become_dollar_rates_of_the_same_moment() -> None:
    quoted = utc("2026-01-05 13:10")
    fixings = pd.DataFrame(
        [
            ("ecb", "EUR", "USD", "2026-01-05", 1.25),
            ("ecb", "EUR", "TRY", "2026-01-05", 50.0),
            ("ecb", "EUR", "TRY", "2026-01-06", 51.0),  # bez kursu EUR/USD z tego dnia
            ("nbp", "USD", "PLN", "2026-01-05", 3.6),
        ],
        columns=["source", "base_ccy", "quote_ccy", "date", "value"],
    ).assign(quoted_from_utc=quoted, quoted_to_utc=quoted, available_at_utc=quoted)
    fixings["date"] = pd.to_datetime(fixings["date"])
    table = ht.official_fixings(fixings)
    assert table[["source", "currency", "rate"]].values.tolist() == [
        ["ecb", "TRY", 40.0], ["nbp", "PLN", 3.6],
    ]  # fmt: skip
    assert_contract(table, "official_fixings")


def test_openness_comes_from_the_previous_year_and_unknown_stays_missing() -> None:
    months = pd.to_datetime(["2020-06-01", "2021-06-01", "2024-06-01", "2021-06-01"])
    cper = pd.DataFrame(
        {
            "currency": ["ARS", "ARS", "ARS", "XXX"], "country": ["ARG", "ARG", "ARG", "XXX"],
            "month": months, "premium_pct": 1.0, "parallel_rate": 1.0, "official_rate": 1.0,
            "volume_decile": 5.0, "available_at_utc": utc("2025-01-01"),
        }
    )  # fmt: skip
    openness = pd.DataFrame(
        {"country": "ARG", "year": pd.to_datetime(["2019-01-01", "2020-01-01", "2021-01-01"]),
         "openness": [0.9, 0.2, 0.4]}
    )  # fmt: skip
    table = ht.monthly_rates(cper, openness).set_index(["currency", "month"])["openness"]
    # rok 2020 używa indeksu za 2019, a rok po końcu indeksu ostatniej znanej wartości
    assert table["ARS"].tolist() == [0.9, 0.2, 0.4]
    assert table["XXX"].isna().all()
    assert ht.monthly_rates(cper, pd.DataFrame())["openness"].isna().all()


def offers(side: str, times: list[str], medians: list[float], platform: str) -> pd.DataFrame:
    moments = pd.DatetimeIndex([utc(t) for t in times])
    return pd.DataFrame(
        {
            "platform": platform, "fiat": "BOB", "side": side, "time_utc": moments,
            "low": 1.0, "high": 1.0, "median": medians, "vwap": None, "available_at_utc": moments,
        }
    )  # fmt: skip


def test_p2p_price_joins_both_sides_of_one_snapshot_only() -> None:
    prices = pd.concat(
        [
            offers("buy", ["2026-01-05 10:00", "2026-01-05 12:00"], [10.0, 11.0], "binance_p2p"),
            offers("sell", ["2026-01-05 10:05", "2026-01-05 13:00"], [9.0, 9.5], "binance_p2p"),
            offers("mid", ["2026-01-05 00:00"], [9.8], "yadio"),
        ]
    )
    table = ht.p2p_prices(prices)
    pairs = table[table["platform"] == "binance_p2p"]
    assert pairs[["buy", "sell", "mid"]].values.tolist() == [[10.0, 9.0, 9.5]]
    # cena powstaje z obu stron, więc jest znana dopiero po zebraniu późniejszej
    assert pairs["available_at_utc"].tolist() == [utc("2026-01-05 10:05")]
    assert table.loc[table["platform"] == "yadio", "mid"].tolist() == [9.8]
    assert_contract(table, "p2p_prices")


@pytest.mark.parametrize(
    ("build", "name"),
    [
        (ht.crypto_hourly, "crypto_hourly"),
        (ht.fx_hourly, "fx_hourly"),
        (ht.official_fixings, "official_fixings"),
        (lambda raw: ht.monthly_rates(raw, raw), "monthly_rates"),
        (ht.p2p_prices, "p2p_prices"),
    ],
)
def test_missing_raw_data_give_an_empty_table_with_the_contract(build, name: str) -> None:  # type: ignore[no-untyped-def]
    table = build(pd.DataFrame())
    assert table.empty
    assert_contract(table, name)
