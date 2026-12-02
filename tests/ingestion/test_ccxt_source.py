from collections.abc import Callable
from datetime import date
from typing import Any

import pytest

from fxstable.ingestion.ccxt_source import (
    fetch_daily_history,
    select_fiat_markets,
    summarize_coverage,
    to_ms,
    unrecognized_quotes,
)

BASES = ["USDT", "USDC"]
QUOTES = ["TRY", "NGN", "PLN", "ZAR"]


def candle(day: date, volume: float = 1.0) -> list[float]:
    return [float(to_ms(day)), 1.0, 1.0, 1.0, 1.0, volume]


def serve(rows: list[list[float]], page_size: int) -> Callable[[int], list[list[float]]]:
    """Udaje giełdę: zwraca max page_size świec od since_ms wzwyż."""

    def fetch_page(since_ms: int) -> list[list[float]]:
        return [r for r in rows if r[0] >= since_ms][:page_size]

    return fetch_page


def market(
    base: str, quote: str, *, spot: bool = True, active: bool | None = True
) -> dict[str, Any]:
    return {
        "symbol": f"{base}/{quote}",
        "base": base,
        "quote": quote,
        "spot": spot,
        "active": active,
    }


JAN = [candle(date(2026, 1, d)) for d in range(1, 11)]


def test_select_keeps_spot_stable_fiat_pairs_and_flags_activity() -> None:
    markets = {
        m["symbol"]: m
        for m in [
            market("USDT", "TRY"),
            market("USDC", "TRY"),
            market("USDT", "NGN", active=None),
            market("BTC", "TRY"),
            market("USDT", "BTC"),
            market("USDT", "PLN", active=False),
            market("USDT", "ZAR", spot=False),
        ]
    }
    found = select_fiat_markets(markets, BASES, QUOTES)
    assert [m.symbol for m in found] == ["USDT/NGN", "USDT/PLN", "USDC/TRY", "USDT/TRY"]
    assert {m.symbol: m.active for m in found} == {
        "USDT/NGN": True,
        "USDT/PLN": False,
        "USDC/TRY": True,
        "USDT/TRY": True,
    }


def test_unrecognized_quotes_lists_currencies_missing_from_config() -> None:
    markets = {
        m["symbol"]: m
        for m in [
            market("USDT", "TRY"),
            market("USDT", "XYZ"),
            market("USDC", "BTC"),
            market("BTC", "ABC"),
            market("USDT", "QQQ", spot=False),
        ]
    }
    assert unrecognized_quotes(markets, BASES, QUOTES) == ["BTC", "XYZ"]


def test_history_paginates_through_all_pages() -> None:
    rows = fetch_daily_history(serve(JAN, 3), to_ms(date(2026, 1, 1)), to_ms(date(2026, 1, 11)))
    assert len(rows) == 10


def test_history_end_is_exclusive() -> None:
    rows = fetch_daily_history(serve(JAN, 3), to_ms(date(2026, 1, 1)), to_ms(date(2026, 1, 6)))
    assert [r[0] for r in rows] == [r[0] for r in JAN[:5]]


def test_history_starts_at_listing_when_since_precedes_it() -> None:
    rows = fetch_daily_history(serve(JAN, 4), to_ms(date(2025, 12, 1)), to_ms(date(2026, 1, 11)))
    assert len(rows) == 10


def test_history_empty() -> None:
    assert fetch_daily_history(serve([], 3), 0, to_ms(date(2026, 1, 1))) == []


def test_history_survives_exchange_that_ignores_since() -> None:
    def always_latest(_since_ms: int) -> list[list[float]]:
        return JAN[-3:]

    rows = fetch_daily_history(always_latest, to_ms(date(2026, 1, 1)), to_ms(date(2026, 1, 20)))
    assert [r[0] for r in rows] == [r[0] for r in JAN[-3:]]


def test_coverage_measures_gaps_staleness_and_volume() -> None:
    candles = [
        candle(date(2026, 1, 1), 1.0),
        candle(date(2026, 1, 2), 2.0),
        candle(date(2026, 1, 5), 3.0),
    ]
    cov = summarize_coverage(candles, end_date=date(2026, 1, 10))
    assert (cov.first, cov.last, cov.n_obs) == (date(2026, 1, 1), date(2026, 1, 5), 3)
    assert cov.missing_share == pytest.approx(0.4)
    assert cov.longest_gap_days == 2
    assert cov.stale_days == 5
    assert cov.median_volume_90d == 2.0


def test_coverage_volume_ignores_candles_older_than_90_days_of_life() -> None:
    candles = [candle(date(2025, 1, 1), 100.0), candle(date(2026, 1, 5), 1.0)]
    cov = summarize_coverage(candles, end_date=date(2026, 1, 10))
    assert cov.median_volume_90d == 1.0


def test_coverage_volume_is_measured_at_the_end_of_the_series_life() -> None:
    candles = [candle(date(2024, 1, 1), 5.0), candle(date(2024, 1, 2), 7.0)]
    cov = summarize_coverage(candles, end_date=date(2026, 1, 10))
    assert cov.median_volume_90d == 6.0


def test_coverage_of_empty_series() -> None:
    cov = summarize_coverage([], end_date=date(2026, 1, 10))
    assert cov.n_obs == 0
    assert cov.first is None
    assert cov.missing_share == 1.0
