from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from fxstable.catalog import build_catalog  # noqa: E402
from fxstable.ingestion.datasets import CCXT_MARKETS, CCXT_OHLCV, YAHOO_FX  # noqa: E402
from fxstable.ingestion.storage import RawStore  # noqa: E402

FETCHED = datetime(2026, 2, 1, tzinfo=UTC)


def candle_row(symbol: str, day: int, volume: float) -> dict[str, Any]:
    opened = datetime(2026, 1, day, tzinfo=UTC)
    base, quote = symbol.split("/")
    return {
        "venue": "alpha",
        "symbol": symbol,
        "base": base,
        "quote": quote,
        "timeframe": "1d",
        "open_time_utc": opened,
        "open": 1.0,
        "high": 1.0,
        "low": 1.0,
        "close": 1.0,
        "volume": volume,
        "available_at_utc": datetime(2026, 1, day + 1, tzinfo=UTC),
    }


def write_candles(store: RawStore, symbol: str, days: list[int]) -> None:
    partition = {"timeframe": "1d", "venue": "alpha", "symbol": symbol}
    rows = [candle_row(symbol, d, float(d)) for d in days]
    store.append(CCXT_OHLCV, partition, rows, run_id="r1", fetched_at=FETCHED)


def test_ccxt_catalog_reports_range_gaps_liquidity_and_activity(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    write_candles(store, "USDT/TRY", [1, 2, 3, 6, 7])  # luka 4-5
    write_candles(store, "USDC/TRY", [1, 2, 3])
    markets = [
        {"venue": "alpha", "symbol": "USDT/TRY", "base": "USDT", "quote": "TRY",
         "active": True, "maker": None, "taker": None},
        {"venue": "alpha", "symbol": "USDC/TRY", "base": "USDC", "quote": "TRY",
         "active": False, "maker": None, "taker": None},
    ]  # fmt: skip
    store.append(CCXT_MARKETS, {"venue": "alpha"}, markets, run_id="r1", fetched_at=FETCHED)

    columns, rows = build_catalog(tmp_path)["ccxt_ohlcv"]
    by_symbol = {r[columns.index("symbol")]: dict(zip(columns, r, strict=True)) for r in rows}

    usdt = by_symbol["USDT/TRY"]
    assert usdt["first_day"] == date(2026, 1, 1)
    assert usdt["last_day"] == date(2026, 1, 7)
    assert usdt["n_obs"] == 5
    assert usdt["longest_gap_days"] == 2
    assert usdt["missing_share"] == pytest.approx(2 / 7, abs=1e-3)
    assert usdt["active"] is True
    assert by_symbol["USDC/TRY"]["active"] is False


def test_catalog_uses_latest_version_of_revised_records(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    partition = {"timeframe": "1d", "venue": "alpha", "symbol": "USDT/TRY"}
    store.append(
        CCXT_OHLCV, partition, [candle_row("USDT/TRY", 1, 5.0)], run_id="r1", fetched_at=FETCHED
    )
    store.append(
        CCXT_OHLCV,
        partition,
        [candle_row("USDT/TRY", 1, 9.0)],
        run_id="r2",
        fetched_at=datetime(2026, 2, 2, tzinfo=UTC),
    )
    columns, rows = build_catalog(tmp_path)["ccxt_ohlcv"]
    row = dict(zip(columns, rows[0], strict=True))
    assert row["n_obs"] == 1  # korekta nie dubluje rekordu
    assert row["vol90"] == 9.0


def test_series_catalog_for_other_datasets_and_missing_data(tmp_path: Path) -> None:
    assert build_catalog(tmp_path) == {}

    store = RawStore(tmp_path)
    rows = [
        {
            "pair": "USDTRY", "ticker": "USDTRY=X", "base_ccy": "USD", "quote_ccy": "TRY",
            "date": date(2026, 1, d), "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
            "available_at_utc": datetime(2026, 1, d + 1, tzinfo=UTC),
        }
        for d in (1, 2, 5)
    ]  # fmt: skip
    store.append(YAHOO_FX, {"pair": "USDTRY"}, rows, run_id="r1", fetched_at=FETCHED)
    columns, result = build_catalog(tmp_path)["yahoo_fx"]
    row = dict(zip(columns, result[0], strict=True))
    assert (row["pair"], row["n_obs"], row["longest_gap_days"]) == ("USDTRY", 3, 2)
