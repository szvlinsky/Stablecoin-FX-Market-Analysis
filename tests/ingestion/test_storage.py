from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")

from fxstable.ingestion.datasets import CCXT_OHLCV, YAHOO_FX  # noqa: E402
from fxstable.ingestion.storage import RawStore, safe_part  # noqa: E402

T0 = datetime(2026, 1, 12, 10, 0, tzinfo=UTC)
T1 = datetime(2026, 1, 13, 10, 0, tzinfo=UTC)


def fx_row(day: int, close: float) -> dict[str, Any]:
    return {
        "pair": "USDTRY",
        "ticker": "USDTRY=X",
        "base_ccy": "USD",
        "quote_ccy": "TRY",
        "date": date(2026, 1, day),
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "available_at_utc": datetime(2026, 1, day + 1, tzinfo=UTC),
    }


def candle_row(day: int, close: float) -> dict[str, Any]:
    opened = datetime(2026, 1, day, tzinfo=UTC)
    return {
        "venue": "binance",
        "symbol": "USDT/TRY",
        "base": "USDT",
        "quote": "TRY",
        "timeframe": "1d",
        "open_time_utc": opened,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": 10.0,
        "available_at_utc": datetime(2026, 1, day + 1, tzinfo=UTC),
    }


def test_safe_part_replaces_slashes_and_unsafe_characters() -> None:
    assert safe_part("USDT/TRY") == "USDT-TRY"
    assert safe_part("a b:c") == "a_b_c"


def test_partition_dir_layout(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    path = store.partition_dir(
        CCXT_OHLCV, {"timeframe": "1d", "venue": "binance", "symbol": "USDT/TRY"}
    )
    assert path == tmp_path / "ccxt_ohlcv" / "timeframe=1d" / "venue=binance" / "symbol=USDT-TRY"


def test_append_is_incremental_and_never_overwrites(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    partition = {"pair": "USDTRY"}

    first = store.append(
        YAHOO_FX, partition, [fx_row(5, 30.0), fx_row(6, 31.0)], run_id="r1", fetched_at=T0
    )
    assert (first.n_new, first.n_unchanged) == (2, 0)

    same = store.append(
        YAHOO_FX, partition, [fx_row(5, 30.0), fx_row(6, 31.0)], run_id="r2", fetched_at=T1
    )
    assert (same.n_new, same.n_changed, same.n_unchanged) == (0, 0, 2)
    files = sorted(p.name for p in store.partition_dir(YAHOO_FX, partition).glob("part-*.parquet"))
    assert files == ["part-r1.parquet"]  # nic nowego do zapisania, więc brak nowego pliku

    revised = store.append(
        YAHOO_FX, partition, [fx_row(6, 31.5), fx_row(7, 32.0)], run_id="r3", fetched_at=T1
    )
    assert (revised.n_new, revised.n_changed) == (1, 1)
    files = sorted(p.name for p in store.partition_dir(YAHOO_FX, partition).glob("part-*.parquet"))
    assert files == ["part-r1.parquet", "part-r3.parquet"]


def test_latest_returns_newest_version_of_each_record(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    partition = {"pair": "USDTRY"}
    store.append(YAHOO_FX, partition, [fx_row(6, 31.0)], run_id="r1", fetched_at=T0)
    store.append(YAHOO_FX, partition, [fx_row(6, 31.5)], run_id="r2", fetched_at=T1)
    latest = store.latest(YAHOO_FX, partition)
    assert latest[("USDTRY", date(2026, 1, 6))][3] == 31.5  # close to czwarta kolumna wartości


def test_max_time_handles_dates_and_timestamps(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    assert store.max_time(YAHOO_FX, {"pair": "USDTRY"}) is None

    store.append(
        YAHOO_FX, {"pair": "USDTRY"}, [fx_row(5, 1.0), fx_row(7, 1.0)], run_id="r", fetched_at=T0
    )
    assert store.max_time(YAHOO_FX, {"pair": "USDTRY"}) == datetime(2026, 1, 7, tzinfo=UTC)

    partition = {"timeframe": "1d", "venue": "binance", "symbol": "USDT/TRY"}
    store.append(
        CCXT_OHLCV, partition, [candle_row(3, 1.0), candle_row(4, 1.0)], run_id="r", fetched_at=T0
    )
    assert store.max_time(CCXT_OHLCV, partition) == datetime(2026, 1, 4, tzinfo=UTC)


def test_timestamps_roundtrip_as_utc(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    partition = {"timeframe": "1d", "venue": "binance", "symbol": "USDT/TRY"}
    store.append(CCXT_OHLCV, partition, [candle_row(3, 1.0)], run_id="r", fetched_at=T0)
    (row,) = store._read(CCXT_OHLCV, partition)
    assert row["open_time_utc"] == datetime(2026, 1, 3, tzinfo=UTC)
    assert row["fetched_at_utc"] == T0
    assert row["run_id"] == "r"
