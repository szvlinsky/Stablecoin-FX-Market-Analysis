import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from fxstable.catalog import latest_sql  # noqa: E402
from fxstable.config import Settings  # noqa: E402
from fxstable.ingestion.datasets import (  # noqa: E402
    CCXT_MARKETS,
    CCXT_OHLCV,
    FRED,
    OFFICIAL_FIXINGS,
    YAHOO_FX,
)
from fxstable.ingestion.storage import RawStore  # noqa: E402
from fxstable.preprocessing.pipeline import (  # noqa: E402
    TABLE_KEYS,
    Paths,
    run_panel,
    run_select,
    run_standardize,
)
from fxstable.preprocessing.rawview import read_latest  # noqa: E402

FETCHED = datetime(2026, 2, 5, tzinfo=UTC)


@pytest.fixture
def settings(make_settings: Callable[..., Settings]) -> Settings:
    return make_settings(
        sample={"start": "2026-01-05", "end": "2026-01-30"},
        ccxt={
            "currencies": ["TRY", "BRL", "ARS"],
            "venues": {"binance": {}, "bitfinex": {}, "okx": {}},
        },
        yahoo_fx={"tickers": {"ARS": "USDARS=X"}},
        preprocess={
            "currencies": ["TRY", "ARS"],
            "selection": {"min_history_days": 5, "min_median_volume": 0},
            "aux": {
                "usd_leg": {"venue": "bitfinex", "symbol": "USDT/USD"},
                "btc": {"venue": "binance", "symbol": "BTC/USDT"},
                "usdc_usdt": {"venue": "binance", "symbol": "USDC/USDT"},
            },
            "max_age_days": {"ccxt": 3, "fred": 14},
        },
    )


def candle_rows(venue: str, symbol: str, volume: float = 1.0) -> list[dict[str, Any]]:
    base, quote = symbol.split("/")
    rows = []
    for day in range(1, 32):
        opened = datetime(2026, 1, day, tzinfo=UTC)
        rows.append(
            {
                "venue": venue,
                "symbol": symbol,
                "base": base,
                "quote": quote,
                "timeframe": "1d",
                "open_time_utc": opened,
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 100.0 + day,
                "volume": volume,
                "available_at_utc": opened + pd.Timedelta(days=1),
            }
        )
    return rows


def market_row(venue: str, symbol: str) -> dict[str, Any]:
    base, quote = symbol.split("/")
    return {
        "venue": venue,
        "symbol": symbol,
        "base": base,
        "quote": quote,
        "active": True,
        "maker": None,
        "taker": None,
    }


def fx_row(index: int, day: pd.Timestamp) -> dict[str, Any]:
    return {
        "pair": "USDTRY",
        "ticker": "USDTRY=X",
        "base_ccy": "USD",
        "quote_ccy": "TRY",
        "date": day.date(),
        "open": 30.0,
        "high": 30.0,
        "low": 30.0,
        "close": 30.0 + index * 0.1,
        "available_at_utc": day.tz_localize("UTC") + pd.Timedelta(days=1),
    }


def fixing_row(day: pd.Timestamp) -> dict[str, Any]:
    quoted = day.tz_localize("UTC") + pd.Timedelta(hours=13)
    return {
        "source": "nbp",
        "base_ccy": "USD",
        "quote_ccy": "PLN",
        "date": day.date(),
        "value": 3.6,
        "quoted_from_utc": quoted,
        "quoted_to_utc": quoted,
        "available_at_utc": quoted,
    }


def fred_row(day: pd.Timestamp) -> dict[str, Any]:
    return {
        "series_id": "VIXCLS",
        "date": day.date(),
        "value": float(day.day),
        "available_at_utc": day.tz_localize("UTC") + pd.Timedelta(days=2),
    }


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    store = RawStore(tmp_path / "raw")
    series = {
        ("binance", "USDT/TRY"): 5.0,
        ("okx", "USDT/TRY"): 2.0,
        ("bitfinex", "USDT/USD"): 1.0,
        ("binance", "BTC/USDT"): 1.0,
        ("binance", "USDC/USDT"): 1.0,
    }
    for (venue, symbol), volume in series.items():
        partition = {"timeframe": "1d", "venue": venue, "symbol": symbol}
        rows = candle_rows(venue, symbol, volume)
        store.append(CCXT_OHLCV, partition, rows, run_id="r1", fetched_at=FETCHED)
        markets = [market_row(venue, symbol)]
        store.append(CCXT_MARKETS, {"venue": venue}, markets, run_id="r1", fetched_at=FETCHED)
    days = list(pd.bdate_range("2026-01-02", "2026-01-30"))
    fx_rows = [fx_row(i, day) for i, day in enumerate(days)]
    store.append(YAHOO_FX, {"pair": "USDTRY"}, fx_rows, run_id="r1", fetched_at=FETCHED)
    fred_rows = [fred_row(day) for day in days]
    store.append(FRED, {"series_id": "VIXCLS"}, fred_rows, run_id="r1", fetched_at=FETCHED)
    fixings = [fixing_row(day) for day in pd.bdate_range("2026-01-28", "2026-02-03")]
    store.append(OFFICIAL_FIXINGS, {"source": "nbp"}, fixings, run_id="r1", fetched_at=FETCHED)
    return tmp_path / "raw"


def paths_for(raw_dir: Path) -> Paths:
    return Paths(raw_dir, raw_dir.parent / "preprocessed", raw_dir.parent / "reports")


def test_full_pipeline_produces_panel_without_violations(raw_dir: Path, settings: Settings) -> None:
    paths = paths_for(raw_dir)

    selection = run_select(settings, paths)
    assert selection["no_primary"] == ["ARS"]  # brak danych krypto dla ARS
    roles = {(r["role"], r["venue"]) for r in selection["selection"]}
    assert roles == {("primary", "binance"), ("secondary", "okx")}

    run_standardize(settings, paths)
    report = run_panel(settings, paths)
    assert report["skipped"].keys() == {"ARS"}
    assert report["invariants"]["duplicated_currency_date"] == 0
    assert all(count == 0 for count in report["invariants"].values())

    rows = {name: len(pd.read_parquet(paths.table(name))) for name in TABLE_KEYS}
    assert rows["official_fixings"] == 3  # 28-30 stycznia: nic po końcu próby
    assert rows["p2p_prices"] == 0  # brak źródła daje pustą tabelę o znanym kontrakcie

    crypto = pd.read_parquet(paths.table("crypto_daily"))
    assert crypto["date"].min() == pd.Timestamp("2026-01-01", tz="UTC")  # historia sprzed próby
    assert crypto["date"].max() == pd.Timestamp("2026-01-30", tz="UTC")  # nic po końcu próby

    panel = pd.read_parquet(paths.table("panel_daily"))
    assert set(panel["currency"]) == {"TRY"}
    assert panel["date"].min() == pd.Timestamp(
        "2026-01-02"
    )  # panel zaczyna się od pierwszego kursu
    assert panel["has_crypto"].all()
    row = panel[panel["date"] == pd.Timestamp("2026-01-14")].iloc[0]
    assert row["cr_lc_close"] == 113.0  # świeca z 13.01: ostatnia zamknięta o 00:00 UTC 14.01
    assert row["fred_vixcls_age_d"] >= 0
    for stage in ("select", "standardize", "panel"):
        saved = (paths.reports_dir / f"{stage}.json").read_bytes()
        assert b"\r" not in saved
        report_json = json.loads(saved)
        assert report_json["config_fingerprint"] == settings.silver_fingerprint()


def test_raw_asof_hides_later_versions(raw_dir: Path) -> None:
    store = RawStore(raw_dir)
    partition = {"timeframe": "1d", "venue": "binance", "symbol": "USDT/TRY"}
    revised = candle_rows("binance", "USDT/TRY")[:1]
    revised[0]["close"] = 999.0
    later = datetime(2026, 3, 1, tzinfo=UTC)
    store.append(CCXT_OHLCV, partition, revised, run_id="r2", fetched_at=later)

    now = read_latest(raw_dir, "ccxt_ohlcv")
    frozen = read_latest(raw_dir, "ccxt_ohlcv", asof=datetime(2026, 2, 6, tzinfo=UTC))
    first = pd.Timestamp("2026-01-01", tz="UTC")

    def close_at_first(frame: pd.DataFrame) -> float:
        series = frame[(frame["venue"] == "binance") & (frame["symbol"] == "USDT/TRY")]
        return float(cast("float", series.set_index("open_time_utc").loc[first, "close"]))

    assert close_at_first(now) == 999.0
    assert close_at_first(frozen) == 101.0


def test_latest_sql_adds_time_cut_only_when_requested(tmp_path: Path) -> None:
    plain = latest_sql(tmp_path, CCXT_OHLCV, None)
    cut = latest_sql(tmp_path, CCXT_OHLCV, datetime(2026, 2, 6, tzinfo=UTC))
    assert "WHERE" not in plain
    assert "fetched_at_utc <= TIMESTAMPTZ '2026-02-06T00:00:00+00:00'" in cut


def test_missing_dataset_reads_as_empty(tmp_path: Path) -> None:
    assert read_latest(tmp_path, "yahoo_fx").empty
