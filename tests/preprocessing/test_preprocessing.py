"""Testy jednostkowe warstwy preprocessing (timeline oraz schemas)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from fxstable.config import load_settings
from fxstable.preprocessing.pipeline import run_preprocess
from fxstable.preprocessing.schemas import ALL_SCHEMAS, FX_RATES_SCHEMA, enforce_schema
from fxstable.preprocessing.timeline import (
    AlignmentSpec,
    align_series_to_utc_grid,
    build_continuous_grid,
)

UTC = UTC


def test_build_continuous_grid_and_validation() -> None:
    grid = build_continuous_grid(date(2024, 1, 1), date(2024, 1, 5))
    assert len(grid) == 5
    assert str(grid.dtype) == "datetime64[ns]"

    with pytest.raises(ValueError):
        build_continuous_grid(date(2024, 1, 10), date(2024, 1, 1))


def test_align_series_flags_and_ffill_limit() -> None:
    spec = AlignmentSpec(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 6),
        max_ffill_days=2,
        enforce_available_at_utc=True,
    )
    records = [
        {
            "date": datetime(2024, 1, 1, tzinfo=UTC),
            "close": 100.0,
            "available_at_utc": datetime(2024, 1, 2, 1, 0, tzinfo=UTC),
        },
        {
            "date": datetime(2024, 1, 5, tzinfo=UTC),
            "close": 105.0,
            "available_at_utc": datetime(2024, 1, 6, 1, 0, tzinfo=UTC),
        },
    ]

    df = align_series_to_utc_grid(
        records,
        date_col="date",
        value_cols=["close"],
        spec=spec,
    )

    assert len(df) == 6
    # Dzien 1: obserwowany
    assert bool(df.loc["2024-01-01", "is_observed"]) is True
    assert bool(df.loc["2024-01-01", "is_imputed"]) is False
    assert df.loc["2024-01-01", "days_since_obs"] == 0
    assert df.loc["2024-01-01", "close"] == 100.0

    # Dzien 2 i 3: imputowane w limicie max_ffill_days=2
    assert bool(df.loc["2024-01-02", "is_observed"]) is False
    assert bool(df.loc["2024-01-02", "is_imputed"]) is True
    assert df.loc["2024-01-02", "days_since_obs"] == 1
    assert df.loc["2024-01-02", "close"] == 100.0

    assert bool(df.loc["2024-01-03", "is_observed"]) is False
    assert bool(df.loc["2024-01-03", "is_imputed"]) is True
    assert df.loc["2024-01-03", "days_since_obs"] == 2
    assert df.loc["2024-01-03", "close"] == 100.0

    # Dzien 4: przekroczony limit ffill (3 dni od 2024-01-01) -> NaN, is_imputed=False
    assert bool(df.loc["2024-01-04", "is_observed"]) is False
    assert bool(df.loc["2024-01-04", "is_imputed"]) is False
    assert df.loc["2024-01-04", "days_since_obs"] == 3
    assert pd.isna(df.loc["2024-01-04", "close"])


def test_enforce_schema_columns_and_dtypes() -> None:
    raw_df = pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "source": ["yahoo_fx"],
            "pair": ["EURUSD"],
            "close": ["1.105"],
            "is_observed": [True],
            "is_imputed": [False],
            "days_since_obs": [0],
        }
    )

    out = enforce_schema(raw_df, FX_RATES_SCHEMA)

    assert tuple(out.columns) == FX_RATES_SCHEMA.columns
    assert str(out["close"].dtype) == "float64"
    assert str(out["days_since_obs"].dtype) == "Int64"
    assert str(out["is_observed"].dtype) == "bool"
    assert str(out["is_imputed"].dtype) == "bool"
    assert set(ALL_SCHEMAS.keys()) == {
        "fx_rates",
        "macro_market",
        "stablecoin_markets",
        "stablecoin_supply",
    }


def test_run_preprocess_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    raw_root = tmp_path / "data" / "raw"
    for sub in (
        "yahoo_fx/EURUSD",
        "bluelytics",
        "fred/VIXCLS",
        "yahoo_market/BRENT",
        "ccxt_ohlcv/binance/USDT_PLN",
        "ccxt_markets/binance",
        "defillama/USDT",
    ):
        (raw_root / sub).mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "date": datetime(2024, 1, 1, tzinfo=UTC),
                "pair": "EURUSD",
                "ticker": "EURUSD=X",
                "base_ccy": "EUR",
                "quote_ccy": "USD",
                "open": 1.10,
                "high": 1.11,
                "low": 1.09,
                "close": 1.105,
                "available_at_utc": datetime(2024, 1, 2, 1, 0, tzinfo=UTC),
            }
        ]
    ).to_parquet(raw_root / "yahoo_fx/EURUSD/part-0.parquet", index=False)

    pd.DataFrame(
        [
            {
                "rate_type": "blue",
                "date": datetime(2024, 1, 2, tzinfo=UTC),
                "value_buy": 1000.0,
                "value_sell": 1020.0,
                "available_at_utc": datetime(2024, 1, 3, 1, 0, tzinfo=UTC),
            }
        ]
    ).to_parquet(raw_root / "bluelytics/part-0.parquet", index=False)

    # Rekord FRED z pozniejszym available_at_utc rowniez powinien przejsc (enforce_avail=False)
    pd.DataFrame(
        [
            {
                "series_id": "VIXCLS",
                "date": datetime(2024, 1, 1, tzinfo=UTC),
                "value": 13.5,
                "available_at_utc": datetime(2024, 1, 20, 12, 0, tzinfo=UTC),
            }
        ]
    ).to_parquet(raw_root / "fred/VIXCLS/part-0.parquet", index=False)

    pd.DataFrame(
        [
            {
                "series": "BRENT",
                "ticker": "BZ=F",
                "date": datetime(2024, 1, 2, tzinfo=UTC),
                "open": 78.0,
                "high": 79.0,
                "low": 77.5,
                "close": 78.5,
                "available_at_utc": datetime(2024, 1, 3, 1, 0, tzinfo=UTC),
            }
        ]
    ).to_parquet(raw_root / "yahoo_market/BRENT/part-0.parquet", index=False)

    pd.DataFrame(
        [
            {
                "venue": "binance",
                "symbol": "USDT/PLN",
                "base": "USDT",
                "quote": "PLN",
                "timeframe": "1d",
                "open_time_utc": datetime(2024, 1, 1, tzinfo=UTC),
                "open": 4.0,
                "high": 4.05,
                "low": 3.98,
                "close": 4.02,
                "volume": 125000.0,
                "available_at_utc": datetime(2024, 1, 2, 0, 0, tzinfo=UTC),
            }
        ]
    ).to_parquet(raw_root / "ccxt_ohlcv/binance/USDT_PLN/part-0.parquet", index=False)

    pd.DataFrame(
        [
            {
                "venue": "binance",
                "symbol": "USDT/PLN",
                "active": True,
                "maker": 0.001,
                "taker": 0.001,
            }
        ]
    ).to_parquet(raw_root / "ccxt_markets/binance/part-0.parquet", index=False)

    pd.DataFrame(
        [
            {
                "series": "USDT",
                "date": datetime(2024, 1, 1, tzinfo=UTC),
                "circulating_usd": 90_000_000_000.0,
                "available_at_utc": datetime(2024, 1, 2, 0, 0, tzinfo=UTC),
            }
        ]
    ).to_parquet(raw_root / "defillama/USDT/part-0.parquet", index=False)

    params_path = tmp_path / "params.yaml"
    params_path.write_text(
        """
ingest:
  history_start: "2024-01-01"
  overlap_days: 3
  workers: 2
ccxt:
  stable_bases: [USDT]
  currencies: [PLN, USD]
  venues:
    binance: {}
yahoo_fx:
  tickers:
    EUR: EURUSD=X
yahoo_market:
  series:
    BRENT: BZ=F
bluelytics:
  url: https://example.com
defillama:
  base_url: https://example.com
  symbols: [USDT]
fred:
  base_url: https://example.com
  api_key_env: FRED_API_KEY
  series:
    VIXCLS: {lag_days: 2}
preprocess:
  output_dir: data/processed
  end_date: "2024-01-03"
  enforce_available_at_utc: true
  drop_non_positive: true
  default_max_ffill_days: 0
  max_ffill_days:
    ccxt_ohlcv: 0
    defillama: 1
    yahoo_fx: 3
    yahoo_market: 3
    bluelytics: 3
    fred: 5
""".strip(),
        encoding="utf-8",
    )

    settings = load_settings(params_path)
    written = run_preprocess(settings)

    assert set(written.keys()) == set(ALL_SCHEMAS.keys())
    for name, path in written.items():
        assert path.exists()
        df_out = pd.read_parquet(path)
        assert tuple(df_out.columns) == ALL_SCHEMAS[name].columns

    df_fx = pd.read_parquet(written["fx_rates"])
    eurusd_jan2 = df_fx[(df_fx["pair"] == "EURUSD") & (df_fx["date"] == date(2024, 1, 2))].iloc[0]
    assert eurusd_jan2["close"] == 1.105
    assert bool(eurusd_jan2["is_observed"]) is False
    assert bool(eurusd_jan2["is_imputed"]) is True
    assert eurusd_jan2["days_since_obs"] == 1

    blue_jan2 = df_fx[
        (df_fx["source"] == "bluelytics")
        & (df_fx["rate_type"] == "blue")
        & (df_fx["date"] == date(2024, 1, 2))
    ].iloc[0]
    assert blue_jan2["pair"] == "USDARS"
    assert blue_jan2["value_buy"] == 1000.0
    assert bool(blue_jan2["is_observed"]) is True

    df_macro = pd.read_parquet(written["macro_market"])
    vix_jan1 = df_macro[
        (df_macro["series_id"] == "VIXCLS") & (df_macro["date"] == date(2024, 1, 1))
    ].iloc[0]
    assert vix_jan1["value"] == 13.5
    assert bool(vix_jan1["is_observed"]) is True

    df_sm = pd.read_parquet(written["stablecoin_markets"])
    sm_jan1 = df_sm[df_sm["date"] == date(2024, 1, 1)].iloc[0]
    assert bool(sm_jan1["active"]) is True
    assert sm_jan1["maker"] == 0.001
