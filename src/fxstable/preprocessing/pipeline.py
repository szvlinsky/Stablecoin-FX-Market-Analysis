"""Potok przetwarzania warstwy processed (silver): wyrownanie do osi UTC i zapis Parquet."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import duckdb
import pandas as pd

from fxstable.config import Settings, load_settings
from fxstable.preprocessing.schemas import ALL_SCHEMAS, enforce_schema
from fxstable.preprocessing.timeline import AlignmentSpec, align_series_to_utc_grid


def _to_date(value: date | str | None, *, fallback: date) -> date:
    if value is None:
        return fallback
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return date.fromisoformat(str(value))


def _df_to_str_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    raw_records = df.to_dict(orient="records")
    return [{str(k): v for k, v in row.items()} for row in raw_records]


def _read_raw_glob(con: duckdb.DuckDBPyConnection, pattern: str) -> list[dict[str, Any]]:
    """Odczytuje pliki Parquet z katalogu raw przez DuckDB (zwraca liste slownikow)."""
    files = list(Path(".").glob(pattern))
    if not files:
        return []
    query = f"SELECT * FROM read_parquet('{pattern}', union_by_name=true)"
    df = con.execute(query).df()
    if df.empty:
        return []
    return _df_to_str_records(df)


def _align_grouped(
    rows: Iterable[dict[str, Any]],
    *,
    group_cols: list[str],
    meta_cols: list[str],
    date_col: str,
    value_cols: list[str],
    start_date: date,
    end_date: date,
    max_ffill_days: int,
    enforce_avail: bool,
) -> pd.DataFrame:
    """Grupuje surowe rekordy po kluczach serii/pary i wyrownuje kazda grupe do osi UTC."""
    spec = AlignmentSpec(
        start_date=start_date,
        end_date=end_date,
        max_ffill_days=max_ffill_days,
        enforce_available_at_utc=enforce_avail,
    )
    df_all = pd.DataFrame.from_records(list(rows))
    if df_all.empty:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for keys, grp in df_all.groupby(group_cols, dropna=False):
        key_tuple: tuple[Any, ...] = keys if isinstance(keys, tuple) else (keys,)
        grp_records = _df_to_str_records(grp)
        aligned = align_series_to_utc_grid(
            grp_records,
            date_col=date_col,
            value_cols=value_cols,
            spec=spec,
            available_col="available_at_utc" if enforce_avail else "__disabled__",
        )
        aligned = aligned.reset_index().rename(columns={"index": "date"})

        for col_name, key_val in zip(group_cols, key_tuple, strict=True):
            aligned[col_name] = cast(Any, key_val)

        for m_col in meta_cols:
            if m_col in grp.columns and m_col not in aligned.columns:
                non_null = grp[m_col].dropna()
                aligned[m_col] = cast(Any, non_null.iloc[-1]) if not non_null.empty else pd.NA

        frames.append(aligned)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def run_preprocess(settings: Settings) -> dict[str, Path]:
    """Uruchamia pelny potok warstwy processed i zapisuje pliki Parquet."""
    p_cfg = settings.preprocess
    out_dir = Path(p_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    default_end = (datetime.now(UTC) - timedelta(days=1)).date()
    start_date = _to_date(
        getattr(p_cfg, "start_date", None),
        fallback=_to_date(settings.ingest.history_start, fallback=default_end),
    )
    end_date = _to_date(p_cfg.end_date, fallback=default_end)

    con = duckdb.connect()
    con.execute("SET TimeZone='UTC';")

    written: dict[str, Path] = {}

    # 1. FX rates: yahoo_fx + bluelytics
    fx_frames: list[pd.DataFrame] = []

    yahoo_fx_rows = _read_raw_glob(con, "data/raw/yahoo_fx/**/*.parquet")
    if yahoo_fx_rows:
        df_yfx = _align_grouped(
            yahoo_fx_rows,
            group_cols=["pair"],
            meta_cols=["ticker", "base_ccy", "quote_ccy"],
            date_col="date",
            value_cols=["open", "high", "low", "close"],
            start_date=start_date,
            end_date=end_date,
            max_ffill_days=p_cfg.ffill_limit_for("yahoo_fx"),
            enforce_avail=p_cfg.enforce_available_at_utc,
        )
        if not df_yfx.empty:
            df_yfx["source"] = "yahoo_fx"
            fx_frames.append(df_yfx)

    blue_rows = _read_raw_glob(con, "data/raw/bluelytics/**/*.parquet")
    if blue_rows:
        df_blue = _align_grouped(
            blue_rows,
            group_cols=["rate_type"],
            meta_cols=[],
            date_col="date",
            value_cols=["value_buy", "value_sell"],
            start_date=start_date,
            end_date=end_date,
            max_ffill_days=p_cfg.ffill_limit_for("bluelytics"),
            enforce_avail=p_cfg.enforce_available_at_utc,
        )
        if not df_blue.empty:
            df_blue["source"] = "bluelytics"
            df_blue["pair"] = "USDARS"
            df_blue["base_ccy"] = "USD"
            df_blue["quote_ccy"] = "ARS"
            fx_frames.append(df_blue)

    df_fx_out = pd.concat(fx_frames, ignore_index=True) if fx_frames else pd.DataFrame()
    df_fx_out = enforce_schema(df_fx_out, ALL_SCHEMAS["fx_rates"])
    fx_path = out_dir / "fx_rates.parquet"
    df_fx_out.to_parquet(fx_path, index=False)
    written["fx_rates"] = fx_path

    # 2. Macro market: fred + yahoo_market
    macro_frames: list[pd.DataFrame] = []

    fred_rows = _read_raw_glob(con, "data/raw/fred/**/*.parquet")
    if fred_rows:
        df_fred = _align_grouped(
            fred_rows,
            group_cols=["series_id"],
            meta_cols=[],
            date_col="date",
            value_cols=["value"],
            start_date=start_date,
            end_date=end_date,
            max_ffill_days=p_cfg.ffill_limit_for("fred"),
            enforce_avail=False,
        )
        if not df_fred.empty:
            df_fred["source"] = "fred"
            df_fred["series"] = df_fred["series_id"]
            macro_frames.append(df_fred)

    ymkt_rows = _read_raw_glob(con, "data/raw/yahoo_market/**/*.parquet")
    if ymkt_rows:
        df_ymkt = _align_grouped(
            ymkt_rows,
            group_cols=["series"],
            meta_cols=["ticker"],
            date_col="date",
            value_cols=["open", "high", "low", "close"],
            start_date=start_date,
            end_date=end_date,
            max_ffill_days=p_cfg.ffill_limit_for("yahoo_market"),
            enforce_avail=p_cfg.enforce_available_at_utc,
        )
        if not df_ymkt.empty:
            df_ymkt["source"] = "yahoo_market"
            df_ymkt["value"] = df_ymkt["close"]
            macro_frames.append(df_ymkt)

    df_macro_out = pd.concat(macro_frames, ignore_index=True) if macro_frames else pd.DataFrame()
    df_macro_out = enforce_schema(df_macro_out, ALL_SCHEMAS["macro_market"])
    macro_path = out_dir / "macro_market.parquet"
    df_macro_out.to_parquet(macro_path, index=False)
    written["macro_market"] = macro_path

    # 3. Stablecoin markets: ccxt_ohlcv + ccxt_markets
    ohlcv_rows = _read_raw_glob(con, "data/raw/ccxt_ohlcv/**/*.parquet")
    markets_rows = _read_raw_glob(con, "data/raw/ccxt_markets/**/*.parquet")

    df_sm_out = pd.DataFrame()
    if ohlcv_rows:
        df_sm = _align_grouped(
            ohlcv_rows,
            group_cols=["venue", "symbol"],
            meta_cols=["base", "quote", "timeframe"],
            date_col="open_time_utc",
            value_cols=["open", "high", "low", "close", "volume"],
            start_date=start_date,
            end_date=end_date,
            max_ffill_days=p_cfg.ffill_limit_for("ccxt_ohlcv"),
            enforce_avail=p_cfg.enforce_available_at_utc,
        )
        if not df_sm.empty:
            if markets_rows:
                df_mkt = pd.DataFrame.from_records(markets_rows)
                keep_cols = [
                    c
                    for c in ("venue", "symbol", "active", "maker", "taker")
                    if c in df_mkt.columns
                ]
                if {"venue", "symbol"}.issubset(df_mkt.columns) and len(keep_cols) > 2:
                    df_mkt = df_mkt[keep_cols].drop_duplicates(
                        subset=["venue", "symbol"], keep="last"
                    )
                    df_sm = df_sm.merge(df_mkt, on=["venue", "symbol"], how="left")
            df_sm_out = df_sm

    df_sm_out = enforce_schema(df_sm_out, ALL_SCHEMAS["stablecoin_markets"])
    sm_path = out_dir / "stablecoin_markets.parquet"
    df_sm_out.to_parquet(sm_path, index=False)
    written["stablecoin_markets"] = sm_path

    # 4. Stablecoin supply: defillama
    supply_rows = _read_raw_glob(con, "data/raw/defillama/**/*.parquet")
    df_sup_out = pd.DataFrame()
    if supply_rows:
        df_sup = _align_grouped(
            supply_rows,
            group_cols=["series"],
            meta_cols=[],
            date_col="date",
            value_cols=["circulating_usd"],
            start_date=start_date,
            end_date=end_date,
            max_ffill_days=p_cfg.ffill_limit_for("defillama"),
            enforce_avail=p_cfg.enforce_available_at_utc,
        )
        if not df_sup.empty:
            df_sup_out = df_sup

    df_sup_out = enforce_schema(df_sup_out, ALL_SCHEMAS["stablecoin_supply"])
    sup_path = out_dir / "stablecoin_supply.parquet"
    df_sup_out.to_parquet(sup_path, index=False)
    written["stablecoin_supply"] = sup_path

    con.close()
    return written


def main() -> None:
    settings = load_settings(Path("params.yaml"))
    run_preprocess(settings)


if __name__ == "__main__":
    main()
