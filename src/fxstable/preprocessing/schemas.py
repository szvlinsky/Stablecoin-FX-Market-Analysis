"""Kontrakty kolumn i typow dla tabel warstwy processed (silver)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[str, ...]
    float_cols: tuple[str, ...] = ()
    bool_cols: tuple[str, ...] = ("is_observed", "is_imputed")
    int64_cols: tuple[str, ...] = ("days_since_obs",)


FX_RATES_SCHEMA = TableSchema(
    name="fx_rates",
    columns=(
        "date",
        "source",
        "pair",
        "ticker",
        "base_ccy",
        "quote_ccy",
        "rate_type",
        "open",
        "high",
        "low",
        "close",
        "value_buy",
        "value_sell",
        "is_observed",
        "is_imputed",
        "days_since_obs",
    ),
    float_cols=("open", "high", "low", "close", "value_buy", "value_sell"),
)

MACRO_MARKET_SCHEMA = TableSchema(
    name="macro_market",
    columns=(
        "date",
        "source",
        "series",
        "series_id",
        "ticker",
        "value",
        "open",
        "high",
        "low",
        "close",
        "is_observed",
        "is_imputed",
        "days_since_obs",
    ),
    float_cols=("value", "open", "high", "low", "close"),
)

STABLECOIN_MARKETS_SCHEMA = TableSchema(
    name="stablecoin_markets",
    columns=(
        "date",
        "venue",
        "symbol",
        "base",
        "quote",
        "timeframe",
        "active",
        "maker",
        "taker",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "is_observed",
        "is_imputed",
        "days_since_obs",
    ),
    float_cols=("maker", "taker", "open", "high", "low", "close", "volume"),
    bool_cols=("active", "is_observed", "is_imputed"),
)

STABLECOIN_SUPPLY_SCHEMA = TableSchema(
    name="stablecoin_supply",
    columns=(
        "date",
        "series",
        "circulating_usd",
        "is_observed",
        "is_imputed",
        "days_since_obs",
    ),
    float_cols=("circulating_usd",),
)

ALL_SCHEMAS: dict[str, TableSchema] = {
    schema.name: schema
    for schema in (
        FX_RATES_SCHEMA,
        MACRO_MARKET_SCHEMA,
        STABLECOIN_MARKETS_SCHEMA,
        STABLECOIN_SUPPLY_SCHEMA,
    )
}


def enforce_schema(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
    """Zapewnia komplet kolumn, ich kolejnosc oraz spojne typy przed zapisem Parquet."""
    out = df.copy()
    for col in schema.columns:
        if col not in out.columns:
            out[col] = pd.NA

    out = out[list(schema.columns)]

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date

    for col in schema.float_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    for col in schema.int64_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")

    for col in schema.bool_cols:
        out[col] = out[col].fillna(False).astype("bool")

    return out
