"""Definicje zbiorów raw: kolumny, klucze, partycje. Jedno miejsce prawdy dla źródeł,
zapisu i katalogu.

Typy kolumn: string, float64, bool, timestamp (UTC), date.
Każdy zbiór dostaje dodatkowo kolumny metadanych pobrania (METADATA_COLUMNS).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str


METADATA_COLUMNS = (Column("fetched_at_utc", "timestamp"), Column("run_id", "string"))


@dataclass(frozen=True)
class Dataset:
    name: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]  # identyfikuje rekord
    values: tuple[str, ...]  # porównywane przy wykrywaniu korekt
    partition: tuple[str, ...]  # kolumny tworzące katalogi partycji
    time_col: str | None = None  # kolumna czasu do pobierania przyrostowego

    @property
    def all_columns(self) -> tuple[Column, ...]:
        return (*self.columns, *METADATA_COLUMNS)


def _string(*names: str) -> tuple[Column, ...]:
    return tuple(Column(n, "string") for n in names)


def _float(*names: str) -> tuple[Column, ...]:
    return tuple(Column(n, "float64") for n in names)


CCXT_OHLCV = Dataset(
    name="ccxt_ohlcv",
    columns=(
        *_string("venue", "symbol", "base", "quote", "timeframe"),
        Column("open_time_utc", "timestamp"),
        *_float("open", "high", "low", "close", "volume"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("venue", "symbol", "timeframe", "open_time_utc"),
    values=("open", "high", "low", "close", "volume"),
    partition=("timeframe", "venue", "symbol"),
    time_col="open_time_utc",
)

CCXT_MARKETS = Dataset(
    name="ccxt_markets",
    columns=(
        *_string("venue", "symbol", "base", "quote"),
        Column("active", "bool"),
        *_float("maker", "taker"),
    ),
    key=("venue", "symbol"),
    values=("active", "maker", "taker"),
    partition=("venue",),
)

YAHOO_FX = Dataset(
    name="yahoo_fx",
    columns=(
        *_string("pair", "ticker", "base_ccy", "quote_ccy"),
        Column("date", "date"),
        *_float("open", "high", "low", "close"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("pair", "date"),
    values=("open", "high", "low", "close"),
    partition=("pair",),
    time_col="date",
)

YAHOO_MARKET = Dataset(
    name="yahoo_market",
    columns=(
        *_string("series", "ticker"),
        Column("date", "date"),
        *_float("open", "high", "low", "close"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("series", "date"),
    values=("open", "high", "low", "close"),
    partition=("series",),
    time_col="date",
)

BLUELYTICS = Dataset(
    name="bluelytics",
    columns=(
        *_string("rate_type"),
        Column("date", "date"),
        *_float("value_buy", "value_sell"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("rate_type", "date"),
    values=("value_buy", "value_sell"),
    partition=(),
    time_col="date",
)

DEFILLAMA_STABLECOINS = Dataset(
    name="defillama_stablecoins",
    columns=(
        *_string("series"),
        Column("date", "date"),
        *_float("circulating_usd"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("series", "date"),
    values=("circulating_usd",),
    partition=("series",),
    time_col="date",
)

FRED = Dataset(
    name="fred",
    columns=(
        *_string("series_id"),
        Column("date", "date"),
        *_float("value"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("series_id", "date"),
    values=("value",),
    partition=("series_id",),
    time_col="date",
)

BIS_POLICY_RATES = Dataset(
    name="bis_policy_rates",
    columns=(
        *_string("area"),
        Column("date", "date"),
        *_float("value"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("area", "date"),
    values=("value",),
    partition=("area",),
    time_col="date",
)

ARGENTINA_RATES = Dataset(
    name="argentina_rates",
    columns=(
        *_string("series"),
        Column("date", "date"),
        *_float("value"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("series", "date"),
    values=("value",),
    partition=("series",),
    time_col="date",
)

FEAR_GREED = Dataset(
    name="fear_greed",
    columns=(
        Column("date", "date"),
        *_float("value"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("date",),
    values=("value",),
    partition=(),
    time_col="date",
)

ALL_DATASETS = (
    CCXT_OHLCV,
    CCXT_MARKETS,
    YAHOO_FX,
    YAHOO_MARKET,
    BLUELYTICS,
    DEFILLAMA_STABLECOINS,
    FRED,
    FEAR_GREED,
    BIS_POLICY_RATES,
    ARGENTINA_RATES,
)
