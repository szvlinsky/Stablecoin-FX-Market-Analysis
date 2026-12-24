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
    # porównywane przy wykrywaniu korekt; `available_at_utc` też, bo zmiana reguły dostępności
    # musi dać nową wersję rekordu
    values: tuple[str, ...]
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
    values=("open", "high", "low", "close", "volume", "available_at_utc"),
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
    values=("open", "high", "low", "close", "available_at_utc"),
    partition=("pair",),
    time_col="date",
)

YAHOO_FX_HOURLY = Dataset(
    name="yahoo_fx_hourly",
    columns=(
        *_string("pair", "ticker"),
        Column("open_time_utc", "timestamp"),
        *_float("open", "high", "low", "close"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("pair", "open_time_utc"),
    values=("open", "high", "low", "close", "available_at_utc"),
    partition=("pair",),
    time_col="open_time_utc",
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
    values=("open", "high", "low", "close", "available_at_utc"),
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
    values=("value_buy", "value_sell", "available_at_utc"),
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
    values=("circulating_usd", "available_at_utc"),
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
    values=("value", "available_at_utc"),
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
    values=("value", "available_at_utc"),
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
    values=("value", "available_at_utc"),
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
    values=("value", "available_at_utc"),
    partition=(),
    time_col="date",
)

# Kursy oficjalne: `value` jednostek quote_ccy za 1 base_ccy; `date` to dzień kwotowania
OFFICIAL_FIXINGS = Dataset(
    name="official_fixings",
    columns=(
        *_string("source", "base_ccy", "quote_ccy"),
        Column("date", "date"),
        *_float("value"),
        Column("quoted_from_utc", "timestamp"),
        Column("quoted_to_utc", "timestamp"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("source", "quote_ccy", "date"),
    values=("value", "quoted_from_utc", "quoted_to_utc", "available_at_utc"),
    partition=("source",),
    time_col="date",
)

IMF_CPER = Dataset(
    name="imf_cper",
    columns=(
        *_string("currency", "country"),
        Column("month", "date"),  # pierwszy dzień miesiąca; wartości to średnie miesięczne
        *_float("premium_pct", "parallel_rate", "official_rate", "volume_decile"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("currency", "country", "month"),
    values=("premium_pct", "parallel_rate", "official_rate", "volume_decile", "available_at_utc"),
    partition=(),
    time_col="month",
)

KAOPEN = Dataset(
    name="kaopen",
    columns=(
        *_string("country"),
        Column("year", "date"),  # 1 stycznia roku, którego dotyczy indeks
        *_float("openness"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("country", "year"),
    values=("openness", "available_at_utc"),
    partition=(),
    time_col="year",
)

P2P_PRICES = Dataset(
    name="p2p_prices",
    columns=(
        *_string("platform", "fiat", "side"),  # side: buy | sell | mid
        Column("time_utc", "timestamp"),
        *_float("low", "high", "median", "vwap"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("platform", "fiat", "side", "time_utc"),
    values=("low", "high", "median", "vwap", "available_at_utc"),
    partition=("platform", "fiat", "side"),
    time_col="time_utc",
)

# Zrzuty z chwili pobrania (Binance i CriptoYa nie udostępniają historii); bez danych handlarzy
P2P_ADS = Dataset(
    name="p2p_ads",
    columns=(
        *_string("fiat", "side"),
        Column("time_utc", "timestamp"),
        *_float("rank", "price", "quantity", "min_fiat", "max_fiat", "month_orders"),
        Column("merchant", "bool"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("fiat", "side", "time_utc", "rank"),
    values=("price", "quantity", "min_fiat", "max_fiat", "month_orders", "merchant"),
    partition=("fiat",),
    time_col="time_utc",
)

P2P_VENUES = Dataset(
    name="p2p_venues",
    columns=(
        *_string("fiat", "venue"),
        Column("p2p", "bool"),
        *_float("ask", "bid"),
        Column("quoted_utc", "timestamp"),
        Column("time_utc", "timestamp"),
        Column("available_at_utc", "timestamp"),
    ),
    key=("fiat", "venue", "time_utc"),
    values=("p2p", "ask", "bid", "quoted_utc"),
    partition=("fiat",),
    time_col="time_utc",
)

ALL_DATASETS = (
    CCXT_OHLCV,
    CCXT_MARKETS,
    YAHOO_FX,
    YAHOO_FX_HOURLY,
    YAHOO_MARKET,
    BLUELYTICS,
    DEFILLAMA_STABLECOINS,
    FRED,
    FEAR_GREED,
    BIS_POLICY_RATES,
    ARGENTINA_RATES,
    OFFICIAL_FIXINGS,
    IMF_CPER,
    KAOPEN,
    P2P_PRICES,
    P2P_ADS,
    P2P_VENUES,
)
