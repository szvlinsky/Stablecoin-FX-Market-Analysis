"""Kontrakty tabel silver: kolejność kolumn, typy i sprawdzenie przed zapisem.

Typy: str, float, int, bool; any = bez rzutowania (czas, wartości nullable).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from fxstable.preprocessing.validate import PreprocessingError

Schema = dict[str, str]

CRYPTO_DAILY: Schema = {
    "venue": "str", "symbol": "str", "base": "str", "quote": "str",
    "date": "any", "open_time_utc": "any", "available_at_utc": "any",
    "open": "float", "high": "float", "low": "float", "close": "float", "volume": "float",
    "ret_log": "float", "gap_days": "float", "segment_id": "int",
    "zero_volume": "bool", "price_jump": "bool", "utc_aligned": "bool",
    "delisted": "bool", "history_capped": "bool", "volume_units_verified": "bool",
}  # fmt: skip

FX_DAILY: Schema = {
    "pair": "str", "date": "any",
    "open": "float", "high": "float", "low": "float", "close": "float",
    "ret_log": "float", "gap_days": "float",
    "snapshot_utc": "any", "available_at_utc": "any",
    "nonpositive": "bool", "stale_quote": "bool", "jump": "bool", "bad_tick": "bool",
}  # fmt: skip

REFERENCE_DAILY: Schema = {
    "name": "str", "source": "str", "date": "any", "value": "float",
    "available_at_utc": "any", "gap_days": "float", "nonpositive": "bool", "jump": "bool",
}  # fmt: skip

SERIES_STATS: Schema = {
    "venue": "str", "symbol": "str", "base": "str", "quote": "str", "active": "any",
    "first_day": "any", "last_day": "any", "n_obs": "int", "history_days": "int",
    "missing_share": "float", "longest_gap_days": "int", "zero_volume_share": "float",
    "open_hour_max": "float", "vol_median": "float",
}  # fmt: skip

SERIES_SELECTION: Schema = {
    "currency": "str", "role": "str", "venue": "str", "symbol": "str",
    "vol_median": "float", "first_day": "any", "last_day": "any", "source": "str",
}  # fmt: skip

CRYPTO_HOURLY: Schema = {
    "venue": "str", "symbol": "str", "base": "str", "quote": "str",
    "open_time_utc": "any", "available_at_utc": "any",
    "open": "float", "high": "float", "low": "float", "close": "float", "volume": "float",
}  # fmt: skip

FX_HOURLY: Schema = {
    "pair": "str", "open_time_utc": "any", "available_at_utc": "any",
    "open": "float", "high": "float", "low": "float", "close": "float",
}  # fmt: skip

OFFICIAL_FIXINGS: Schema = {
    "source": "str", "currency": "str", "date": "any", "rate": "float",
    "quoted_from_utc": "any", "quoted_to_utc": "any", "available_at_utc": "any",
}  # fmt: skip

MONTHLY_RATES: Schema = {
    "currency": "str", "country": "str", "month": "any",
    "premium_pct": "float", "parallel_rate": "float", "official_rate": "float",
    "volume_decile": "float", "openness": "float", "available_at_utc": "any",
}  # fmt: skip

P2P_PRICES: Schema = {
    "platform": "str", "fiat": "str", "time_utc": "any",
    "buy": "float", "sell": "float", "mid": "float", "available_at_utc": "any",
}  # fmt: skip

P2P_ADS: Schema = {
    "fiat": "str", "side": "str", "time_utc": "any", "rank": "float",
    "price": "float", "quantity": "float", "merchant": "bool", "available_at_utc": "any",
}  # fmt: skip

P2P_VENUES: Schema = {
    "fiat": "str", "venue": "str", "p2p": "bool", "ask": "float", "bid": "float",
    "quoted_utc": "any", "time_utc": "any", "available_at_utc": "any",
}  # fmt: skip

SCHEMAS: dict[str, Schema] = {
    "crypto_daily": CRYPTO_DAILY,
    "fx_daily": FX_DAILY,
    "reference_daily": REFERENCE_DAILY,
    "series_stats": SERIES_STATS,
    "series_selection": SERIES_SELECTION,
    "crypto_hourly": CRYPTO_HOURLY,
    "fx_hourly": FX_HOURLY,
    "official_fixings": OFFICIAL_FIXINGS,
    "monthly_rates": MONTHLY_RATES,
    "p2p_prices": P2P_PRICES,
    "p2p_ads": P2P_ADS,
    "p2p_venues": P2P_VENUES,
}

_CASTS: dict[str, Any] = {"float": "float64", "int": "int64", "bool": "bool"}


def empty(name: str) -> pd.DataFrame:
    """Pusta tabela o kontrakcie `name` (gdy brak danych wejściowych)."""
    return conform(pd.DataFrame(columns=list(SCHEMAS[name])), name)


def conform(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Wymusza kolumny, ich kolejność i typy; brak kolumny to błąd kontraktu."""
    schema = SCHEMAS[name]
    missing = [column for column in schema if column not in frame.columns]
    if missing:
        raise PreprocessingError(f"{name}: brak kolumn {missing}")
    out = frame[list(schema)].copy()
    for column, kind in schema.items():
        if kind in _CASTS:
            out[column] = out[column].astype(_CASTS[kind])
    return out.reset_index(drop=True)
