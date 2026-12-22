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

SCHEMAS: dict[str, Schema] = {
    "crypto_daily": CRYPTO_DAILY,
    "fx_daily": FX_DAILY,
    "reference_daily": REFERENCE_DAILY,
    "series_stats": SERIES_STATS,
    "series_selection": SERIES_SELECTION,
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
