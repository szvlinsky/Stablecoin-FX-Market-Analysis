"""Kontrakty tabel silver: kolumny z typami, klucz i kolejność chwil."""

from __future__ import annotations

from fxstable.contracts import Table

CRYPTO_DAILY = Table(
    "crypto_daily",
    key=("venue", "symbol", "open_time_utc"),
    columns={
        "venue": "str", "symbol": "str", "base": "str", "quote": "str",
        "date": "any", "open_time_utc": "any", "available_at_utc": "any",
        "open": "float", "high": "float", "low": "float", "close": "float", "volume": "float",
        "ret_log": "float", "gap_days": "float", "segment_id": "int",
        "zero_volume": "bool", "price_jump": "bool", "utc_aligned": "bool",
        "delisted": "bool", "history_capped": "bool", "volume_units_verified": "bool",
    },
    moments=("open_time_utc", "available_at_utc"),
)  # fmt: skip

FX_DAILY = Table(
    "fx_daily",
    key=("pair", "date"),
    columns={
        "pair": "str", "date": "any",
        "open": "float", "high": "float", "low": "float", "close": "float",
        "ret_log": "float", "gap_days": "float",
        "snapshot_utc": "any", "available_at_utc": "any",
        "nonpositive": "bool", "stale_quote": "bool", "jump": "bool", "bad_tick": "bool",
    },
    moments=("snapshot_utc", "available_at_utc"),
)  # fmt: skip

REFERENCE_DAILY = Table(
    "reference_daily",
    key=("name", "date"),
    columns={
        "name": "str", "source": "str", "date": "any", "value": "float",
        "available_at_utc": "any", "gap_days": "float", "nonpositive": "bool", "jump": "bool",
    },
)  # fmt: skip

SERIES_STATS = Table(
    "series_stats",
    key=("venue", "symbol"),
    columns={
        "venue": "str", "symbol": "str", "base": "str", "quote": "str", "active": "any",
        "first_day": "any", "last_day": "any", "n_obs": "int", "history_days": "int",
        "missing_share": "float", "longest_gap_days": "int", "zero_volume_share": "float",
        "open_hour_max": "float", "vol_median": "float",
    },
)  # fmt: skip

SERIES_CANDIDATES = Table(
    "series_candidates",
    key=("venue", "symbol"),
    columns={
        **SERIES_STATS.columns,
        "currency": "str", "stablecoin": "str", "reasons": "str", "qualifies": "bool",
        "noise_ratio": "float",
    },
)  # fmt: skip

SERIES_SELECTION = Table(
    "series_selection",
    key=("currency", "role"),
    columns={
        "currency": "str", "role": "str", "venue": "str", "symbol": "str",
        "vol_median": "float", "first_day": "any", "last_day": "any", "source": "str",
    },
)  # fmt: skip

CRYPTO_HOURLY = Table(
    "crypto_hourly",
    key=("venue", "symbol", "open_time_utc"),
    columns={
        "venue": "str", "symbol": "str", "base": "str", "quote": "str",
        "open_time_utc": "any", "available_at_utc": "any",
        "open": "float", "high": "float", "low": "float", "close": "float", "volume": "float",
    },
    moments=("open_time_utc", "available_at_utc"),
)  # fmt: skip

FX_HOURLY = Table(
    "fx_hourly",
    key=("pair", "open_time_utc"),
    columns={
        "pair": "str", "open_time_utc": "any", "available_at_utc": "any",
        "open": "float", "high": "float", "low": "float", "close": "float",
    },
    moments=("open_time_utc", "available_at_utc"),
)  # fmt: skip

OFFICIAL_FIXINGS = Table(
    "official_fixings",
    key=("source", "currency", "date"),
    columns={
        "source": "str", "currency": "str", "date": "any", "rate": "float",
        "quoted_from_utc": "any", "quoted_to_utc": "any", "available_at_utc": "any",
    },
    moments=("quoted_from_utc", "quoted_to_utc", "available_at_utc"),
)  # fmt: skip

MONTHLY_RATES = Table(
    "monthly_rates",
    key=("currency", "month"),
    columns={
        "currency": "str", "country": "str", "month": "any",
        "premium_pct": "float", "parallel_rate": "float", "official_rate": "float",
        "volume_decile": "float", "openness": "float", "available_at_utc": "any",
    },
)  # fmt: skip

P2P_PRICES = Table(
    "p2p_prices",
    key=("platform", "fiat", "time_utc"),
    columns={
        "platform": "str", "fiat": "str", "time_utc": "any",
        "buy": "float", "sell": "float", "mid": "float", "available_at_utc": "any",
    },
    moments=("time_utc", "available_at_utc"),
)  # fmt: skip

P2P_ADS = Table(
    "p2p_ads",
    key=("fiat", "side", "time_utc", "rank"),
    columns={
        "fiat": "str", "side": "str", "time_utc": "any", "rank": "float",
        "price": "float", "quantity": "float", "merchant": "bool", "available_at_utc": "any",
    },
)  # fmt: skip

P2P_VENUES = Table(
    "p2p_venues",
    key=("fiat", "venue", "time_utc"),
    columns={
        "fiat": "str", "venue": "str", "p2p": "bool", "ask": "float", "bid": "float",
        "quoted_utc": "any", "time_utc": "any", "available_at_utc": "any",
    },
)  # fmt: skip

# Kolumny panelu zależą od serii pomocniczych w params.yaml; niezmienniki czasu: `validate.py`
PANEL_DAILY = Table("panel_daily", key=("currency", "date"))
