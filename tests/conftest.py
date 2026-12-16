from collections.abc import Callable
from copy import deepcopy
from typing import Any

import pytest

from fxstable.config import Settings

BASE: dict[str, Any] = {
    "ingest": {"history_start": "2026-01-01", "overlap_days": 3, "workers": 2},
    "ccxt": {
        "stable_bases": ["USDT", "USDC"],
        "currencies": ["TRY", "BRL"],
        "venues": {
            "alpha": {"enabled": True, "page_limit": 4, "credentials_env": {}},
            "beta": {"enabled": True, "page_limit": None, "credentials_env": {}},
            "gamma": {"enabled": False, "page_limit": None, "credentials_env": {}},
        },
        "extra_pairs": {},
    },
    "yahoo_fx": {"tickers": {"TRY": "USDTRY=X", "EUR": "EURUSD=X"}},
    "yahoo_market": {"series": {"SPX": "^GSPC"}},
    "bluelytics": {"url": "https://example.test/evolution.json"},
    "fear_greed": {"url": "https://example.test/fng/"},
    "defillama": {"base_url": "https://example.test", "symbols": ["USDT", "USDC"]},
    "fred": {
        "base_url": "https://example.test/fred",
        "api_key_env": "FRED_API_KEY",
        "series": {"VIXCLS": {"lag_days": 2}},
    },
    "sample": {"start": "2026-01-05", "end": "2026-01-30"},
    "preprocess": {
        "currencies": ["TRY"],
        "aux": {
            "usd_leg": {"venue": "alpha", "symbol": "USDT/USD"},
            "btc": {"venue": "alpha", "symbol": "BTC/USDT"},
            "usdc_usdt": {"venue": "beta", "symbol": "USDC/USDT"},
        },
        "max_age_days": {"ccxt": 3},
    },
}


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


@pytest.fixture
def make_settings() -> Callable[..., Settings]:
    """Fabryka ustawień testowych: pełna konfiguracja z nadpisaniami (dict-y są łączone)."""

    def make(**overrides: Any) -> Settings:
        return Settings.model_validate(_merge(deepcopy(BASE), overrides))

    return make
