from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fxstable.config import Settings
from fxstable.features.settings import FeaturesConfig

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
        "series": {"VIXCLS": {"release": "daily"}},
    },
    "fixings": {
        "ecb_url": "https://example.test/ecb.zip",
        "ecb_currencies": ["TRY"],
        "ptax_url": "https://example.test/ptax",
        "nbp_url": "https://example.test/nbp",
        "trm_url": "https://example.test/trm.json",
    },
    "imf": {
        "cper_url": "https://example.test/cper",
        "kaopen_url": "https://example.test/kaopen.dta",
    },
    "bolivia": {"base_url": "https://example.test/bolivia"},
    "p2p": {
        "fiats": ["ARS"],
        "yadio_url": "https://example.test/yadio",
        "binance_url": "https://example.test/ads",
        "criptoya_url": "https://example.test/criptoya",
    },
    "bis": {
        "base_url": "https://example.test/bis",
        "dataflow": "BIS/WS_CBPOL/1.0",
        "areas": ["US", "TR"],
    },
    "argentina": {
        "base_url": "https://example.test/ar",
        "series": {
            "deposit_30d": {"path": "tasas/depositos", "lag_days": 4},
            "mep": {"path": "dolares/bolsa", "lag_days": 1},
        },
    },
    "sample": {"start": "2026-01-05", "end": "2026-01-30"},
    "split": {"initial_train_end": "2026-01-14", "oos_start": "2026-01-20"},
    "currency_rules": {
        "apply_to": ["pooled"],
        "min_train_rows": 5,
        "min_ar1": -0.15,
        "min_vr5": 0.8,
    },
    "features": {
        "horizons": [1, 5],
        "vol_horizons": [5],
        "scopes": {"pooled": {"currencies": ["TRY"]}},
        "lags": [1, 2],
        "windows": {"short": 3, "medium": 5, "long": 10},
        "groups": {"model_a": ["base"], "model_b": ["model_a", "premium"]},
    },
    "preprocess": {
        "currencies": ["TRY"],
        "audited_currencies": ["TRY"],
        "aux": {
            "usd_leg": {"venue": "alpha", "symbol": "USDT/USD"},
            "btc": {"venue": "alpha", "symbol": "BTC/USDT"},
            "usdc_usdt": {"venue": "beta", "symbol": "USDC/USDT"},
        },
        "max_age_days": {"ccxt": 3},
    },
    "hypotheses": {
        "monthly": {
            "horizons": [3, 6],
            "premium_threshold_pct": 5,
            "closed_below": 0.5,
            "event_months": 3,
            "event_size_pct": 10,
        },
        "overnight": {
            "currency": "ARS",
            "start": "2024-01-03",
            "close_hour_utc": 20,
            "origin_hour_utc": 13,
            "calendar": "mep",
            "rates": {
                "mep": "argentina_mep",
                "blue": "bluelytics_blue",
                "official": "bluelytics_oficial",
            },
        },
        "official": {
            "currency": "BOB",
            "source": "bolivia",
            "platform": "binance_p2p",
            "start": "2024-01-20",
            "origin_hour_utc": 12,
        },
        "clock": {"currencies": ["BRL"], "window": 21, "max_change_pct": 5},
    },
    "evaluation": {
        "fixed_params": {
            "Ridge": {"alpha": 10},
            "XGBoost": {
                "n_estimators": 30,
                "max_depth": 1,
                "learning_rate": 0.1,
                "min_child_weight": 1,
                "reg_lambda": 1,
                "colsample_bytree": 1.0,
            },
        },
        "experiments": {
            "barometer": {
                "horizons": [3],
                "test_start": "2022-01-01",
                "min_train": 20,
                "nested_against": "random_walk",
            },
            "official": {
                "horizons": [1],
                "test_start": "2024-01-20",
                "min_train": 20,
                "nested_against": "model_a",
                "tuning": {
                    "block_months": 1,
                    "validation_start": "2024-01-10",
                    "validation_window": 30,
                    "trials": 2,
                    "tune_every": 20,
                    "refit_every": 20,
                },
            },
        },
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


GROUPS = {
    "model_a": [
        "base",
        "fx_range",
        "calendar",
        "risk",
        "us_macro",
        "global_risk",
        "carry",
        "commodities",
        "parallel",
    ],
    "model_b": [
        "model_a",
        "premium",
        "premium_cons",
        "supply",
        "supply_chain",
        "peg",
        "crypto_range",
        "sentiment",
        "weekend",
        "cross_venue",
    ],
}


@pytest.fixture
def make_config() -> Callable[..., FeaturesConfig]:
    """Fabryka konfiguracji cech dopasowanej do syntetycznego panelu (okna 3, 5, 10)."""

    def build(**overrides: object) -> FeaturesConfig:
        raw: dict[str, object] = {
            "horizons": [1, 5],
            "vol_horizons": [5],
            "scopes": {"pooled": {"currencies": ["ARS", "TRY"]}},
            "lags": [1, 2, 3],
            "windows": {"short": 3, "medium": 5, "long": 10},
            "groups": GROUPS,
        }
        return FeaturesConfig.model_validate({**raw, **overrides})

    return build


@pytest.fixture
def config(make_config: Callable[..., FeaturesConfig]) -> FeaturesConfig:
    return make_config()


@pytest.fixture
def make_panel() -> Callable[..., pd.DataFrame]:
    """Syntetyczny panel as-of: losowe błądzenia o stałym ziarnie, wszystkie kolumny silver."""

    def build(
        currencies: tuple[str, ...] = ("ARS", "TRY"), n: int = 80, end: str = "2026-01-30"
    ) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        dates = pd.bdate_range(end=end, periods=n)

        def walk(start: float, vol: float = 0.01) -> pd.Series:
            return pd.Series(start * np.exp(np.cumsum(rng.normal(0, vol, n))))

        frames = []
        for currency in currencies:
            fx, cr = walk(1000.0), walk(1010.0)
            usd = 1.0 + pd.Series(rng.normal(0, 0.001, n))
            frame = pd.DataFrame(
                {
                    "currency": currency,
                    "date": dates,
                    "fx": fx,
                    "fx_prev_high": fx * 1.01,
                    "fx_prev_low": fx * 0.99,
                    "cr_lc_close": cr,
                    "cr_lc_high": cr * 1.01,
                    "cr_lc_low": cr * 0.99,
                    "cr2_close": cr * 1.001,
                    "cr_usd_close": usd,
                    "usdc_usdt_close": 1.0 + pd.Series(rng.normal(0, 0.0005, n)),
                    "cr_cons_close": cr * (1 + pd.Series(rng.normal(0, 0.001, n))),
                    "cr_cons_n": 3.0,
                    "cr_cons_disp": 0.002 + pd.Series(rng.random(n)) * 0.001,
                    "bluelytics_blue": fx * 1.3,
                    "bluelytics_oficial": fx,
                    "fred_vixcls": 15 + walk(1.0, 0.02),
                    "fred_dgs10": 4 + walk(1.0, 0.003),
                    "fred_dgs2": 4 + walk(1.0, 0.003),
                    "fred_dff": 4.33,
                    "fred_dtwexemegs": walk(130.0, 0.002),
                    "yahoo_market_dxy": walk(104.0, 0.003),
                    "yahoo_market_spx": walk(5000.0, 0.01),
                    "yahoo_market_move": 90 + walk(1.0, 0.02),
                    "yahoo_market_eem": walk(45.0, 0.01),
                    "yahoo_market_emb": walk(90.0, 0.004),
                    "bis_us": 4.33,
                    "bis_tr": 45.0 + walk(1.0, 0.002),
                    "argentina_deposit_30d": 30.0,
                    "fear_greed_index": 50 + 10 * pd.Series(rng.normal(size=n)),
                }
            )
            for name in ("brent", "gold", "copper", "soybean", "coffee"):
                frame[f"yahoo_market_{name}"] = walk(50.0)
            for name in ("usdt", "usdc", "dai", "total"):
                frame[f"defillama_{name}"] = walk(1e9, 0.003)
            for name in ("tron", "ethereum"):
                frame[f"defillama_usdt_{name}"] = frame["defillama_usdt"] * 0.4
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    return build
