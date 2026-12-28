from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from fxstable.config import DEFAULT_PARAMS_PATH, Settings, load_settings
from fxstable.preprocessing.settings import PreprocessConfig

VALID: dict[str, Any] = {
    "currencies": ["TRY"],
    "aux": {
        "usd_leg": {"venue": "bitfinex", "symbol": "USDT/USD"},
        "btc": {"venue": "binance", "symbol": "BTC/USDT"},
        "usdc_usdt": {"venue": "binance", "symbol": "USDC/USDT"},
    },
    "max_age_days": {"ccxt": 3},
}


def test_repository_params_are_valid() -> None:
    settings = load_settings(DEFAULT_PARAMS_PATH)
    assert "TRY" in settings.preprocess.currencies
    assert settings.preprocess.crypto_extra_lag_days in (0, 1)
    assert settings.sample.start < settings.sample.end


def test_defaults_and_fingerprint() -> None:
    settings = PreprocessConfig.model_validate(VALID)
    assert not settings.selection.require_utc_open
    assert settings.flags.jump_log.fx == 0.05
    assert settings.fingerprint() == PreprocessConfig.model_validate(VALID).fingerprint()
    changed = PreprocessConfig.model_validate({**VALID, "crypto_extra_lag_days": 1})
    assert changed.fingerprint() != settings.fingerprint()


@pytest.mark.parametrize(
    "override",
    [
        {"max_age_days": {"ccxt": 3, "defillama_stablecoins": 7}},
        {"max_age_days": {"fred": 14}},  # brak limitu ccxt (używany też do oceny delistingu)
        {"max_age_days": {"ccxt": -1}},
        {"crypto_extra_lag_days": 9},
        {"currencies": []},
        {"selection": {"manual": {"ARS": {"primary": {"venue": "a", "symbol": "b"}}}}},
        {"oops": 1},
    ],
)
def test_invalid_settings_are_rejected(override: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PreprocessConfig.model_validate({**VALID, **override})


def test_manual_selection_is_parsed() -> None:
    manual = {"TRY": {"primary": {"venue": "binance", "symbol": "USDT/TRY"}}}
    settings = PreprocessConfig.model_validate({**VALID, "selection": {"manual": manual}})
    assert settings.selection.manual["TRY"].primary.venue == "binance"
    assert settings.selection.manual["TRY"].secondary is None


def test_sample_must_not_start_before_ingestion(make_settings: Callable[..., Settings]) -> None:
    make_settings()  # konfiguracja bazowa jest spójna
    with pytest.raises(ValidationError, match="history_start"):
        make_settings(sample={"start": "2025-12-01"})
    with pytest.raises(ValidationError, match="sample.start"):
        make_settings(sample={"start": "2026-02-01", "end": "2026-01-01"})


def test_preprocess_must_match_ingestion(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="USDPLN=X"):
        make_settings(preprocess={"currencies": ["PLN"], "audited_currencies": ["PLN"]})
    unknown_venue = {"usd_leg": {"venue": "nope", "symbol": "USDT/USD"}}
    with pytest.raises(ValidationError, match="nope"):
        make_settings(preprocess={"aux": unknown_venue})


def test_processing_sections_do_not_change_ingestion_fingerprint(
    make_settings: Callable[..., Settings],
) -> None:
    base = make_settings()
    changed = make_settings(preprocess={"crypto_extra_lag_days": 1}, sample={"end": "2026-01-29"})
    assert changed.preprocess.fingerprint() != base.preprocess.fingerprint()
    assert changed.fingerprint() == base.fingerprint()


def test_consensus_requires_at_least_one_venue(make_settings: Callable[..., Settings]) -> None:
    assert make_settings().preprocess.consensus.min_venues == 2
    with pytest.raises(ValidationError):
        make_settings(preprocess={"consensus": {"min_venues": 0}})
