from collections.abc import Callable

import ccxt
import pytest
from pydantic import ValidationError

from fxstable.config import Settings, load_settings


def test_loads_valid_settings(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    assert settings.ingest.history_start.isoformat() == "2026-01-01"
    assert settings.ccxt.venues["alpha"].page_limit == 4
    assert settings.fred.series["VIXCLS"].lag_days == 2


def test_enabled_venues_skips_disabled_ones(make_settings: Callable[..., Settings]) -> None:
    assert list(make_settings().enabled_venues()) == ["alpha", "beta"]


def test_resolve_venues_defaults_and_explicit_override(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings()
    assert settings.resolve_venues() == ["alpha", "beta"]
    assert settings.resolve_venues(["gamma"]) == ["gamma"]
    with pytest.raises(ValueError, match="nope"):
        settings.resolve_venues(["nope"])


def test_rejects_unknown_key(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError):
        make_settings(oops=1)


def test_rejects_non_positive_page_limit(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError):
        make_settings(ccxt={"venues": {"alpha": {"page_limit": 0}}})


def test_rejects_extra_pairs_for_unknown_venue(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="extra_pairs"):
        make_settings(ccxt={"extra_pairs": {"nope": ["BTC/USDT"]}})


def test_rejects_unparseable_history_start(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError):
        make_settings(ingest={"history_start": "soon"})


def test_fingerprint_is_stable_and_sensitive_to_changes(
    make_settings: Callable[..., Settings],
) -> None:
    first = make_settings().fingerprint()
    assert make_settings().fingerprint() == first
    assert make_settings(ccxt={"currencies": ["TRY"]}).fingerprint() != first


def test_repository_params_file_is_valid() -> None:
    """Pilnuje, żeby params.yaml z repo zawsze przechodził walidację (także w CI)."""
    settings = load_settings()
    assert "binance" in settings.enabled_venues()
    assert settings.ccxt.venues["luno"].credentials_env == {
        "apiKey": "LUNO_API_KEY",
        "secret": "LUNO_API_SECRET",
    }


def test_repository_venue_ids_exist_in_ccxt() -> None:
    """Wyłapuje literówki i nieistniejące id giełd offline, bez pytania sieci."""
    unknown = sorted(set(load_settings().ccxt.venues) - set(ccxt.exchanges))
    assert not unknown, f"Nieznane id giełd w params.yaml: {unknown}"
