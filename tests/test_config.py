from collections.abc import Callable
from datetime import date

import ccxt
import pytest
from pydantic import ValidationError

from fxstable.config import Settings, load_settings
from fxstable.features.settings import OvernightTest


def test_loads_valid_settings(make_settings: Callable[..., Settings]) -> None:
    settings = make_settings()
    assert settings.ingest.history_start.isoformat() == "2026-01-01"
    assert settings.ccxt.venues["alpha"].page_limit == 4
    assert settings.fred.series["VIXCLS"].release == "daily"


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


def test_hourly_fx_requires_a_ticker(make_settings: Callable[..., Settings]) -> None:
    assert make_settings(yahoo_fx={"hourly": ["TRY"]}).yahoo_fx.hourly == ["TRY"]
    with pytest.raises(ValidationError, match="bez tickera"):
        make_settings(yahoo_fx={"hourly": ["XXX"]})


def test_overnight_test_requires_the_official_rate(make_settings: Callable[..., Settings]) -> None:
    overnight = make_settings().hypotheses.overnight.model_dump() | {"rates": {"mep": "x"}}
    with pytest.raises(ValidationError, match="official"):
        OvernightTest.model_validate(overnight)


def test_rejects_unparseable_history_start(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError):
        make_settings(ingest={"history_start": "soon"})


def test_fingerprint_is_stable_and_sensitive_to_changes(
    make_settings: Callable[..., Settings],
) -> None:
    first = make_settings().fingerprint()
    assert make_settings().fingerprint() == first
    assert make_settings(ccxt={"currencies": ["TRY"]}).fingerprint() != first


def test_silver_fingerprint_reacts_to_sample_and_preprocess(
    make_settings: Callable[..., Settings],
) -> None:
    base = make_settings().silver_fingerprint()
    assert make_settings().silver_fingerprint() == base
    assert make_settings(sample={"end": "2026-01-29"}).silver_fingerprint() != base
    assert make_settings(preprocess={"max_age_days": {"ccxt": 2}}).silver_fingerprint() != base
    # sekcja features nie zmienia wyniku silver
    assert make_settings(features={"lags": [1]}).silver_fingerprint() == base


def test_split_must_be_ordered_and_fit_the_sample(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValidationError, match="split"):
        make_settings(split={"initial_train_end": "2026-01-20", "oos_start": "2026-01-20"})
    with pytest.raises(ValidationError, match="split"):
        make_settings(split={"oos_start": "2026-02-10"})  # po końcu próby


def test_selection_window_ends_with_the_training_period(
    make_settings: Callable[..., Settings],
) -> None:
    base = make_settings()
    assert base.selection_end == date(2026, 1, 14)
    longer = make_settings(split={"initial_train_end": "2026-01-15"})
    assert longer.selection_end == date(2026, 1, 15)
    assert longer.silver_fingerprint() != base.silver_fingerprint()
    # początek OOS nie wpływa na wybór giełd, więc nie zmienia wyniku silver
    later_oos = make_settings(split={"oos_start": "2026-01-22"})
    assert later_oos.silver_fingerprint() == base.silver_fingerprint()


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


def test_currency_rules_must_point_at_existing_scopes(
    make_settings: Callable[..., Settings],
) -> None:
    with pytest.raises(ValidationError, match="currency_rules"):
        make_settings(currency_rules={"apply_to": ["nieistniejacy"]})


def test_confirmatory_scopes_require_audited_currencies(
    make_settings: Callable[..., Settings],
) -> None:
    with pytest.raises(ValidationError, match="bez audytu"):
        make_settings(preprocess={"audited_currencies": []})
    with pytest.raises(ValidationError, match="audited_currencies"):
        make_settings(preprocess={"audited_currencies": ["TRY", "XXX"]})


def test_prospective_start_must_follow_the_sample(make_settings: Callable[..., Settings]) -> None:
    make_settings(split={"prospective_start": "2026-02-01"})
    with pytest.raises(ValidationError, match="prospective_start"):
        make_settings(split={"prospective_start": "2026-01-30"})  # = sample.end


def test_raw_asof_must_have_a_zone_and_follow_the_sample(
    make_settings: Callable[..., Settings],
) -> None:
    frozen = make_settings(sample={"raw_asof": "2026-01-31T12:00:00Z"})
    assert frozen.sample.raw_asof is not None
    with pytest.raises(ValidationError, match="raw_asof"):
        make_settings(sample={"raw_asof": "2026-01-30T23:00:00Z"})  # ostatni dzień próby trwa
    with pytest.raises(ValidationError, match="timezone"):
        make_settings(sample={"raw_asof": "2026-01-31T12:00:00"})
