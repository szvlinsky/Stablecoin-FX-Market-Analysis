from datetime import date
from pathlib import Path
from typing import Any

import ccxt
import pytest
import yaml
from pydantic import ValidationError

from fxstable.config import Settings, load_settings


def valid() -> dict[str, Any]:
    return {
        "period": {
            "warmup_start_date": "2019-01-01",
            "start_date": "2020-01-01",
            "end_date": "2026-09-01",
        },
        "venues": {"binance": {}, "okx": {"page_limit": 100, "enabled": False}},
        "discovery": {"stable_bases": ["USDT", "USDC"], "fiat_quotes": ["TRY", "BRL"]},
    }


def load(tmp_path: Path, data: dict[str, Any]) -> Settings:
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_settings(path)


def test_loads_valid_settings(tmp_path: Path) -> None:
    settings = load(tmp_path, valid())
    assert settings.period.end_date == date(2026, 9, 1)
    assert settings.venues["okx"].page_limit == 100
    assert settings.discovery.fiat_quotes == ["TRY", "BRL"]


def test_enabled_venues_skips_disabled_ones(tmp_path: Path) -> None:
    assert list(load(tmp_path, valid()).enabled_venues()) == ["binance"]


def test_end_date_may_be_null(tmp_path: Path) -> None:
    data = valid()
    data["period"]["end_date"] = None
    assert load(tmp_path, data).period.end_date is None


def test_rejects_unparseable_date(tmp_path: Path) -> None:
    data = valid()
    data["period"]["end_date"] = "soon"
    with pytest.raises(ValidationError):
        load(tmp_path, data)


def test_rejects_end_before_start(tmp_path: Path) -> None:
    data = valid()
    data["period"]["end_date"] = "2019-06-01"
    with pytest.raises(ValidationError, match="end_date"):
        load(tmp_path, data)


def test_rejects_warmup_after_start(tmp_path: Path) -> None:
    data = valid()
    data["period"]["warmup_start_date"] = "2021-01-01"
    with pytest.raises(ValidationError, match="warmup_start_date"):
        load(tmp_path, data)


def test_rejects_unknown_key(tmp_path: Path) -> None:
    data = valid()
    data["oops"] = 1
    with pytest.raises(ValidationError):
        load(tmp_path, data)


def test_rejects_non_positive_page_limit(tmp_path: Path) -> None:
    data = valid()
    data["venues"]["okx"]["page_limit"] = 0
    with pytest.raises(ValidationError):
        load(tmp_path, data)


def test_requires_at_least_one_venue(tmp_path: Path) -> None:
    data = valid()
    data["venues"] = {}
    with pytest.raises(ValidationError):
        load(tmp_path, data)


def test_fingerprint_is_stable_and_sensitive_to_changes(tmp_path: Path) -> None:
    first = load(tmp_path, valid()).fingerprint()
    assert load(tmp_path, valid()).fingerprint() == first
    changed = valid()
    changed["discovery"]["fiat_quotes"].append("PLN")
    assert load(tmp_path, changed).fingerprint() != first


def test_effective_end_date_uses_fixed_date(tmp_path: Path) -> None:
    period = load(tmp_path, valid()).period
    assert period.effective_end_date(today=date(2030, 1, 1)) == date(2026, 9, 1)


def test_effective_end_date_defaults_to_yesterday(tmp_path: Path) -> None:
    data = valid()
    data["period"]["end_date"] = None
    period = load(tmp_path, data).period
    assert period.effective_end_date(today=date(2026, 12, 2)) == date(2026, 12, 1)


def test_repository_params_file_is_valid() -> None:
    """Pilnuje, żeby params.yaml z repo zawsze przechodził walidację (także w CI)."""
    assert load_settings().enabled_venues()


def test_repository_venue_ids_exist_in_ccxt() -> None:
    """Wyłapuje literówki i nieistniejące id giełd offline, bez pytania sieci."""
    unknown = sorted(set(load_settings().venues) - set(ccxt.exchanges))
    assert not unknown, f"Nieznane id giełd w params.yaml: {unknown}"
