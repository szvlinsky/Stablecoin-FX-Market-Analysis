from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data" / "catalog" / "discovery.csv"


class _Strict(BaseModel):
    """Niezmienne modele, które odrzucają nieznane klucze (literówki w YAML)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Period(_Strict):
    warmup_start_date: date
    start_date: date
    end_date: date | None

    @model_validator(mode="after")
    def _check_dates(self) -> Self:
        if self.warmup_start_date > self.start_date:
            raise ValueError("warmup_start_date nie może być późniejsza niż start_date")
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError("end_date nie może być wcześniejsza niż start_date")
        return self

    def effective_end_date(self, today: date) -> date:
        """Ostatni kompletny dzień UTC: stały end_date albo wczoraj."""
        return self.end_date if self.end_date is not None else today - timedelta(days=1)


class VenueConfig(_Strict):
    enabled: bool = True
    page_limit: int | None = Field(default=None, gt=0)  # None = domyślny limit giełdy


class DiscoveryConfig(_Strict):
    stable_bases: list[str] = Field(min_length=1)
    fiat_quotes: list[str] = Field(min_length=1)


class Settings(_Strict):
    period: Period
    venues: dict[str, VenueConfig] = Field(min_length=1)
    discovery: DiscoveryConfig

    def enabled_venues(self) -> dict[str, VenueConfig]:
        return {name: cfg for name, cfg in self.venues.items() if cfg.enabled}

    def fingerprint(self) -> str:
        """Skrót konfiguracji: ten sam skrót = ta sama konfiguracja eksperymentu."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def load_settings(path: Path = DEFAULT_PARAMS_PATH) -> Settings:
    """Wczytuje i waliduje params.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings.model_validate(raw)
