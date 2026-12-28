"""Wspólna baza modeli konfiguracji (params.yaml)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    """Niezmienne modele, które odrzucają nieznane klucze (literówki w YAML)."""

    model_config = ConfigDict(frozen=True, extra="forbid")
