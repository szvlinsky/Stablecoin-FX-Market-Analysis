"""Ustawienia gold: sekcja `features` w params.yaml."""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Windows(_Strict):
    """Okna w wierszach z obserwowanym kursem (dniach roboczych)."""

    short: int = Field(default=5, ge=2)
    medium: int = 21
    long: int = 63

    @model_validator(mode="after")
    def _increasing(self) -> Self:
        if not self.short < self.medium < self.long:
            raise ValueError("wymagane: windows.short < windows.medium < windows.long")
        return self


class ScopeConfig(_Strict):
    currencies: list[str] = Field(min_length=1)


class FeaturesConfig(_Strict):
    horizons: list[int] = Field(min_length=1)  # cele zwrotu: log(L_{t+h} / L_t)
    vol_horizons: list[int] = []  # cele zmienności (podzbiór horizons, h >= 2)
    scopes: dict[str, ScopeConfig] = Field(min_length=1)  # zakresy modeli (gold liczy ich sumę)
    target_series: dict[str, Literal["official", "parallel"]] = {}  # domyślnie: official
    windows: Windows = Windows()
    lags: list[int] = Field(min_length=1)
    groups: dict[str, list[str]]  # zestawy cech (model_a, model_b, ...) jako listy grup

    @field_validator("horizons", "vol_horizons", "lags")
    @classmethod
    def _positive_unique(cls, value: list[int]) -> list[int]:
        if any(v < 1 for v in value) or len(set(value)) != len(value):
            raise ValueError("wartości muszą być dodatnie i unikalne")
        return sorted(value)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not set(self.vol_horizons) <= set(self.horizons):
            raise ValueError("vol_horizons musi być podzbiorem horizons")
        if any(h < 2 for h in self.vol_horizons):
            raise ValueError("vol_horizons: h=1 to pojedynczy |zwrot| (za szumny), użyj h >= 2")
        # lazy: rejestr grup importuje pandas (walidacja nazw grup i zagnieżdżeń)
        from fxstable.features.registry import resolve

        for name in ("model_a", "model_b"):
            if name not in self.groups:
                raise ValueError(f"groups: brak zestawu {name}")
        for name in self.groups:
            resolve(self.groups, name)  # nieznane grupy i cykle zgłaszają błąd
        if not set(resolve(self.groups, "model_a")) <= set(resolve(self.groups, "model_b")):
            raise ValueError("model_a musi być podzbiorem model_b (modele zagnieżdżone)")
        return self

    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @property
    def currencies(self) -> list[str]:
        """Suma walut wszystkich zakresów (kolejność pierwszego wystąpienia)."""
        return list(dict.fromkeys(c for s in self.scopes.values() for c in s.currencies))

    @property
    def lookback_rows(self) -> int:
        """Najdłuższa historia wsteczna potrzebna cechom (wiersze)."""
        return max(self.windows.long, max(self.lags)) + 1
