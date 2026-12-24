"""Ustawienia gold: sekcje `features` (panel dzienny) i `hypotheses` (tabele testów pracy)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from fxstable.strict import Strict


class Windows(Strict):
    """Okna w wierszach z obserwowanym kursem (dniach roboczych)."""

    short: int = Field(default=5, ge=2)
    medium: int = 21
    long: int = 63

    @model_validator(mode="after")
    def _increasing(self) -> Self:
        if not self.short < self.medium < self.long:
            raise ValueError("wymagane: windows.short < windows.medium < windows.long")
        return self


class ScopeConfig(Strict):
    currencies: list[str] = Field(min_length=1)


class FeaturesConfig(Strict):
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


class MonthlyTest(Strict):
    """H1: miesięczna premia krypto a późniejsza zmiana kursu oficjalnego (MFW, 59 walut)."""

    horizons: list[int] = Field(min_length=1)  # miesiące
    premium_threshold_pct: float = Field(gt=0)  # mediana 12-mies. premii powyżej progu = "high"
    closed_below: float = Field(gt=0, lt=1)  # indeks Chinna-Ito poniżej = rachunek zamknięty
    event_months: int = Field(ge=1)  # duża dewaluacja: osłabienie o ponad event_size_pct
    event_size_pct: float = Field(gt=0)  # w ciągu event_months


class OvernightTest(Strict):
    """H2: ruch USDT przy zamkniętym rynku a zmiana kursu równoległego na następnej sesji."""

    currency: str
    start: date  # pierwsza sesja (początek danych godzinowych)
    close_hour_utc: int = Field(ge=0, le=23)  # chwila notowania kursów lokalnych
    origin_hour_utc: int = Field(ge=0, le=23)  # chwila wydania prognozy, przed otwarciem rynku
    calendar: str  # kurs, którego nowe notowania wyznaczają dni sesyjne
    rates: dict[str, str]  # nazwa -> seria reference_daily; wymagany kurs `official`

    @model_validator(mode="after")
    def _known_rates(self) -> Self:
        if not {"official", self.calendar} <= set(self.rates):
            raise ValueError("overnight.rates: wymagane `official` i kurs z `calendar`")
        return self


class OfficialTest(Strict):
    """H3: cena P2P z rana poprzedniego dnia a kurs oficjalny banku centralnego (Boliwia)."""

    currency: str
    source: str  # źródło kursu w official_fixings
    platform: str  # platforma ofert w p2p_prices
    start: date  # pierwszy dzień kursu wyznaczanego z transakcji rynkowych
    origin_hour_utc: int = Field(ge=0, le=23)


class ClockTest(Strict):
    """H4: ta sama premia policzona po dacie i w chwili kwotowania kursu."""

    currencies: list[str] = Field(min_length=1)
    window: int = Field(ge=10)  # premia jako odchylenie od średniej z tylu poprzednich notowań
    # większa dzienna zmiana kursu (albo jej brak) to notowanie podejrzane, pomijane w teście
    max_change_pct: float = Field(gt=0)


class HypothesesConfig(Strict):
    monthly: MonthlyTest
    overnight: OvernightTest
    official: OfficialTest
    clock: ClockTest
