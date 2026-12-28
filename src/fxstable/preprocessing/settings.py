"""Ustawienia silver: sekcja `preprocess` w params.yaml (okno próby jest w `sample`)."""

from __future__ import annotations

import hashlib
import json
from typing import Self

from pydantic import Field, field_validator, model_validator

from fxstable.strict import Strict


class PairRef(Strict):
    venue: str
    symbol: str


class ManualPick(Strict):
    primary: PairRef
    secondary: PairRef | None = None


class SelectionConfig(Strict):
    stablecoin: str = "USDT"
    min_history_days: int = Field(default=180, ge=0)
    max_missing_share: float = Field(default=0.15, ge=0, le=1)
    max_zero_volume_share: float = Field(default=0.10, ge=0, le=1)
    min_median_volume: float = Field(default=20_000, ge=0)  # mediana dzienna w oknie, ~USD
    # odch. std. dziennej zmiany premii względem lidera wolumenu tej samej waluty
    max_noise_ratio: float = Field(default=1.5, gt=0)
    min_noise_days: int = Field(default=60, ge=10)  # mniej wspólnych dni = brak oceny szumu
    require_utc_open: bool = False  # as-of obsługuje doby inne niż UTC; true = tylko doba UTC
    manual: dict[str, ManualPick] = {}


class JumpLog(Strict):
    crypto: float = Field(default=0.15, gt=0)
    fx: float = Field(default=0.05, gt=0)
    market: float = Field(default=0.10, gt=0)


class FlagsConfig(Strict):
    max_gap_days: int = Field(default=14, ge=1)  # dłuższa luka dzieli serię na segmenty
    jump_log: JumpLog = JumpLog()


class ConsensusConfig(Strict):
    """Cena konsensusowa: mediana cen USDT/waluta z giełd spełniających reguły selekcji."""

    min_venues: int = Field(default=2, ge=1)  # mniej świeżych giełd w dniu = brak wartości


class AuxConfig(Strict):
    usd_leg: PairRef
    btc: PairRef
    usdc_usdt: PairRef


AGE_SOURCES = (
    "ccxt", "yahoo_market", "fred", "defillama", "bluelytics", "fear_greed", "bis", "argentina",
)  # fmt: skip


class PreprocessConfig(Strict):
    currencies: list[str] = Field(min_length=1)
    crypto_extra_lag_days: int = Field(default=0, ge=0, le=3)
    # waluty, dla których `fxstable audit fx-timing` potwierdził porę migawki i okno high/low
    # Yahoo; pozostałe dostają zakres FX opóźniony o dodatkowy dzień (patrz panel)
    audited_currencies: list[str] = []
    selection: SelectionConfig = SelectionConfig()
    flags: FlagsConfig = FlagsConfig()
    consensus: ConsensusConfig = ConsensusConfig()
    aux: AuxConfig
    max_age_days: dict[str, int]

    @field_validator("max_age_days")
    @classmethod
    def _known_sources(cls, value: dict[str, int]) -> dict[str, int]:
        unknown = sorted(set(value) - set(AGE_SOURCES))
        if unknown:
            raise ValueError(f"max_age_days: nieznane źródła {unknown}; dozwolone: {AGE_SOURCES}")
        if "ccxt" not in value:
            raise ValueError("max_age_days: wymagany limit dla źródła ccxt (też ocena delistingu)")
        if any(limit < 0 for limit in value.values()):
            raise ValueError("max_age_days: limity muszą być >= 0")
        return value

    @model_validator(mode="after")
    def _audited_are_known_currencies(self) -> Self:
        unknown = sorted(set(self.audited_currencies) - set(self.currencies))
        if unknown:
            raise ValueError(f"audited_currencies: waluty spoza currencies: {unknown}")
        return self

    @model_validator(mode="after")
    def _manual_picks_are_for_known_currencies(self) -> Self:
        unknown = sorted(set(self.selection.manual) - set(self.currencies))
        if unknown:
            raise ValueError(f"selection.manual: waluty spoza currencies: {unknown}")
        return self

    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
