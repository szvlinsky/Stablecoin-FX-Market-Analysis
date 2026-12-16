from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fxstable.preprocessing.settings import PreprocessConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_CATALOG_DIR = PROJECT_ROOT / "data" / "catalog"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "preprocessing"


class _Strict(BaseModel):
    """Niezmienne modele, które odrzucają nieznane klucze (literówki w YAML)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Sample(_Strict):
    """Okno badania wspólne dla silver i gold; zamrożone (nigdy z zegara systemowego)."""

    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("sample.start musi być nie późniejszy niż sample.end")
        return self


class IngestConfig(_Strict):
    history_start: date
    overlap_days: int = Field(default=3, ge=0)
    workers: int = Field(default=4, ge=1)


class VenueConfig(_Strict):
    enabled: bool = True
    page_limit: int | None = Field(default=None, gt=0)  # None = domyślny limit giełdy
    credentials_env: dict[str, str] = {}  # opcja CCXT -> nazwa zmiennej środowiskowej


class CcxtConfig(_Strict):
    stable_bases: list[str] = Field(min_length=1)
    currencies: list[str] = Field(min_length=1)
    venues: dict[str, VenueConfig] = Field(min_length=1)
    extra_pairs: dict[str, list[str]] = {}

    @model_validator(mode="after")
    def _extra_pairs_use_known_venues(self) -> Self:
        unknown = sorted(set(self.extra_pairs) - set(self.venues))
        if unknown:
            raise ValueError(f"extra_pairs wskazuje giełdy spoza venues: {unknown}")
        return self


class YahooFxConfig(_Strict):
    tickers: dict[str, str] = Field(min_length=1)


class YahooMarketConfig(_Strict):
    series: dict[str, str] = Field(min_length=1)


class BluelyticsConfig(_Strict):
    url: str


class DefiLlamaConfig(_Strict):
    base_url: str
    symbols: list[str] = Field(min_length=1)


class FearGreedConfig(_Strict):
    url: str


class FredSeriesConfig(_Strict):
    lag_days: int = Field(ge=0)  # po ilu dniach od daty obserwacji uznajemy ją za dostępną


class FredConfig(_Strict):
    base_url: str
    api_key_env: str
    series: dict[str, FredSeriesConfig] = Field(min_length=1)


# Sekcje warstwy gold (features, evaluation, model, mlflow) dojdą w kolejnym kroku;
# ich szkic jest w params.yaml (zakomentowany).
NON_INGEST_SECTIONS = {"sample", "preprocess"}


class Settings(_Strict):
    ingest: IngestConfig
    ccxt: CcxtConfig
    yahoo_fx: YahooFxConfig
    yahoo_market: YahooMarketConfig
    bluelytics: BluelyticsConfig
    defillama: DefiLlamaConfig
    fear_greed: FearGreedConfig
    fred: FredConfig
    sample: Sample
    preprocess: PreprocessConfig

    @model_validator(mode="after")
    def _preprocess_matches_ingestion(self) -> Self:
        """Spójność okna i silver z ingestią: silver nie może wymagać brakujących danych."""
        if self.sample.start < self.ingest.history_start:
            raise ValueError("sample.start jest przed ingest.history_start")
        prep = self.preprocess
        for currency in prep.currencies:
            if self.yahoo_fx.tickers.get(currency) != f"USD{currency}=X":
                raise ValueError(
                    f"preprocess.currencies: {currency} wymaga yahoo_fx USD{currency}=X"
                )
            if currency not in self.ccxt.currencies:
                raise ValueError(f"preprocess.currencies: {currency} nie ma w ccxt.currencies")
        refs = (prep.aux.usd_leg, prep.aux.btc, prep.aux.usdc_usdt)
        unknown = sorted({ref.venue for ref in refs} - set(self.ccxt.venues))
        if unknown:
            raise ValueError(f"preprocess.aux wskazuje giełdy spoza ccxt.venues: {unknown}")
        return self

    def enabled_venues(self) -> dict[str, VenueConfig]:
        return {name: cfg for name, cfg in self.ccxt.venues.items() if cfg.enabled}

    def resolve_venues(self, requested: Sequence[str] | None = None) -> list[str]:
        """Giełdy do uruchomienia: jawna lista (nadpisuje flagę enabled) albo włączone."""
        names = list(requested) if requested else list(self.enabled_venues())
        unknown = sorted(set(names) - set(self.ccxt.venues))
        if unknown:
            raise ValueError(f"Giełdy spoza params.yaml: {unknown}")
        return names

    def fingerprint(self) -> str:
        """Skrót konfiguracji pobierania: ten sam skrót = ta sama konfiguracja ingestii.

        Sekcje warstw przetwarzania (sample, preprocess) nie wchodzą do skrótu.
        """
        canonical = json.dumps(
            self.model_dump(mode="json", exclude=NON_INGEST_SECTIONS), sort_keys=True
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def load_settings(path: Path = DEFAULT_PARAMS_PATH) -> Settings:
    """Wczytuje i waliduje params.yaml."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings.model_validate(raw)
