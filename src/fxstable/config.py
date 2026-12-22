from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fxstable.features.settings import FeaturesConfig
from fxstable.preprocessing.settings import PreprocessConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_CATALOG_DIR = PROJECT_ROOT / "data" / "catalog"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "preprocessing"
DEFAULT_FEATURES_DIR = PROJECT_ROOT / "data" / "features"
DEFAULT_FEATURES_REPORTS_DIR = PROJECT_ROOT / "reports" / "features"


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


class Split(_Strict):
    """Podział czasu modeli: trening początkowy, test walk-forward, potem test poza próbą (OOS).

    Test walk-forward trwa od dnia po `initial_train_end` do dnia przed `oos_start`. OOS nie
    wpływa na uczenie, strojenie ani wybór giełd (silver liczy statystyki selekcji do dnia
    przed `oos_start`).

    `prospective_start` (opcjonalny) to pierwszy dzień danych nietkniętych: leżą w raw, ale poza
    próbą (`sample.end` < `prospective_start`), więc nie wchodzą do silver ani gold. Służą do
    jednorazowego testu prospektywnego po zablokowaniu protokołu.
    """

    initial_train_end: date
    oos_start: date
    prospective_start: date | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.initial_train_end >= self.oos_start:
            raise ValueError("split.initial_train_end musi być wcześniejszy niż split.oos_start")
        return self


class CurrencyRules(_Strict):
    """Kryteria wejścia waluty do zakresu potwierdzającego; liczone tylko na okresie treningowym.

    Szum pomiarowy notowań (ujemna autokorelacja zwrotów, VR(5) poniżej 1) tworzy mechaniczną
    zależność między premią a celem, więc takie waluty zostają poza zakresami z `apply_to`.
    """

    apply_to: list[str] = Field(min_length=1)  # nazwy zakresów z features.scopes
    min_train_rows: int = Field(ge=1)  # wiersze próby wspólnej A i B do split.initial_train_end
    min_ar1: float  # dolny próg AR(1) zwrotu dziennego (winsoryzowanego 1%)
    min_vr5: float = Field(gt=0)  # dolny próg współczynnika wariancji VR(5)


class IngestConfig(_Strict):
    history_start: date
    overlap_days: int = Field(default=3, ge=0)
    workers: int = Field(default=4, ge=1)


class VenueConfig(_Strict):
    enabled: bool = True
    page_limit: int | None = Field(default=None, gt=0)  # None = domyślny limit giełdy
    # doba giełdy inna niż UTC: pobierz też świece 1h, z których silver składa dobę UTC
    hourly: bool = False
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
    chains: list[
        str
    ] = []  # łańcuchy (np. Tron, Ethereum): podaż symboli z chain_symbols na łańcuchu
    chain_symbols: list[str] = ["USDT"]


class FearGreedConfig(_Strict):
    url: str


class BisConfig(_Strict):
    """Dzienne stopy polityki banków centralnych z BIS (SDMX, CSV): podstawa cechy carry."""

    base_url: str
    dataflow: str  # agencja/identyfikator/wersja, np. BIS/WS_CBPOL/1.0
    areas: list[str] = Field(min_length=1)  # kody ISO-2 obszarów (US obowiązkowe: stopa bazowa)

    @model_validator(mode="after")
    def _has_us_benchmark(self) -> Self:
        if "US" not in self.areas:
            raise ValueError("bis.areas: wymagane US (stopa odniesienia dla carry)")
        return self


class ArgentinaSeriesConfig(_Strict):
    path: str  # ścieżka w API; stopy mają pole `valor`, kursy `compra` i `venta`
    lag_days: int = Field(ge=1)  # po ilu dniach od daty obserwacji uznajemy ją za dostępną


class ArgentinaConfig(_Strict):
    """Stopa depozytowa oraz kursy MEP i CCL z ArgentinaDatos (BIS skończył serię AR w 2025)."""

    base_url: str
    series: dict[str, ArgentinaSeriesConfig] = Field(min_length=1)


class FredSeriesConfig(_Strict):
    lag_days: int = Field(ge=0)  # po ilu dniach od daty obserwacji uznajemy ją za dostępną


class FredConfig(_Strict):
    base_url: str
    api_key_env: str
    series: dict[str, FredSeriesConfig] = Field(min_length=1)


# Sekcje warstw przetwarzania nie wchodzą do skrótu konfiguracji ingestii.
# Modelowanie (evaluation, model, mlflow) dojdzie w kolejnym kroku; szkic jest w params.yaml.
NON_INGEST_SECTIONS = {"sample", "split", "currency_rules", "preprocess", "features"}


class Settings(_Strict):
    ingest: IngestConfig
    ccxt: CcxtConfig
    yahoo_fx: YahooFxConfig
    yahoo_market: YahooMarketConfig
    bluelytics: BluelyticsConfig
    defillama: DefiLlamaConfig
    fear_greed: FearGreedConfig
    fred: FredConfig
    bis: BisConfig
    argentina: ArgentinaConfig
    sample: Sample
    split: Split
    currency_rules: CurrencyRules
    preprocess: PreprocessConfig
    features: FeaturesConfig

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
        feat = self.features
        outside = sorted(set(feat.currencies) - set(prep.currencies))
        if outside:
            raise ValueError(f"features.scopes: waluty spoza preprocess.currencies: {outside}")
        if set(feat.target_series) - set(prep.currencies):
            raise ValueError("features.target_series: waluty spoza preprocess.currencies")
        unknown_scopes = sorted(set(self.currency_rules.apply_to) - set(feat.scopes))
        if unknown_scopes:
            raise ValueError(
                f"currency_rules.apply_to: zakresy spoza features.scopes: {unknown_scopes}"
            )
        confirmatory = {
            c for name in self.currency_rules.apply_to for c in feat.scopes[name].currencies
        }
        unaudited = sorted(confirmatory - set(prep.audited_currencies))
        if unaudited:
            raise ValueError(
                f"zakresy z currency_rules.apply_to: waluty bez audytu pory notowań: {unaudited}"
            )
        split = self.split
        if split.prospective_start is not None and split.prospective_start <= self.sample.end:
            raise ValueError("split.prospective_start musi być po sample.end (dane nietknięte)")
        if not self.sample.start < split.initial_train_end < split.oos_start <= self.sample.end:
            raise ValueError("split musi mieścić się w oknie sample (start < train < oos <= end)")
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

    @property
    def selection_end(self) -> date:
        """Ostatni dzień statystyk selekcji giełd: dzień przed OOS (OOS nie wpływa na wybór)."""
        return self.split.oos_start - timedelta(days=1)

    def silver_fingerprint(self) -> str:
        """Skrót tego, co wyznacza wynik silver: okno próby, początek OOS i sekcja preprocess.

        Raport zapisany z innym skrótem jest nieaktualny (zmiana okna też go zmienia).
        """
        parts = (
            self.sample.model_dump_json(),
            str(self.split.oos_start),
            self.preprocess.fingerprint(),
        )
        canonical = "|".join(parts)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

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
