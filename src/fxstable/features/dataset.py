"""Budowa zbioru gold: cechy i cele na wierszach z obserwowanym kursem, słownik cech i raport."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fxstable.config import Settings
from fxstable.contracts import Table
from fxstable.features.groups import PARALLEL_RATES
from fxstable.features.registry import FeatureError, GroupSpec, registered, resolve
from fxstable.features.settings import FeaturesConfig
from fxstable.features.targets import add_targets

DATASET = Table("dataset", key=("currency", "date"))  # kolumny zależą od `features.groups`

ColumnsByGroup = dict[str, list[str]]


@dataclass(frozen=True)
class FeaturePaths:
    processed_dir: Path
    features_dir: Path
    reports_dir: Path

    def hypothesis(self, name: str) -> Path:
        return self.features_dir / "hypotheses" / f"{name}.parquet"

    @property
    def panel(self) -> Path:
        return self.processed_dir / "panel_daily.parquet"

    @property
    def dataset(self) -> Path:
        return self.features_dir / "dataset.parquet"

    @property
    def dictionary(self) -> Path:
        return self.features_dir / "dictionary.csv"


def needed_groups(cfg: FeaturesConfig) -> list[GroupSpec]:
    """Grupy używane przez którykolwiek zestaw (kolejność stabilna)."""
    known = registered()
    names = dict.fromkeys(g for name in cfg.groups for g in resolve(cfg.groups, name))
    return [known[name] for name in names]


def target_level(p: pd.DataFrame, currency: str, cfg: FeaturesConfig) -> pd.Series:
    """Poziom celu: kurs oficjalny (Yahoo) albo kurs równoległy (dla walut z takim kursem)."""
    if cfg.target_series.get(currency, "official") == "parallel":
        if currency not in PARALLEL_RATES:
            raise FeatureError(f"{currency}: brak kursu równoległego w danych")
        return p[PARALLEL_RATES[currency][0]]
    return p["fx"]


def check_requirements(panel: pd.DataFrame, specs: list[GroupSpec]) -> None:
    missing = {s.name: [c for c in s.requires if c not in panel.columns] for s in specs}
    missing = {name: cols for name, cols in missing.items() if cols}
    if missing:
        raise FeatureError(
            f"brak kolumn w panelu: {missing}. Pobierz brakujące źródła (fxstable ingest) "
            "i odtwórz silver (fxstable preprocess all)"
        )


def currency_frame(
    panel: pd.DataFrame, currency: str, specs: list[GroupSpec], cfg: FeaturesConfig
) -> tuple[pd.DataFrame, ColumnsByGroup]:
    """Cechy i cele jednej waluty na jej wierszach decyzyjnych (kurs obserwowany i dodatni)."""
    p = panel[panel["currency"] == currency].sort_values("date").reset_index(drop=True)
    p["lvl"] = target_level(p, currency, cfg)
    p = p[p["lvl"] > 0].reset_index(drop=True)
    parts = {spec.name: spec.fn(p, cfg) for spec in specs}
    features = pd.concat(parts.values(), axis=1)
    duplicated = features.columns[features.columns.duplicated()].tolist()
    if duplicated:
        raise FeatureError(f"powtórzone nazwy cech: {duplicated}")
    frame = pd.concat(
        [p[["currency", "date", "lvl"]], features, add_targets(p, cfg.horizons, cfg.vol_horizons)],
        axis=1,
    )
    nan = pd.Series(np.nan, index=frame.index)
    frame["has_stablecoin"] = (
        frame.get("prem_dev", nan).notna() & frame.get("prem_chg_short", nan).notna()
    )
    return frame, {name: list(part.columns) for name, part in parts.items()}


def feature_dictionary(
    columns: ColumnsByGroup, specs: list[GroupSpec], cfg: FeaturesConfig
) -> pd.DataFrame:
    """Słownik: cecha, grupa, opis, wymagane kolumny panelu i przynależność do zestawów."""
    members = {name: set(resolve(cfg.groups, name)) for name in cfg.groups}
    rows = []
    for spec in specs:
        for column in columns[spec.name]:
            row: dict[str, Any] = {"cecha": column, "grupa": spec.name, "opis": spec.description}
            row["wymaga"] = ", ".join(spec.requires)
            row.update({f"w_{name}": spec.name in group for name, group in members.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def build_dataset(
    panel: pd.DataFrame, cfg: FeaturesConfig, start: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Zbiór gold od `start`, słownik cech i liczba wartości ±inf zamienionych na NaN.

    Cechy liczone są na pełnej historii panelu (okna wsteczne), a do zbioru trafiają dopiero
    wiersze od początku próby, więc osobna flaga rozgrzewki nie jest potrzebna. Gold niczego
    nie skaluje ani nie przycina: wszystko, co zależy od podziału na trening i test
    (skalowanie, przycinanie etykiet), należy do warstwy modelowania.
    """
    specs = needed_groups(cfg)
    check_requirements(panel, specs)
    absent = [c for c in cfg.currencies if c not in set(panel["currency"])]
    if absent:
        raise FeatureError(f"waluty spoza panelu: {absent}")
    built = [currency_frame(panel, c, specs, cfg) for c in cfg.currencies]
    data = pd.concat([frame for frame, _ in built], ignore_index=True)
    numeric = data.select_dtypes("number").columns
    infinite = int(np.isinf(data[numeric].to_numpy(dtype=float)).sum())
    data[numeric] = data[numeric].replace([np.inf, -np.inf], np.nan)
    data = data[data["date"] >= start].sort_values(["currency", "date"]).reset_index(drop=True)
    return data, feature_dictionary(built[0][1], specs, cfg), infinite


def build_report(
    data: pd.DataFrame, dictionary: pd.DataFrame, cfg: FeaturesConfig, infinite: int
) -> dict[str, Any]:
    """Liczności, pokrycie celów i udział braków wg grup oraz waluty (do kontroli jakości)."""
    by_currency = data.groupby("currency")
    missing_share: dict[str, dict[str, float]] = {}
    for currency, part in by_currency:
        shares = {
            str(group): round(float(part[list(cols)].isna().mean().mean()), 3)
            for group, cols in dictionary.groupby("grupa")["cecha"].agg(list).items()
        }
        missing_share[str(currency)] = shares
    unavailable = {
        c: [g for g, s in shares.items() if s == 1.0] for c, shares in missing_share.items()
    }
    return {
        "features_fingerprint": cfg.fingerprint(),
        "lookback_rows": cfg.lookback_rows,
        "rows": {str(c): int(n) for c, n in by_currency.size().items()},
        "rows_with_stablecoin": {
            str(c): int(v) for c, v in by_currency["has_stablecoin"].sum().items()
        },
        "rows_with_target": {
            col: {str(c): int(v) for c, v in by_currency[col].count().items()}
            for col in data.columns
            if col[0] in "yv" and col[1:].isdigit()
        },
        "missing_share_by_group": missing_share,
        "groups_without_data": {c: g for c, g in unavailable.items() if g},
        "infinite_replaced": infinite,
    }


def run_features(settings: Settings, paths: FeaturePaths) -> dict[str, Any]:
    """Etap gold: panel silver -> data/features/dataset.parquet, dictionary.csv i raport."""
    if not paths.panel.exists():
        raise FeatureError(f"brak {paths.panel.name}: uruchom fxstable preprocess all")
    panel = pd.read_parquet(paths.panel)
    panel["date"] = pd.to_datetime(panel["date"])
    cfg = settings.features
    data, dictionary, infinite = build_dataset(panel, cfg, pd.Timestamp(settings.sample.start))
    DATASET.write(data, paths.dataset)
    dictionary.to_csv(paths.dictionary, index=False, lineterminator="\n")
    report = build_report(data, dictionary, cfg, infinite)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (paths.reports_dir / "features.json").write_text(text, encoding="utf-8", newline="\n")
    return report
