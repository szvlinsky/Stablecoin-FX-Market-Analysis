"""Powtórzenie badania na nowszych danych, bez zmiany protokołu i bez nadpisywania pracy.

Zmienia się wyłącznie koniec próby. Cechy, modele, zakresy strojenia i początek testu zostają, więc
różnica wyników pochodzi z nowych danych. Porównanie ma dwie części: cała wydłużona próba oraz
tylko prognozy, których wyniku praca nie znała.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

from fxstable.config import Settings
from fxstable.features.dataset import FeaturePaths, run_features
from fxstable.features.hypotheses.build import run_hypotheses
from fxstable.modeling.experiments import KEYS, evaluate, save
from fxstable.preprocessing.pipeline import Paths, run_panel, run_select, run_standardize
from fxstable.report.build import build_report
from fxstable.report.inputs import Inputs

MEASURES = ["n", "r2_a", "r2_b", "p_cw_holm"]


def extended(settings: Settings, end: date) -> Settings:
    """Ta sama konfiguracja z późniejszym końcem próby i najnowszym stanem raw."""
    if end <= settings.sample.end:
        raise ValueError(f"koniec próby musi być po {settings.sample.end} (koniec próby pracy)")
    raw = settings.model_dump()
    raw["sample"] |= {"end": end, "raw_asof": None}
    raw["split"]["prospective_start"] = None
    return Settings.model_validate(raw)


def compare_metrics(
    thesis: pd.DataFrame, longer: pd.DataFrame, recent: pd.DataFrame
) -> pd.DataFrame:
    """Miary każdego modelu obok siebie: `_thesis`, `_longer` i `_recent`."""
    table = thesis[[*KEYS, *MEASURES]]
    for name, other in {"longer": longer, "recent": recent}.items():
        found = other if len(other) else pd.DataFrame(columns=[*KEYS, *MEASURES])
        renamed = found[[*KEYS, *MEASURES]].rename(columns={m: f"{m}_{name}" for m in MEASURES})
        table = table.merge(renamed, on=KEYS, how="left")
    return table.rename(columns={m: f"{m}_thesis" for m in MEASURES})


def compare_numbers(thesis: Path, longer: Path) -> pd.DataFrame:
    """Liczby cytowane w pracy i ich nowe wartości."""
    before, after = (
        {
            (section, label): value
            for section, values in json.loads(path.read_text(encoding="utf-8")).items()
            for label, value in values.items()
        }
        for path in (thesis, longer)
    )
    rows = [(*key, value, after.get(key)) for key, value in before.items()]
    table = pd.DataFrame(rows, columns=["section", "label", "thesis", "longer"])
    changed = table["thesis"].ne(table["longer"]) & table[["thesis", "longer"]].notna().any(axis=1)
    return table.assign(changed=changed)


def replicate(
    settings: Settings,
    end: date,
    raw_dir: Path,
    thesis_dir: Path,
    evaluation_dir: Path,
    folder: Path,
    log: Callable[[str], None] = lambda text: None,
) -> pd.DataFrame:
    """Liczy badanie do dnia `end` w katalogu `folder` i zwraca porównanie R² z pracą."""
    longer = extended(settings, end)
    thesis = pd.read_csv(evaluation_dir / "metrics.csv")
    silver, gold, reports = folder / "processed", folder / "features", folder / "reports"

    log("silver")
    paths = Paths(raw_dir, silver, reports)
    for stage in (run_select, run_standardize, run_panel):
        stage(longer, paths)
    log("gold")
    features = FeaturePaths(silver, gold, reports)
    run_features(longer, features)
    run_hypotheses(longer, features)
    log("prognozy (kilka minut)")
    result = evaluate(longer, gold, seen=pd.read_parquet(evaluation_dir / "forecasts.parquet"))
    assert result.recent is not None
    save(result.whole(), folder / "evaluation", reports)
    result.recent.to_csv(folder / "evaluation" / "metrics_recent.csv", index=False)
    log("raport")
    build_report(Inputs(longer, silver, gold, folder / "evaluation"), folder / "report")

    metrics = compare_metrics(thesis, result.metrics, result.recent)
    metrics.to_csv(folder / "comparison_metrics.csv", index=False)
    numbers = thesis_dir / "numbers.json"
    if numbers.exists():
        changes = compare_numbers(numbers, folder / "report" / "numbers.json")
        changes.to_csv(folder / "comparison_numbers.csv", index=False)
        log(f"liczby z pracy, które się zmieniły: {int(changes['changed'].sum())} z {len(changes)}")
    names = [*KEYS, "r2_b_thesis", "r2_b_longer", "r2_b_recent", "n_recent"]
    return metrics[names]
