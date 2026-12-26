"""Etap `hypotheses`: składa tabele wszystkich hipotez, zapisuje je i liczy liczności."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pandas as pd

from fxstable.config import Settings
from fxstable.features.dataset import FeaturePaths
from fxstable.features.hypotheses.clock import clock_table
from fxstable.features.hypotheses.inputs import Tables, read_silver
from fxstable.features.hypotheses.monthly import monthly_panel
from fxstable.features.hypotheses.official import official_table
from fxstable.features.hypotheses.overnight import overnight_table
from fxstable.features.hypotheses.specs import TABLES
from fxstable.features.settings import HypothesesConfig


def build_tables(silver: Tables, cfg: HypothesesConfig) -> dict[str, pd.DataFrame]:
    """Wszystkie tabele hipotez z tabel silver."""
    monthly = [monthly_panel(silver["monthly_rates"], h, cfg.monthly) for h in cfg.monthly.horizons]
    return {
        "clock": clock_table(silver, cfg.clock),
        "monthly": pd.concat(monthly, ignore_index=True),
        "overnight": overnight_table(silver, cfg.overnight),
        "official": official_table(silver, cfg),
    }


def _summary(table: pd.DataFrame, column: str, groups: Sequence[str]) -> dict[str, Any]:
    """Zakres dat i liczba wierszy ze znanym wynikiem, łącznie i w grupach."""
    complete = table.dropna(subset=["target"])
    counts: dict[str, int] = {}
    if groups:
        labels = complete[list(groups)].astype(object).fillna("brak").astype(str)
        sizes = labels.agg("/".join, axis=1).value_counts().sort_index()
        counts = {str(label): int(n) for label, n in sizes.items()}
    return {
        "rows": len(table),
        "rows_with_target": len(complete),
        "first": str(table[column].min().date()),
        "last": str(table[column].max().date()),
        "groups": counts,
    }


def run_hypotheses(settings: Settings, paths: FeaturePaths) -> dict[str, Any]:
    """Zapisuje tabele do data/features/hypotheses i raport z licznościami."""
    tables = build_tables(read_silver(paths.processed_dir), settings.hypotheses)
    for name, table in tables.items():
        TABLES[name].contract(name).write(table, paths.hypothesis(name))
    report = {
        "clock": _summary(tables["clock"], "date", ["currency", "source"]),
        "monthly": _summary(tables["monthly"], "month", ["horizon", "account"]),
        "overnight": _summary(tables["overnight"], "date", ["rate"]),
        "official": _summary(tables["official"], "date", []),
    }
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (paths.reports_dir / "hypotheses.json").write_text(text, encoding="utf-8", newline="\n")
    return report
