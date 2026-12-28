"""Dane API i aplikacji: zamrożone wyniki pracy i powtórzenia badania na nowszych danych."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from fxstable.config import (
    DEFAULT_EVALUATION_DIR,
    DEFAULT_FEATURES_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPLICATIONS_DIR,
    DEFAULT_THESIS_DIR,
    PROJECT_ROOT,
    load_settings,
)
from fxstable.report.inputs import Inputs

MODEL_CARD = PROJECT_ROOT / "docs" / "model_card.md"
MISSING = "Brak danych badania. Uruchom `dvc checkout` albo podłącz folder `data` do kontenera."


def load_inputs() -> Inputs:
    """Te same pliki, z których powstaje raport pracy."""
    return Inputs(
        load_settings(), DEFAULT_PROCESSED_DIR, DEFAULT_FEATURES_DIR, DEFAULT_EVALUATION_DIR
    )


def has_data(data: Inputs) -> bool:
    files = [data.evaluation_dir / name for name in ("forecasts.parquet", "metrics.csv")]
    tables = ("clock", "monthly", "overnight", "official")
    files += [data.features_dir / "hypotheses" / f"{name}.parquet" for name in tables]
    return all(path.exists() for path in files)


def thesis_table(name: str) -> pd.DataFrame:
    """Tabela pracy jako tekst, z polskim zapisem liczb."""
    path = DEFAULT_THESIS_DIR / "tables" / f"{name}.csv"
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str).fillna("")


def overview() -> pd.DataFrame:
    """Tabela wszystkich przypadków pracy z liczbami zamiast tekstu."""
    table = thesis_table("8_6_przeglad")
    for name in table.columns.difference(["Przypadek", "Rynek"]):
        plain = table[name].str.replace("−", "-").str.replace(",", ".")
        table[name] = pd.to_numeric(plain.str.replace(r"\s", "", regex=True), errors="coerce")
    return table


def replications(folder: Path = DEFAULT_REPLICATIONS_DIR) -> dict[str, pd.DataFrame]:
    """Porównania zapisane przez `fxstable replicate`: koniec próby -> miary pracy i nowe."""
    found = sorted(folder.glob("*/comparison_metrics.csv"))
    dated = [path for path in found if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.parent.name)]
    return {path.parent.name: pd.read_csv(path) for path in dated}
