"""Komenda `fxstable features`: panel silver -> zbiór gold (data/features)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from fxstable.config import (
    DEFAULT_FEATURES_DIR,
    DEFAULT_FEATURES_REPORTS_DIR,
    DEFAULT_PARAMS_PATH,
    DEFAULT_PROCESSED_DIR,
    load_settings,
)
from fxstable.features.dataset import FeaturePaths, run_features


def features_command(
    params: Annotated[Path, typer.Option(help="Plik konfiguracji")] = DEFAULT_PARAMS_PATH,
    processed_dir: Annotated[Path, typer.Option(help="Katalog silver")] = DEFAULT_PROCESSED_DIR,
    features_dir: Annotated[
        Path, typer.Option(help="Katalog wyników (gold)")
    ] = DEFAULT_FEATURES_DIR,
    reports_dir: Annotated[
        Path, typer.Option(help="Katalog raportów")
    ] = DEFAULT_FEATURES_REPORTS_DIR,
) -> None:
    """Cechy i cele (gold) z panelu *as-of*: dataset.parquet, dictionary.csv, features.json."""
    report = run_features(
        load_settings(params), FeaturePaths(processed_dir, features_dir, reports_dir)
    )
    rows, unavailable = sum(report["rows"].values()), report["groups_without_data"]
    typer.echo(
        f"gold: {rows} wierszy, {len(report['rows'])} walut; grupy bez danych: {unavailable}"
    )
