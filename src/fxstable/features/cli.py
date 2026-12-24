"""Komendy gold: `fxstable features` (panel dzienny) i `fxstable hypotheses` (tabele testów)."""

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
from fxstable.features.hypotheses import run_hypotheses

Params = Annotated[Path, typer.Option(help="Plik konfiguracji")]
SilverDir = Annotated[Path, typer.Option("--processed-dir", help="Katalog silver")]
GoldDir = Annotated[Path, typer.Option("--features-dir", help="Katalog wyników (gold)")]
ReportsDir = Annotated[Path, typer.Option(help="Katalog raportów")]


def features_command(
    params: Params = DEFAULT_PARAMS_PATH,
    processed_dir: SilverDir = DEFAULT_PROCESSED_DIR,
    features_dir: GoldDir = DEFAULT_FEATURES_DIR,
    reports_dir: ReportsDir = DEFAULT_FEATURES_REPORTS_DIR,
) -> None:
    """Cechy i cele (gold) z panelu *as-of*: dataset.parquet, dictionary.csv, features.json."""
    report = run_features(
        load_settings(params), FeaturePaths(processed_dir, features_dir, reports_dir)
    )
    rows, unavailable = sum(report["rows"].values()), report["groups_without_data"]
    typer.echo(
        f"gold: {rows} wierszy, {len(report['rows'])} walut; grupy bez danych: {unavailable}"
    )


def hypotheses_command(
    params: Params = DEFAULT_PARAMS_PATH,
    processed_dir: SilverDir = DEFAULT_PROCESSED_DIR,
    features_dir: GoldDir = DEFAULT_FEATURES_DIR,
    reports_dir: ReportsDir = DEFAULT_FEATURES_REPORTS_DIR,
) -> None:
    """Tabele testów H1-H4 z silver: h1_monthly, h2_overnight, h3_official, h4_clock."""
    report = run_hypotheses(
        load_settings(params), FeaturePaths(processed_dir, features_dir, reports_dir)
    )
    for name, info in report.items():
        typer.echo(f"{name}: {info['rows_with_target']} wierszy, {info['first']} do {info['last']}")
