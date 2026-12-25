"""Komendy `fxstable preprocess ...`: raw -> data/processed (silver)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from fxstable.config import (
    DEFAULT_PARAMS_PATH,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_REPORTS_DIR,
    Settings,
    load_settings,
)
from fxstable.preprocessing.pipeline import Paths, run_panel, run_select, run_standardize

app = typer.Typer(no_args_is_help=True, help="Warstwa silver: raw -> data/processed.")

Params = Annotated[Path, typer.Option(help="Plik konfiguracji")]
RawDir = Annotated[Path, typer.Option(help="Katalog raw")]
OutDir = Annotated[Path, typer.Option(help="Katalog wyników (silver)")]
ReportsDir = Annotated[Path, typer.Option(help="Katalog raportów")]
AsOf = Annotated[
    datetime | None,
    typer.Option(
        help="Stan raw z tej chwili (UTC, np. 2026-12-05T00:00:00); domyślnie sample.raw_asof"
    ),
]


def _load(
    params: Path, raw_dir: Path, out_dir: Path, reports_dir: Path, asof: datetime | None
) -> tuple[Settings, Paths]:
    settings = load_settings(params)
    return settings, Paths(raw_dir, out_dir, reports_dir, asof or settings.sample.raw_asof)


@app.command()
def select(
    params: Params = DEFAULT_PARAMS_PATH,
    raw_dir: RawDir = DEFAULT_RAW_DIR,
    out_dir: OutDir = DEFAULT_PROCESSED_DIR,
    reports_dir: ReportsDir = DEFAULT_REPORTS_DIR,
    asof: AsOf = None,
) -> None:
    """Wybór giełdy głównej i dodatkowej dla każdej waluty (reguły i nadpisania ręczne)."""
    settings, paths = _load(params, raw_dir, out_dir, reports_dir, asof)
    report = run_select(settings, paths)
    typer.echo(f"wybrano serii: {len(report['selection'])}; bez głównej: {report['no_primary']}")


@app.command()
def standardize(
    params: Params = DEFAULT_PARAMS_PATH,
    raw_dir: RawDir = DEFAULT_RAW_DIR,
    out_dir: OutDir = DEFAULT_PROCESSED_DIR,
    reports_dir: ReportsDir = DEFAULT_REPORTS_DIR,
    asof: AsOf = None,
) -> None:
    """Czyszczenie i flagi jakości (crypto_daily, fx_daily, reference_daily)."""
    settings, paths = _load(params, raw_dir, out_dir, reports_dir, asof)
    report = run_standardize(settings, paths)
    typer.echo(f"serie krypto: {len(report['crypto'])}, pary FX: {len(report['fx'])}")


@app.command()
def panel(
    params: Params = DEFAULT_PARAMS_PATH,
    raw_dir: RawDir = DEFAULT_RAW_DIR,
    out_dir: OutDir = DEFAULT_PROCESSED_DIR,
    reports_dir: ReportsDir = DEFAULT_REPORTS_DIR,
) -> None:
    """Panel dzienny as-of (wejście do warstwy gold)."""
    settings, paths = _load(params, raw_dir, out_dir, reports_dir, None)
    report = run_panel(settings, paths)
    typer.echo(f"wiersze: {report['rows']}; pominięte: {report['skipped']}")


@app.command("all")
def run_all(
    params: Params = DEFAULT_PARAMS_PATH,
    raw_dir: RawDir = DEFAULT_RAW_DIR,
    out_dir: OutDir = DEFAULT_PROCESSED_DIR,
    reports_dir: ReportsDir = DEFAULT_REPORTS_DIR,
    asof: AsOf = None,
) -> None:
    """Wszystkie etapy po kolei (do pracy interaktywnej; w DVC uruchamiane osobno)."""
    select(params, raw_dir, out_dir, reports_dir, asof)
    standardize(params, raw_dir, out_dir, reports_dir, asof)
    panel(params, raw_dir, out_dir, reports_dir)
