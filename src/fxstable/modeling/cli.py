"""Komenda `fxstable evaluate`: prognozy i miary wszystkich eksperymentów pracy."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from fxstable.config import (
    DEFAULT_EVALUATION_DIR,
    DEFAULT_EVALUATION_REPORTS_DIR,
    DEFAULT_FEATURES_DIR,
    DEFAULT_PARAMS_PATH,
    load_settings,
)
from fxstable.features.registry import FeatureError

log = logging.getLogger(__name__)

SHOWN = ["task", "horizon", "group", "model", "n", "r2_a", "r2_b", "p_dm_b_vs_a", "p_cw_holm"]


def _echo(name: str, table: pd.DataFrame) -> None:
    typer.echo(f"\n=== {name} ===")
    typer.echo(table[SHOWN].round(3).to_string(index=False) if len(table) else "brak prognoz")


def evaluate_command(
    only: Annotated[
        list[str] | None, typer.Argument(help="Eksperymenty z params.yaml (domyślnie wszystkie)")
    ] = None,
    optuna: Annotated[
        bool | None,
        typer.Option(
            "--optuna/--no-optuna",
            help="Strojenie albo stałe evaluation.fixed_params (domyślnie: params.yaml)",
        ),
    ] = None,
    since: Annotated[
        datetime | None,
        typer.Option(formats=["%Y-%m-%d"], help="Licz miary tylko z prognoz od tego dnia"),
    ] = None,
    track: Annotated[bool, typer.Option(help="Zapisz przebieg w lokalnym MLflow")] = False,
    params: Annotated[Path, typer.Option(help="Plik konfiguracji")] = DEFAULT_PARAMS_PATH,
    features_dir: Annotated[Path, typer.Option(help="Katalog gold")] = DEFAULT_FEATURES_DIR,
    output_dir: Annotated[
        Path | None, typer.Option(help="Katalog wyników (domyślnie data/evaluation)")
    ] = None,
) -> None:
    """Ocena prognoz poza próbą: modele A i B w każdym teście pracy.

    Wywołanie bez opcji odtwarza etap DVC i zapisuje jego pliki. Wariant (wybrane eksperymenty,
    inny przełącznik Optuny, --since, inny plik params lub katalog gold) nie nadpisuje ich: wynik
    widać na ekranie i w MLflow, a pliki powstają dopiero po podaniu --output-dir.
    """
    # Importy modeli trwają kilka sekund, a potrzebuje ich tylko ta komenda.
    from fxstable.modeling.experiments import evaluate, save
    from fxstable.modeling.tracking import TrackingError, log_evaluation, require_mlflow

    settings = load_settings(params)
    switched = optuna is not None and optuna != settings.evaluation.optuna
    if switched:
        raw = settings.model_dump()
        raw["evaluation"]["optuna"] = optuna
        settings = type(settings).model_validate(raw)
    standard = params == DEFAULT_PARAMS_PATH and features_dir == DEFAULT_FEATURES_DIR
    variant = bool(only) or switched or since is not None or not standard
    try:
        if track:
            require_mlflow()
        result = evaluate(
            settings,
            features_dir,
            only=only,
            since=since.date() if since else None,
            on_result=_echo,
        )
        files: list[Path] = []
        if output_dir is not None:
            files = save(result, output_dir, output_dir)
        elif not variant:
            files = save(result, DEFAULT_EVALUATION_DIR, DEFAULT_EVALUATION_REPORTS_DIR)
        if files:
            log.info("zapisano: %s", files[0].parent)
        else:
            log.info("wariant: plików nie zapisano")
        if track:
            log.info("MLflow: %d przebiegów", log_evaluation(result, settings, [params, *files]))
    except (FeatureError, TrackingError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from exc
