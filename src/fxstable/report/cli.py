"""Komendy `fxstable report` (wyniki pracy) i `fxstable replicate` (ta sama praca, nowe dane)."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from fxstable.config import (
    DEFAULT_EVALUATION_DIR,
    DEFAULT_FEATURES_DIR,
    DEFAULT_PARAMS_PATH,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_REPLICATIONS_DIR,
    DEFAULT_THESIS_DIR,
    load_settings,
)
from fxstable.features.registry import FeatureError

log = logging.getLogger(__name__)

Params = Annotated[Path, typer.Option(help="Plik konfiguracji")]


def report_command(
    only: Annotated[
        list[str] | None,
        typer.Argument(
            help="Sekcje: data timing daily barometer monthly argentina bolivia synthesis"
        ),
    ] = None,
    params: Params = DEFAULT_PARAMS_PATH,
    processed_dir: Annotated[Path, typer.Option(help="Katalog silver")] = DEFAULT_PROCESSED_DIR,
    features_dir: Annotated[Path, typer.Option(help="Katalog gold")] = DEFAULT_FEATURES_DIR,
    evaluation_dir: Annotated[
        Path, typer.Option(help="Katalog prognoz z `evaluate`")
    ] = DEFAULT_EVALUATION_DIR,
    output_dir: Annotated[Path, typer.Option(help="Katalog wyników")] = DEFAULT_THESIS_DIR,
) -> None:
    """Wszystkie tabele, rysunki i liczby cytowane w pracy (bez ponownego strojenia modeli)."""
    from fxstable.report.build import build_report
    from fxstable.report.inputs import Inputs

    data = Inputs(load_settings(params), processed_dir, features_dir, evaluation_dir)
    try:
        build_report(data, output_dir, only, lambda name: log.info("sekcja: %s", name))
    except FeatureError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from exc
    log.info("zapisano: %s", output_dir)


def replicate_command(
    end: Annotated[
        datetime, typer.Option(formats=["%Y-%m-%d"], help="Nowy koniec próby, np. 2027-03-24")
    ],
    params: Params = DEFAULT_PARAMS_PATH,
    raw_dir: Annotated[Path, typer.Option(help="Katalog raw")] = DEFAULT_RAW_DIR,
    thesis_dir: Annotated[
        Path, typer.Option(help="Raport pracy, z którym porównujemy liczby")
    ] = DEFAULT_THESIS_DIR,
    evaluation_dir: Annotated[
        Path, typer.Option(help="Prognozy i miary pracy")
    ] = DEFAULT_EVALUATION_DIR,
    output_dir: Annotated[
        Path | None, typer.Option(help="Katalog wyników (domyślnie data/replications/<koniec>)")
    ] = None,
) -> None:
    """Powtarza całe badanie na dłuższej próbie i porównuje je z wynikami pracy.

    Najpierw pobierz nowe dane (`fxstable ingest`). Wyniki pracy pozostają nietknięte.
    """
    from fxstable.report.replicate import replicate

    folder = output_dir or DEFAULT_REPLICATIONS_DIR / f"{end:%Y-%m-%d}"
    try:
        table = replicate(
            load_settings(params),
            end.date(),
            raw_dir,
            thesis_dir,
            evaluation_dir,
            folder,
            log.info,
        )
    except (FeatureError, ValueError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from exc
    typer.echo("R² modelu B: praca, cała nowa próba, tylko nowe prognozy")
    typer.echo(table.round(2).to_string(index=False))
    log.info("zapisano: %s", folder)
