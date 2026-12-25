from __future__ import annotations

import csv
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import ccxt
import typer
from dotenv import load_dotenv

from fxstable.audit.cli import app as audit_app
from fxstable.catalog import build_catalog
from fxstable.config import (
    DEFAULT_CATALOG_DIR,
    DEFAULT_PARAMS_PATH,
    DEFAULT_RAW_DIR,
    PROJECT_ROOT,
    load_settings,
)
from fxstable.features.cli import features_command, hypotheses_command
from fxstable.ingestion.plans import SOURCE_NAMES, collect_plans
from fxstable.ingestion.runner import JobResult, new_run_id, run_jobs, write_manifest
from fxstable.ingestion.storage import RawStore
from fxstable.modeling.cli import evaluate_command
from fxstable.preprocessing.cli import app as preprocess_app
from fxstable.report.cli import replicate_command, report_command

app = typer.Typer(no_args_is_help=True)
app.add_typer(preprocess_app, name="preprocess")
app.add_typer(audit_app, name="audit")
app.command("features")(features_command)
app.command("hypotheses")(hypotheses_command)
app.command("evaluate")(evaluate_command)
app.command("report")(report_command)
app.command("replicate")(replicate_command)


@app.callback()
def main() -> None:
    """fxstable: pobieranie i przegląd danych."""
    load_dotenv(PROJECT_ROOT / ".env")  # klucze API (FRED, Luno) z pliku .env, jeśli istnieje


def _echo_result(result: JobResult) -> None:
    detail = (
        f"{result.error_kind} {result.error}"
        if result.status == "error"
        else f"pobrano={result.n_fetched} nowe={result.n_new} zmienione={result.n_changed} "
        f"bez_zmian={result.n_unchanged} {result.notes or ''}"
    )
    typer.echo(f"{result.source:<12} {result.label:<26} {result.status:<6} {detail}")


def _versions() -> dict[str, str]:
    found = {"ccxt": ccxt.__version__}
    for package in ("yfinance", "pyarrow", "duckdb", "httpx"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            continue
    return found


def resolve_sources(targets: list[str] | None, options: list[str] | None) -> list[str]:
    """Źródła do pobrania: wskazane argumentem i/lub --source; brak albo `all` = wszystkie."""
    names = [*(targets or []), *(options or [])]
    return list(SOURCE_NAMES) if not names or "all" in names else names


@app.command()
def ingest(
    targets: Annotated[
        list[str] | None,
        typer.Argument(help=f"Źródła: all, {', '.join(SOURCE_NAMES)} (domyślnie all)"),
    ] = None,
    source: Annotated[
        list[str] | None,
        typer.Option("--source", "-s", help="To samo co argument (zostawione dla zgodności)"),
    ] = None,
    venue: Annotated[
        list[str] | None, typer.Option("--venue", "-v", help="Tylko wskazane giełdy (ccxt)")
    ] = None,
    only: Annotated[
        str | None, typer.Option(help="Tylko zadania, których etykieta zawiera ten tekst")
    ] = None,
    full: Annotated[
        bool, typer.Option(help="Pobierz całą historię od nowa (po zmianie reguł dostępności)")
    ] = False,
    dry_run: Annotated[bool, typer.Option(help="Pokaż plan bez pobierania danych")] = False,
    raw_dir: Annotated[Path, typer.Option(help="Katalog raw")] = DEFAULT_RAW_DIR,
    params: Annotated[Path, typer.Option(help="Plik konfiguracji")] = DEFAULT_PARAMS_PATH,
) -> None:
    """Pobiera dane przyrostowo do raw (Parquet, append-only) i zapisuje manifest.

    Kod wyjścia 1 oznacza niekompletny zrzut: błąd planu albo zadania (reszta danych jest
    zapisana, a szczegóły są w manifeście).
    """
    settings = load_settings(params)
    now = datetime.now(UTC)
    run_id = new_run_id(now)
    sources = resolve_sources(targets, source)

    plan = collect_plans(settings, sources, now=now, venues=venue, log=typer.echo)
    jobs = [j for j in plan.jobs if only is None or only.lower() in j.label.lower()]
    typer.echo(f"\nPlan: {len(jobs)} zadań, {len(plan.errors)} błędów planowania (run {run_id})")
    for name, message in plan.errors.items():
        typer.echo(f"  BŁĄD PLANU {name}: {message}", err=True)
    if dry_run:
        for job in jobs:
            typer.echo(f"  {job.source:<10} {job.label}")
        return

    results = run_jobs(
        jobs,
        RawStore(raw_dir),
        run_id=run_id,
        fetched_at=now,
        overlap_days=None if full else settings.ingest.overlap_days,
        workers=settings.ingest.workers,
        on_result=_echo_result,
    )
    write_manifest(
        raw_dir / "_runs" / f"{run_id}.json",
        run_id=run_id,
        fetched_at=now,
        config_fingerprint=settings.fingerprint(),
        versions=_versions(),
        sources=sources,
        plan_errors=plan.errors,
        results=results,
    )
    failed = [r for r in results if r.status == "error"]
    silent = [r.label for r in results if r.status == "stale"]
    typer.echo(
        f"\nGotowe: {len(results)} zadań, błędy: {len(failed)}, "
        f"nowe rekordy: {sum(r.n_new for r in results)}, "
        f"zmienione: {sum(r.n_changed for r in results)}"
    )
    typer.echo(f"Manifest: {raw_dir / '_runs' / f'{run_id}.json'}")
    if silent:
        typer.echo(f"UWAGA: źródło nie oddało żadnych danych mimo historii: {silent}", err=True)
    if failed or plan.errors:
        raise typer.Exit(code=1)


def _print_table(title: str, columns: list[str], rows: list[tuple[object, ...]]) -> None:
    typer.echo(f"\n=== {title} ({len(rows)} wierszy) ===")
    widths = [
        max(len(c), *(len(str(r[i])) for r in rows)) if rows else len(c)
        for i, c in enumerate(columns)
    ]
    typer.echo("  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)))
    for row in rows:
        typer.echo("  ".join(str(v).ljust(w) for v, w in zip(row, widths, strict=True)))


@app.command()
def catalog(
    dataset: Annotated[
        list[str] | None, typer.Option("--dataset", "-d", help="Tylko wskazane zbiory")
    ] = None,
    raw_dir: Annotated[Path, typer.Option(help="Katalog raw")] = DEFAULT_RAW_DIR,
    output_dir: Annotated[Path, typer.Option(help="Katalog na pliki CSV")] = DEFAULT_CATALOG_DIR,
) -> None:
    """Spis zawartości raw (zakresy, luki, płynność) liczony SQL-em z plików Parquet."""
    tables = build_catalog(raw_dir, dataset)
    if not tables:
        typer.echo("Brak danych w raw. Najpierw uruchom: fxstable ingest")
        raise typer.Exit(code=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, (columns, rows) in tables.items():
        _print_table(name, columns, rows)
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)
    typer.echo(f"\nZapisano CSV: {output_dir}")
