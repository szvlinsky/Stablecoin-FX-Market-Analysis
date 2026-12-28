from __future__ import annotations

import csv
import logging
import time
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
from fxstable.log import setup as setup_log
from fxstable.modeling.cli import evaluate_command
from fxstable.preprocessing.cli import app as preprocess_app
from fxstable.report.cli import replicate_command, report_command

log = logging.getLogger(__name__)

app = typer.Typer(no_args_is_help=True)
app.add_typer(preprocess_app, name="preprocess")
app.add_typer(audit_app, name="audit")
app.command("features")(features_command)
app.command("hypotheses")(hypotheses_command)
app.command("evaluate")(evaluate_command)
app.command("report")(report_command)
app.command("replicate")(replicate_command)


@app.callback()
def main(ctx: typer.Context) -> None:
    """fxstable: dane, prognozy i raport pracy o stablecoinach i kursach walut."""
    setup_log()
    begin = time.monotonic()
    ctx.call_on_close(
        lambda: log.info("%s: %.1f s", ctx.invoked_subcommand, time.monotonic() - begin)
    )
    load_dotenv(PROJECT_ROOT / ".env")  # klucze API (FRED, Luno) z pliku .env, jeśli istnieje


def _log_result(result: JobResult) -> None:
    detail = (
        f"{result.error_kind} {result.error}"
        if result.status == "error"
        else f"pobrano={result.n_fetched} nowe={result.n_new} zmienione={result.n_changed} "
        f"bez_zmian={result.n_unchanged} {result.notes or ''}"
    )
    level = logging.ERROR if result.status == "error" else logging.INFO
    log.log(level, "%-12s %-26s %-6s %s", result.source, result.label, result.status, detail)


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

    plan = collect_plans(settings, sources, now=now, venues=venue, log=log.info)
    jobs = [j for j in plan.jobs if only is None or only.lower() in j.label.lower()]
    log.info("plan: %d zadań, %d błędów planowania (run %s)", len(jobs), len(plan.errors), run_id)
    for name, message in plan.errors.items():
        log.error("plan %s: %s", name, message)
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
        on_result=_log_result,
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
    log.info(
        "gotowe: %d zadań, błędy: %d, nowe rekordy: %d, zmienione: %d",
        len(results),
        len(failed),
        sum(r.n_new for r in results),
        sum(r.n_changed for r in results),
    )
    log.info("manifest: %s", raw_dir / "_runs" / f"{run_id}.json")
    if silent:
        log.warning("źródło nie oddało żadnych danych mimo historii: %s", silent)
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
        log.error("brak danych w raw; najpierw uruchom: fxstable ingest")
        raise typer.Exit(code=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, (columns, rows) in tables.items():
        _print_table(name, columns, rows)
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)
    log.info("zapisano CSV: %s", output_dir)
