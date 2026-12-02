from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import ccxt
import typer

from fxstable.config import DEFAULT_CATALOG_PATH, DEFAULT_PARAMS_PATH, load_settings
from fxstable.ingestion.ccxt_source import make_exchange
from fxstable.ingestion.discovery import (
    CatalogEntry,
    discover_all,
    entry_to_row,
    summarize_by_currency,
    write_catalog,
)

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """fxstable: pipeline danych i modeli."""


def _echo_entry(entry: CatalogEntry) -> None:
    row = entry_to_row(entry)
    typer.echo(
        f"{row['venue']!s:<10} {row['symbol']!s:<12} aktywna={row['active']!s:<5} "
        f"od={row['first']!s:<10} dni={row['n_obs']!s:>5} "
        f"wolumen={row['median_volume_90d']!s:>10} {row['error']!s}"
    )


@app.command()
def discover(
    venue: Annotated[
        list[str] | None,
        typer.Option("--venue", "-v", help="Tylko wskazane giełdy (można powtarzać)"),
    ] = None,
    output: Annotated[Path, typer.Option(help="Plik wynikowy CSV")] = DEFAULT_CATALOG_PATH,
    params: Annotated[Path, typer.Option(help="Plik konfiguracji")] = DEFAULT_PARAMS_PATH,
) -> None:
    """Przegląda rynki stablecoin/fiat na giełdach z params.yaml i zapisuje katalog."""
    settings = load_settings(params)
    now = datetime.now(UTC)
    end_date = settings.period.effective_end_date(now.date())
    n_venues = len(venue) if venue else len(settings.enabled_venues())
    typer.echo(
        f"Przegląd {n_venues} giełd; próba: {settings.period.warmup_start_date} -> {end_date}"
    )

    result = discover_all(
        settings,
        end_date=end_date,
        exchange_factory=make_exchange,
        venues=venue,
        retry_on=(ccxt.NetworkError,),
        on_entry=_echo_entry,
    )
    write_catalog(
        result,
        settings,
        output,
        generated_at=now,
        end_date=end_date,
        ccxt_version=ccxt.__version__,
    )

    typer.echo("\n=== Waluty (sortowane wg płynności najlepszej pary) ===")
    typer.echo(f"{'waluta':<7} {'giełdy':>6} {'od':<11} {'max dni':>8} {'wolumen':>12}  lista")
    for row in summarize_by_currency(result.entries):
        typer.echo(
            f"{row['currency']!s:<7} {row['n_venues']!s:>6} {row['earliest_first']!s:<11} "
            f"{row['max_n_obs']!s:>8} {row['max_median_volume_90d']!s:>12}  {row['venues']}"
        )

    unknown = sorted({q for d in result.venues.values() for q in d.unrecognized_quotes})
    if unknown:
        typer.echo(f"\nNotowania spoza fiat_quotes (sprawdź, czy brakuje waluty): {unknown}")
    for name, message in result.errors.items():
        typer.echo(f"Giełda {name} pominięta: {message}", err=True)
    typer.echo(f"\nZapisano katalog: {output}")
