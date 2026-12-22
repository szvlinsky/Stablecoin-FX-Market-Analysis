"""Komenda `fxstable audit fx-timing`: czy dzienna migawka FX jest zsynchronizowana z krypto."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from fxstable.audit.data_checks import run_data_checks
from fxstable.audit.fetch import cached, ccxt_hourly, yahoo_hourly
from fxstable.audit.fx_timing import audit_currency, describe, summarize
from fxstable.audit.plots import plot_currency
from fxstable.config import (
    DEFAULT_FEATURES_DIR,
    DEFAULT_PARAMS_PATH,
    DEFAULT_PROCESSED_DIR,
    PROJECT_ROOT,
    load_settings,
)

app = typer.Typer(no_args_is_help=True, help="Audyty danych (wymagają sieci: Yahoo i giełdy).")
DEFAULT_OUT = PROJECT_ROOT / "reports" / "audit" / "fx_timing"
DEFAULT_CACHE = PROJECT_ROOT / "data" / "audit"


def _daily(fx: pd.DataFrame, pair: str) -> pd.DataFrame:
    part = fx[(fx["pair"] == pair) & ~fx["bad_tick"]].drop_duplicates("date").set_index("date")
    return part[["close", "high", "low"]].sort_index()


@app.command("fx-timing")
def fx_timing(
    currency: Annotated[
        list[str] | None,
        typer.Option("--currency", "-c", help="Waluty (domyślnie wszystkie z features.scopes)"),
    ] = None,
    days: Annotated[int, typer.Option(help="Ile dni wstecz (Yahoo: maks. 729)")] = 729,
    crypto: Annotated[
        bool,
        typer.Option(
            "--crypto/--no-crypto", help="Dołącz godzinowe krypto (giełda główna z silver)"
        ),
    ] = True,
    plots: Annotated[bool, typer.Option(help="Zapisz wykresy PNG")] = False,
    refresh: Annotated[
        bool, typer.Option(help="Pobierz ponownie (ignoruj pamięć podręczną)")
    ] = False,
    params: Annotated[Path, typer.Option(help="Plik konfiguracji")] = DEFAULT_PARAMS_PATH,
    processed_dir: Annotated[Path, typer.Option(help="Katalog silver")] = DEFAULT_PROCESSED_DIR,
    out_dir: Annotated[Path, typer.Option(help="Katalog wyników")] = DEFAULT_OUT,
    cache_dir: Annotated[
        Path, typer.Option(help="Pamięć podręczna świec godzinowych")
    ] = DEFAULT_CACHE,
) -> None:
    """Kiedy powstaje close Yahoo, jakie 24 h obejmują high/low i czy krypto wyprzedza kurs."""
    settings = load_settings(params)
    fx = pd.read_parquet(processed_dir / "fx_daily.parquet")
    selection = pd.read_parquet(processed_dir / "series_selection.parquet")
    primary = selection[selection["role"] == "primary"].set_index("currency")
    summary: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for cur in currency or settings.features.currencies:
        try:
            ticker = settings.yahoo_fx.tickers[cur]
            hourly = cached(
                cache_dir / f"yahoo_{ticker}.parquet",
                partial(yahoo_hourly, ticker, days),
                refresh=refresh,
            )
            crypto_hourly = None
            if crypto and cur in primary.index:
                venue, symbol = str(primary.loc[cur, "venue"]), str(primary.loc[cur, "symbol"])
                crypto_hourly = cached(
                    cache_dir / f"{venue}_{symbol.replace('/', '-')}.parquet",
                    partial(ccxt_hourly, venue, symbol, days),
                    refresh=refresh,
                )
            daily = _daily(fx, f"USD{cur}")
            daily = daily[daily.index >= hourly.index.min().tz_localize(None).normalize()]
            result = audit_currency(daily, hourly, crypto_hourly)
        except Exception as exc:  # jedna waluta nie przerywa reszty
            errors[cur] = f"{type(exc).__name__}: {exc}"
            typer.echo(f"{cur}: BŁĄD {errors[cur]}", err=True)
            continue
        summary[cur] = summarize(result)
        result["snapshot"].to_csv(out_dir / f"{cur}_snapshot.csv")
        result["range"].to_csv(out_dir / f"{cur}_range.csv")
        if "catch_up" in result:
            result["catch_up"].to_csv(out_dir / f"{cur}_catchup.csv", index=False)
        if plots:
            plot_currency(cur, result, out_dir / f"{cur}.png")
        typer.echo(f"\n{cur}")
        for line in describe(summary[cur]):
            typer.echo(f"  - {line}")
    table = pd.DataFrame(summary).T.rename_axis("currency")
    table.to_csv(out_dir / "summary.csv")
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "days": days,
        "crypto": crypto,
        "errors": errors,
    }
    (out_dir / "report.json").write_text(
        json.dumps(
            {**meta, "summary": json.loads(table.to_json(orient="index"))},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    audited = [str(c) for c in table.index[table["verified"].astype(bool)]]
    typer.echo(f"\nZweryfikowane (wpisz do preprocess.audited_currencies): {audited}")
    typer.echo(f"Wyniki: {out_dir} (summary.csv, report.json)")
    if errors:
        raise typer.Exit(code=1)


@app.command("data")
def data_checks(
    params: Annotated[Path, typer.Option(help="Plik konfiguracji")] = DEFAULT_PARAMS_PATH,
    processed_dir: Annotated[Path, typer.Option(help="Katalog silver")] = DEFAULT_PROCESSED_DIR,
    features_dir: Annotated[Path, typer.Option(help="Katalog gold")] = DEFAULT_FEATURES_DIR,
    out_dir: Annotated[Path, typer.Option(help="Katalog wyników")] = PROJECT_ROOT
    / "reports"
    / "audit",
) -> None:
    """Kontrole silver i gold: klucze, cele, odporność na obcięcie danych, zakresy walut."""
    checks, diagnostics, quality = run_data_checks(
        load_settings(params), processed_dir, features_dir
    )
    for c in checks:
        typer.echo(f"[{'OK ' if c.ok else 'BŁĄD'}] {c.name}: {c.detail}")
    typer.echo("\nKryteria walut (okres treningowy):")
    typer.echo(diagnostics.round(3).to_string())
    out_dir.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(out_dir / "currency_criteria.csv")
    quality.to_csv(out_dir / "quality_by_period.csv")
    payload = {"checks": [c.__dict__ for c in checks]}
    (out_dir / "data_checks.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not all(c.ok for c in checks):
        raise typer.Exit(code=1)
