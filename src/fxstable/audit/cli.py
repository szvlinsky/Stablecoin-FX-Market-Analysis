"""Komendy `fxstable audit`: pora migawki FX (`fx-timing`) i kontrole silver oraz gold (`data`)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from fxstable.audit.data_checks import run_data_checks
from fxstable.audit.fx_timing import audit_currency, describe, summarize
from fxstable.audit.plots import plot_currency
from fxstable.config import (
    DEFAULT_FEATURES_DIR,
    DEFAULT_PARAMS_PATH,
    DEFAULT_PROCESSED_DIR,
    PROJECT_ROOT,
    load_settings,
)
from fxstable.features.timing import audit_fixings

app = typer.Typer(no_args_is_help=True, help="Audyty tabel silver i gold (bez sieci).")
DEFAULT_OUT = PROJECT_ROOT / "reports" / "audit" / "fx_timing"


def _daily(fx: pd.DataFrame, pair: str) -> pd.DataFrame:
    part = fx[(fx["pair"] == pair) & ~fx["bad_tick"]].drop_duplicates("date").set_index("date")
    return part[["close", "high", "low"]].sort_index()


def _hourly(bars: pd.DataFrame, **series: str) -> pd.DataFrame:
    """Świece godzinowe jednej serii (np. pair="USDTRY"), indeks = początek świecy."""
    for column, value in series.items():
        bars = bars[bars[column] == value]
    return bars.set_index("open_time_utc")[["open", "high", "low", "close"]].sort_index()


@app.command("fx-timing")
def fx_timing(
    currency: Annotated[
        list[str] | None,
        typer.Option("--currency", "-c", help="Waluty (domyślnie wszystkie z features.scopes)"),
    ] = None,
    crypto: Annotated[
        bool,
        typer.Option(
            "--crypto/--no-crypto", help="Dołącz godzinowe krypto (giełda główna z silver)"
        ),
    ] = True,
    plots: Annotated[bool, typer.Option(help="Zapisz wykresy PNG")] = False,
    params: Annotated[Path, typer.Option(help="Plik konfiguracji")] = DEFAULT_PARAMS_PATH,
    processed_dir: Annotated[Path, typer.Option(help="Katalog silver")] = DEFAULT_PROCESSED_DIR,
    out_dir: Annotated[Path, typer.Option(help="Katalog wyników")] = DEFAULT_OUT,
) -> None:
    """Kiedy powstaje close Yahoo, jakie 24 h obejmują high/low i czy krypto wyprzedza kurs."""
    settings = load_settings(params)
    names = ("fx_daily", "series_selection", "fx_hourly", "crypto_hourly", "official_fixings")
    fx, selection, fx_bars, crypto_bars, fixings = (
        pd.read_parquet(processed_dir / f"{name}.parquet") for name in names
    )
    primary = selection[selection["role"] == "primary"].set_index("currency")
    summary: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for cur in currency or settings.features.currencies:
        try:
            hourly = _hourly(fx_bars, pair=f"USD{cur}")
            if hourly.empty:
                raise ValueError(f"brak świec 1h USD{cur} w fx_hourly (yahoo_fx.hourly)")
            crypto_hourly = None
            if crypto and cur in primary.index:
                venue, symbol = str(primary.loc[cur, "venue"]), str(primary.loc[cur, "symbol"])
                crypto_hourly = _hourly(crypto_bars, venue=venue, symbol=symbol)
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
    hours = audit_fixings(fixings, fx_bars)
    hours.to_csv(out_dir / "fixings.csv", index=False)
    typer.echo("\nKursy oficjalne: przesunięcie okna kwotowania (h) najlepiej zgodne z rynkiem")
    typer.echo(hours.round(1).to_string(index=False))
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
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
    typer.echo(f"Wyniki: {out_dir} (summary.csv, fixings.csv, report.json)")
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
