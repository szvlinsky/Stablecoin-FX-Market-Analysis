"""Etapy silver (select, standardize, panel): odczyt raw, obliczenia, zapis i raporty."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fxstable.config import Settings
from fxstable.preprocessing.candles import utc_daily
from fxstable.preprocessing.panel import age_limit, build_currency_panel
from fxstable.preprocessing.rawview import has_dataset, read_latest
from fxstable.preprocessing.schemas import conform
from fxstable.preprocessing.selection import (
    choose_series,
    consensus_series,
    evaluate_candidates,
)
from fxstable.preprocessing.series_stats import compute_series_stats
from fxstable.preprocessing.standardize import (
    standardize_crypto,
    standardize_fx,
    standardize_reference,
)
from fxstable.preprocessing.validate import (
    PreprocessingError,
    check_unique,
    check_utc,
    panel_violations,
    raise_on,
)

REFERENCE_DATASETS = (
    "yahoo_market",
    "fred",
    "defillama_stablecoins",
    "bluelytics",
    "fear_greed",
    "bis_policy_rates",
    "argentina_rates",
)


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    out_dir: Path
    reports_dir: Path
    asof: datetime | None = (
        None  # stan raw widziany w tej chwili (notebooki, audyt); None = najnowszy
    )

    def table(self, name: str) -> Path:
        return self.out_dir / f"{name}.parquet"


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _json_default(value: Any) -> Any:
    """Skalary numpy jako liczby JSON, reszta (daty, Timestamp) jako tekst."""
    return value.item() if hasattr(value, "item") else str(value)


def _write_report(report: dict[str, Any], paths: Paths, stage: str, settings: Settings) -> None:
    head = {
        "config_fingerprint": settings.silver_fingerprint(),
        "sample": [settings.sample.start, settings.sample.end],
        "raw_asof": paths.asof,
    }
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**head, **report}, indent=2, ensure_ascii=False, default=_json_default)
    (paths.reports_dir / f"{stage}.json").write_text(text, encoding="utf-8")


def _until(frame: pd.DataFrame, column: str, last_day: date) -> pd.DataFrame:
    """Zostawia wiersze, których dzień (UTC) z kolumny `column` nie jest późniejszy niż last_day.

    Silver nie ucina początku historii (okno cech to sprawa gold), tylko koniec próby.
    """
    if frame.empty:
        return frame
    day = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None).dt.normalize()
    return frame[day <= pd.Timestamp(last_day)].reset_index(drop=True)


def run_select(settings: Settings, paths: Paths) -> dict[str, Any]:
    """Statystyki serii (tylko okno próby), ocena kandydatów i wybór giełdy głównej i dodatkowej."""
    cfg, sample = settings.preprocess, settings.sample
    candles = utc_daily(read_latest(paths.raw_dir, "ccxt_ohlcv", paths.asof))
    if candles.empty:
        raise PreprocessingError("brak zbioru ccxt_ohlcv w raw: najpierw fxstable ingest")
    markets = read_latest(paths.raw_dir, "ccxt_markets", paths.asof)
    stats = compute_series_stats(candles, markets, sample.start, settings.selection_end)
    candidates = evaluate_candidates(stats, cfg.selection)
    chosen = choose_series(candidates, cfg.currencies, cfg.selection)

    _write_table(conform(stats, "series_stats"), paths.table("series_stats"))
    _write_table(candidates, paths.table("series_candidates"))
    _write_table(conform(chosen, "series_selection"), paths.table("series_selection"))

    pool = candidates[candidates["stablecoin"] == cfg.selection.stablecoin]
    rejected = pool[~pool["qualifies"] & pool["currency"].isin(cfg.currencies)]
    with_primary = set(chosen["currency"])
    with_secondary = set(chosen.loc[chosen["role"] == "secondary", "currency"])
    report: dict[str, Any] = {
        "n_series": len(stats),
        "n_qualified": int(candidates["qualifies"].sum()),
        "no_primary": [c for c in cfg.currencies if c not in with_primary],
        "no_secondary": [
            c for c in cfg.currencies if c in with_primary and c not in with_secondary
        ],
        "selection": chosen[
            ["currency", "role", "venue", "symbol", "source", "first_day", "last_day", "vol_median"]
        ].to_dict("records"),
        "rejected": {f"{r.venue} {r.symbol}": r.reasons for r in rejected.itertuples()},
    }
    _write_report(report, paths, "select", settings)
    return report


def run_standardize(settings: Settings, paths: Paths) -> dict[str, Any]:
    """Czyszczenie i flagi: crypto_daily, fx_daily, reference_daily (bez poprawek wartości)."""
    cfg, last = settings.preprocess, settings.sample.end
    candles = utc_daily(read_latest(paths.raw_dir, "ccxt_ohlcv", paths.asof))
    candles = _until(candles, "open_time_utc", last)
    fx_raw = _until(read_latest(paths.raw_dir, "yahoo_fx", paths.asof), "date", last)
    if candles.empty or fx_raw.empty:
        raise PreprocessingError("brak ccxt_ohlcv lub yahoo_fx w raw (do końca próby)")
    markets = read_latest(paths.raw_dir, "ccxt_markets", paths.asof)
    names = [n for n in REFERENCE_DATASETS if has_dataset(paths.raw_dir, n)]
    frames = {n: _until(read_latest(paths.raw_dir, n, paths.asof), "date", last) for n in names}

    crypto = standardize_crypto(
        candles, markets, cfg.flags, last_day=last, stale_days=cfg.max_age_days["ccxt"]
    )
    fx = standardize_fx(fx_raw, cfg.flags)
    reference = standardize_reference(frames, cfg.flags)

    violations = (
        check_unique(crypto, ["venue", "symbol", "open_time_utc"], "crypto_daily")
        + check_unique(fx, ["pair", "date"], "fx_daily")
        + check_unique(reference, ["name", "date"], "reference_daily")
        + check_utc(crypto, ["open_time_utc", "available_at_utc"], "crypto_daily")
        + check_utc(fx, ["snapshot_utc", "available_at_utc"], "fx_daily")
    )
    raise_on(violations)

    _write_table(crypto, paths.table("crypto_daily"))
    _write_table(fx, paths.table("fx_daily"))
    _write_table(reference, paths.table("reference_daily"))

    by_series = crypto.groupby(["venue", "symbol"]).agg(
        n=("close", "size"),
        zero_volume=("zero_volume", "sum"),
        price_jumps=("price_jump", "sum"),
        segments=("segment_id", "nunique"),
        utc_aligned=("utc_aligned", "all"),
        delisted=("delisted", "all"),
        history_capped=("history_capped", "any"),
    )
    report: dict[str, Any] = {
        "crypto": {
            f"{rec['venue']} {rec['symbol']}": {
                key: value for key, value in rec.items() if key not in ("venue", "symbol")
            }
            for rec in by_series.reset_index().to_dict("records")
        },
        "fx": fx.groupby("pair")[["jump", "stale_quote", "nonpositive", "bad_tick"]]
        .sum()
        .to_dict("index"),
        "reference": (
            reference.groupby("name")[["jump", "nonpositive"]].sum().to_dict("index")
            if not reference.empty
            else {}
        ),
        "violations": violations,
    }
    _write_report(report, paths, "standardize", settings)
    return report


def run_panel(settings: Settings, paths: Paths) -> dict[str, Any]:
    """Panel *as-of* dla walut z giełdą główną; na koniec sprawdzane są niezmienniki."""
    cfg, sample = settings.preprocess, settings.sample
    crypto = pd.read_parquet(paths.table("crypto_daily"))
    fx = pd.read_parquet(paths.table("fx_daily"))
    reference = pd.read_parquet(paths.table("reference_daily"))
    selection = pd.read_parquet(paths.table("series_selection"))
    candidates = pd.read_parquet(paths.table("series_candidates"))

    panels: list[pd.DataFrame] = []
    skipped: dict[str, str] = {}
    for currency in cfg.currencies:
        chosen = selection[selection["currency"] == currency].set_index("role")
        pair = f"USD{currency}"
        if "primary" not in chosen.index:
            skipped[currency] = "brak serii krypto spełniającej reguły selekcji"
            continue
        if pair not in set(fx["pair"]):
            skipped[currency] = f"brak kursu {pair} w fx_daily"
            continue
        secondary = None
        if "secondary" in chosen.index:
            secondary = (
                str(chosen.loc["secondary", "venue"]),
                str(chosen.loc["secondary", "symbol"]),
            )
        primary = (str(chosen.loc["primary", "venue"]), str(chosen.loc["primary", "symbol"]))
        venues = consensus_series(
            candidates,
            [primary, *([secondary] if secondary else [])],
            currency,
            cfg.selection.stablecoin,
        )
        panels.append(
            build_currency_panel(
                currency=currency,
                pair=pair,
                primary=primary,
                secondary=secondary,
                consensus=venues,
                fx=fx,
                crypto=crypto,
                reference=reference,
                settings=cfg,
                last_day=sample.end,
            )
        )
    if not panels:
        raise PreprocessingError(f"żadna waluta nie ma kompletu danych: {skipped}")
    panel = pd.concat(panels, ignore_index=True)

    violations = panel_violations(panel)
    broken = {key: count for key, count in violations.items() if count}
    if broken:
        raise PreprocessingError(f"naruszone niezmienniki panelu: {broken}")
    _write_table(panel, paths.table("panel_daily"))

    in_sample = panel[panel["date"] >= pd.Timestamp(sample.start)]
    ages = in_sample.filter(like="_age_d")
    age_stats = ages.describe(percentiles=[0.5, 0.95]).loc[["50%", "95%", "max"]].round(2)
    masked: dict[str, int] = {}
    for column in ages.columns:
        limit = age_limit(column.removesuffix("_age_d"), cfg.max_age_days)
        if limit is not None:
            masked[column] = int((ages[column] > limit).sum())
    key_columns = ["fx", "cr_lc_close", "cr_usd_close"]
    report: dict[str, Any] = {
        "crypto_extra_lag_days": cfg.crypto_extra_lag_days,
        "skipped": skipped,
        "rows": {c: int(n) for c, n in panel.groupby("currency").size().items()},
        "rows_in_sample": {c: int(n) for c, n in in_sample.groupby("currency").size().items()},
        "first_date": panel.groupby("currency")["date"].min().astype(str).to_dict(),
        "first_date_with_crypto": panel[panel["has_crypto"]]
        .groupby("currency")["date"]
        .min()
        .astype(str)
        .to_dict(),
        "missing_share_in_sample": in_sample[key_columns]
        .isna()
        .groupby(in_sample["currency"])
        .mean()
        .round(4)
        .to_dict("index"),
        "consensus_venues_median": {
            c: float(g["cr_cons_n"].median()) for c, g in in_sample.groupby("currency")
        }
        if "cr_cons_n" in in_sample
        else {},
        "age_days": age_stats.to_dict(),
        "masked_by_max_age": masked,
        "invariants": violations,
    }
    _write_report(report, paths, "panel", settings)
    return report
