"""Etapy silver (select, standardize, panel): odczyt raw, obliczenia, zapis i raporty."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fxstable.config import Settings
from fxstable.preprocessing import hypothesis_tables
from fxstable.preprocessing.candles import utc_daily
from fxstable.preprocessing.panel import age_limit, build_currency_panel
from fxstable.preprocessing.rawview import has_dataset, read_latest
from fxstable.preprocessing.schemas import conform
from fxstable.preprocessing.selection import choose_series, evaluate_candidates, picks_for
from fxstable.preprocessing.series_stats import compute_series_stats, daily_premiums, in_window
from fxstable.preprocessing.standardize import (
    standardize_crypto,
    standardize_fx,
    standardize_reference,
)
from fxstable.preprocessing.validate import (
    PreprocessingError,
    check_order,
    check_unique,
    check_utc,
    panel_violations,
    raise_on,
)

# Kolejność chwil w wierszu: wartość nie może być dostępna, zanim powstała
MOMENTS: dict[str, list[str]] = {
    "crypto_daily": ["open_time_utc", "available_at_utc"],
    "fx_daily": ["snapshot_utc", "available_at_utc"],
    "crypto_hourly": ["open_time_utc", "available_at_utc"],
    "fx_hourly": ["open_time_utc", "available_at_utc"],
    "official_fixings": ["quoted_from_utc", "quoted_to_utc", "available_at_utc"],
    "p2p_prices": ["time_utc", "available_at_utc"],
}

REFERENCE_DATASETS = (
    "yahoo_market",
    "fred",
    "defillama_stablecoins",
    "bluelytics",
    "fear_greed",
    "bis_policy_rates",
    "argentina_rates",
)


TABLE_KEYS: dict[str, list[str]] = {
    "crypto_daily": ["venue", "symbol", "open_time_utc"],
    "fx_daily": ["pair", "date"],
    "reference_daily": ["name", "date"],
    "crypto_hourly": ["venue", "symbol", "open_time_utc"],
    "fx_hourly": ["pair", "open_time_utc"],
    "official_fixings": ["source", "currency", "date"],
    "monthly_rates": ["currency", "month"],
    "p2p_prices": ["platform", "fiat", "time_utc"],
    "p2p_ads": ["fiat", "side", "time_utc", "rank"],
    "p2p_venues": ["fiat", "venue", "time_utc"],
}


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    out_dir: Path
    reports_dir: Path
    asof: datetime | None = None  # stan raw widziany w tej chwili; None = najnowszy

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
    (paths.reports_dir / f"{stage}.json").write_text(text, encoding="utf-8", newline="\n")


def _until(frame: pd.DataFrame, column: str, last_day: date) -> pd.DataFrame:
    """Zostawia wiersze, których dzień (UTC) z kolumny `column` nie jest późniejszy niż last_day.

    Silver nie ucina początku historii (okno cech to sprawa gold), tylko koniec próby.
    """
    if frame.empty:
        return frame
    day = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None).dt.normalize()
    return frame[day <= pd.Timestamp(last_day)].reset_index(drop=True)


def run_select(settings: Settings, paths: Paths) -> dict[str, Any]:
    """Statystyki serii (tylko okres treningowy), ocena i wybór giełdy głównej i dodatkowej."""
    cfg = settings.preprocess
    candles = utc_daily(read_latest(paths.raw_dir, "ccxt_ohlcv", paths.asof))
    if candles.empty:
        raise PreprocessingError("brak zbioru ccxt_ohlcv w raw: najpierw fxstable ingest")
    markets = read_latest(paths.raw_dir, "ccxt_markets", paths.asof)
    candles = in_window(candles, settings.sample.start, settings.selection_end)
    stats = compute_series_stats(candles, markets, cfg.flags.max_gap_days)
    fx = read_latest(paths.raw_dir, "yahoo_fx", paths.asof)
    premiums = daily_premiums(candles, standardize_fx(fx, cfg.flags)) if not fx.empty else {}
    candidates = evaluate_candidates(stats, cfg.selection, premiums)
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
    """Czyszczenie i flagi tabel silver (bez poprawek wartości); nic nie sięga za koniec próby."""
    cfg, last = settings.preprocess, settings.sample.end

    def raw(name: str, column: str) -> pd.DataFrame:
        return _until(read_latest(paths.raw_dir, name, paths.asof), column, last)

    all_candles = raw("ccxt_ohlcv", "open_time_utc")
    candles, fx_raw = utc_daily(all_candles), raw("yahoo_fx", "date")
    if candles.empty or fx_raw.empty:
        raise PreprocessingError("brak ccxt_ohlcv lub yahoo_fx w raw (do końca próby)")
    markets = read_latest(paths.raw_dir, "ccxt_markets", paths.asof)
    names = [n for n in REFERENCE_DATASETS if has_dataset(paths.raw_dir, n)]
    frames = {name: raw(name, "date") for name in names}

    crypto = standardize_crypto(
        candles, markets, cfg.flags, last_day=last, stale_days=cfg.max_age_days["ccxt"]
    )
    fx = standardize_fx(fx_raw, cfg.flags)
    reference = standardize_reference(frames, cfg.flags)
    openness = read_latest(paths.raw_dir, "kaopen", paths.asof)
    tables = {
        "crypto_daily": crypto,
        "fx_daily": fx,
        "reference_daily": reference,
        "crypto_hourly": hypothesis_tables.crypto_hourly(all_candles),
        "fx_hourly": hypothesis_tables.fx_hourly(raw("yahoo_fx_hourly", "open_time_utc")),
        "official_fixings": hypothesis_tables.official_fixings(raw("official_fixings", "date")),
        "monthly_rates": hypothesis_tables.monthly_rates(raw("imf_cper", "month"), openness),
        "p2p_prices": hypothesis_tables.p2p_prices(raw("p2p_prices", "time_utc")),
        "p2p_ads": hypothesis_tables.snapshot(raw("p2p_ads", "time_utc"), "p2p_ads"),
        "p2p_venues": hypothesis_tables.snapshot(raw("p2p_venues", "time_utc"), "p2p_venues"),
    }

    violations: list[str] = []
    for name, table in tables.items():
        violations += check_unique(table, TABLE_KEYS[name], name)
        if not table.empty:
            stamps = [str(column) for column in table if str(column).endswith("_utc")]
            violations += check_utc(table, stamps, name)
            violations += check_order(table, MOMENTS.get(name, []), name)
    raise_on(violations)
    for name, table in tables.items():
        _write_table(table, paths.table(name))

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
        "rows": {name: len(table) for name, table in tables.items()},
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
        picks = picks_for(selection, candidates, currency, cfg.selection.stablecoin)
        pair = f"USD{currency}"
        if picks is None:
            skipped[currency] = "brak serii krypto spełniającej reguły selekcji"
            continue
        if pair not in set(fx["pair"]):
            skipped[currency] = f"brak kursu {pair} w fx_daily"
            continue
        panels.append(
            build_currency_panel(
                currency=currency,
                pair=pair,
                primary=picks.primary,
                secondary=picks.secondary,
                consensus=picks.consensus,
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
        # wiersze próby, w których cenę podaje giełda dodatkowa (główna wycofała parę)
        "rows_by_venue": {
            c: g["cr_lc_venue"].value_counts().to_dict() for c, g in in_sample.groupby("currency")
        },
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
