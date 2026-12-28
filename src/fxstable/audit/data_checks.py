"""Kontrole zbiorów silver i gold na prawdziwych danych (poza testami jednostkowymi).

Najważniejsze są testy odporności na przyszłość: obcięcie danych w dniu T nie może zmienić żadnej
wartości z dni <= T ani w silver (as-of), ani w cechach gold, ani w tabelach hipotez.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fxstable.audit.scope import scope_diagnostics, scope_violations
from fxstable.config import Settings
from fxstable.features.dataset import build_dataset
from fxstable.features.hypotheses.build import build_tables
from fxstable.features.hypotheses.inputs import read_silver
from fxstable.features.hypotheses.specs import TABLES
from fxstable.features.targets import max_calendar_span
from fxstable.modeling.data import load_featureset
from fxstable.preprocessing.panel import build_currency_panel
from fxstable.preprocessing.selection import picks_for

FAR_FROM_FIXINGS = 0.01  # odległość kursu od przedziału sąsiednich fixingów (log)
MAX_FAR_SHARE = 0.02  # dopuszczalny udział takich dni


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _is_target(column: str) -> bool:
    prefix = column.rstrip("0123456789")
    return prefix in {"y", "v", "end"} and prefix != column


def check_gold_rows(data: pd.DataFrame) -> Check:
    """Unikalność kluczy sprawdza już zapis tabeli (`fxstable.contracts`)."""
    numeric = data.select_dtypes("number").to_numpy(dtype=float)
    problems = {
        "nie dzień roboczy": int((data["date"].dt.day_of_week > 4).sum()),
        "nieposortowane": int(
            not data.equals(data.sort_values(["currency", "date"], ignore_index=True))
        ),
        "lvl <= 0": int((data["lvl"] <= 0).sum()),
        "wartości inf": int(np.isinf(numeric).sum()),
    }
    bad = {k: v for k, v in problems.items() if v}
    return Check("gold: kolejność, dni robocze, brak inf", not bad, str(bad or "ok"))


def check_targets(data: pd.DataFrame, horizons: list[int], vol_horizons: list[int]) -> Check:
    """Cele przeliczone od zera z `lvl` i `date`: y{h}, end{h}, v{h} i puste przy dziurach."""
    worst = 0.0
    wrong_gaps = 0
    for _, part in data.groupby("currency"):
        part = part.sort_values("date")
        lvl, date = part["lvl"].to_numpy(float), part["date"].reset_index(drop=True)
        r = np.abs(np.diff(np.log(lvl), prepend=np.nan))
        for h in horizons:
            fut = np.concatenate([lvl[h:], np.full(h, np.nan)])
            end = date.shift(-h)
            valid = (~np.isnan(fut)) & ((end - date).dt.days <= max_calendar_span(h)).to_numpy()
            y = part[f"y{h}"].to_numpy(float)
            expected = np.where(valid, np.log(fut / lvl), np.nan)
            worst = max(worst, float(np.nanmax(np.abs(y - expected), initial=0.0)))
            wrong_gaps += int((np.isnan(y) != ~valid).sum())
            wrong_gaps += int((part[f"end{h}"].isna().to_numpy() != ~valid).sum())
            if h in vol_horizons:
                mean_abs = np.array(
                    [np.nan if not valid[i] else r[i + 1 : i + h + 1].mean() for i in range(len(r))]
                )
                v = part[f"v{h}"].to_numpy(float)
                worst = max(worst, float(np.nanmax(np.abs(v - mean_abs), initial=0.0)))
    return Check(
        "gold: cele y/end/v zgodne z przeliczeniem od zera",
        worst < 1e-9 and wrong_gaps == 0,
        f"maks. różnica {worst:.1e}; błędne dziury {wrong_gaps}",
    )


def check_gold_matches_panel(data: pd.DataFrame, panel: pd.DataFrame, settings: Settings) -> Check:
    rebuilt, _, _ = build_dataset(panel, settings.features, pd.Timestamp(settings.sample.start))
    try:
        pd.testing.assert_frame_equal(data.reset_index(drop=True), rebuilt, check_exact=False)
    except AssertionError as exc:
        return Check("gold = przeliczony z panelu", False, str(exc).splitlines()[0])
    return Check("gold = przeliczony z panelu", True, f"{len(data)} wierszy identycznych")


def _cut_dates(dates: pd.Series, start: str, n: int = 4) -> list[pd.Timestamp]:
    days = np.sort(dates[dates >= pd.Timestamp(start)].unique())[:-30]
    return [pd.Timestamp(days[int(q * (len(days) - 1))]) for q in np.linspace(0.15, 0.95, n)]


def check_feature_truncation(
    panel: pd.DataFrame, settings: Settings, cuts: list[pd.Timestamp]
) -> Check:
    """Cechy gold z panelu uciętego w T muszą być identyczne z pełnymi dla dni <= T."""
    start = pd.Timestamp(settings.sample.start)
    full, _, _ = build_dataset(panel, settings.features, start)
    features = [c for c in full.columns if not _is_target(c)]
    index = ["currency", "date"]
    for cut in cuts:
        part, _, _ = build_dataset(panel[panel["date"] <= cut], settings.features, start)
        ref = full[full["date"] <= cut][features].set_index(index)
        got = part[features].set_index(index)
        try:
            pd.testing.assert_frame_equal(got.sort_index(), ref.sort_index(), check_exact=False)
        except AssertionError as exc:
            return Check(
                "gold: cechy odporne na obcięcie panelu",
                False,
                f"{cut.date()}: {str(exc).splitlines()[0]}",
            )
    dates = ", ".join(str(c.date()) for c in cuts)
    return Check("gold: cechy odporne na obcięcie panelu", True, f"{len(cuts)} dat: {dates}")


def check_panel_asof(settings: Settings, processed: Path, cuts: list[pd.Timestamp]) -> Check:
    """Panel zbudowany tylko z danych dostępnych do T musi mieć te same wiersze <= T co pełny."""
    names = ("crypto_daily", "fx_daily", "reference_daily", "series_selection", "series_candidates")
    tables = {n: pd.read_parquet(processed / f"{n}.parquet") for n in names}
    selection, candidates = tables["series_selection"], tables["series_candidates"]

    def build(cutoff: pd.Timestamp | None) -> pd.DataFrame:
        parts = []
        for cur in settings.features.currencies:
            picks = picks_for(selection, candidates, cur, settings.preprocess.selection.stablecoin)
            if picks is None:
                raise ValueError(f"{cur}: brak giełdy głównej w series_selection")
            panel = build_currency_panel(
                currency=cur,
                pair=f"USD{cur}",
                primary=picks.primary,
                secondary=picks.secondary,
                consensus=picks.consensus,
                fx=tables["fx_daily"],
                crypto=tables["crypto_daily"],
                reference=tables["reference_daily"],
                settings=settings.preprocess,
                last_day=settings.sample.end,
                cutoff=cutoff,
            )
            parts.append(panel)
        return pd.concat(parts, ignore_index=True)

    full = build(None)
    for cut in cuts:
        origin = pd.Timestamp(cut, tz="UTC")
        part = build(origin)
        ref = full[full["date"] <= cut].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(part.reset_index(drop=True), ref, check_exact=False)
        except AssertionError as exc:
            detail = f"{cut.date()}: {str(exc).splitlines()[0]}"
            return Check("silver: panel as-of odporny na obcięcie danych", False, detail)
    return Check(
        "silver: panel as-of odporny na obcięcie danych", True, f"{len(cuts)} dat obcięcia"
    )


def check_prospective_untouched(tables: Mapping[str, pd.DataFrame], settings: Settings) -> Check:
    """Dane od split.prospective_start nie mogą być w żadnej tabeli (test prospektywny)."""
    start = settings.split.prospective_start
    if start is None:
        return Check("dane prospektywne nietknięte", True, "prospective_start nie ustawiony")
    leaked = {
        name: int((table["month" if "month" in table else "date"] >= pd.Timestamp(start)).sum())
        for name, table in tables.items()
    }
    bad = {name: rows for name, rows in leaked.items() if rows}
    return Check("dane prospektywne nietknięte", not bad, f"wiersze od {start}: {bad or 0}")


def check_hypotheses(
    settings: Settings,
    silver: Mapping[str, pd.DataFrame],
    saved: Mapping[str, pd.DataFrame],
    cuts: list[pd.Timestamp],
) -> list[Check]:
    """Tabele hipotez: zgodne z silver, a cechy liczone tylko z danych dostępnych do chwili T."""
    rebuilt_name = "hipotezy: tabele = przeliczone z silver"
    cut_name = "hipotezy: cechy odporne na obcięcie danych"
    full = build_tables(silver, settings.hypotheses)
    for name, table in full.items():
        try:
            pd.testing.assert_frame_equal(saved[name], table, check_exact=False, check_dtype=False)
        except AssertionError as exc:
            return [Check(rebuilt_name, False, f"{name}: {str(exc).splitlines()[0]}")]
    rows = ", ".join(f"{name} {len(table)}" for name, table in full.items())
    rebuilt = Check(rebuilt_name, True, rows)
    for cut in cuts:
        moment = pd.Timestamp(cut, tz="UTC")
        known = {
            name: table[table["available_at_utc"] <= moment]
            if "available_at_utc" in table
            else table
            for name, table in silver.items()
        }
        for name, part in build_tables(known, settings.hypotheses).items():
            keys = list(TABLES[name].keys)
            got = part.drop(columns=list(TABLES[name].outcomes)).set_index(keys)
            ref = full[name].set_index(keys)[got.columns].reindex(got.index)
            try:
                pd.testing.assert_frame_equal(got, ref, check_exact=False, check_dtype=False)
            except AssertionError as exc:
                detail = f"{name}, {cut.date()}: {str(exc).splitlines()[0]}"
                return [rebuilt, Check(cut_name, False, detail)]
    return [rebuilt, Check(cut_name, True, f"{len(cuts)} dat obcięcia")]


def check_snapshot_alignment(processed: Path, settings: Settings) -> Check:
    """Każda seria krypto użyta w cechach musi mieć dobę UTC, czyli cenę z chwili kursu FX.

    Kontrole obcięcia łapią przyszłość, ale nie cenę nieaktualną o kilkanaście godzin.
    """
    names = ("series_selection", "series_candidates")
    selection, candidates = (pd.read_parquet(processed / f"{n}.parquet") for n in names)
    columns = ["venue", "symbol", "utc_aligned"]
    crypto = pd.read_parquet(processed / "crypto_daily.parquet", columns=columns)
    aligned = crypto.groupby(["venue", "symbol"])["utc_aligned"].all()
    bad: set[str] = set()
    for cur in settings.features.currencies:
        picks = picks_for(selection, candidates, cur, settings.preprocess.selection.stablecoin)
        for venue, symbol in picks.consensus if picks else []:
            if not bool(aligned.get((venue, symbol), True)):
                bad.add(f"{venue} {symbol}")
    detail = str(sorted(bad) or "ok")
    return Check("silver: cena krypto z tej samej chwili co kurs", not bad, detail)


def check_panel_fx(panel: pd.DataFrame, fx_daily: pd.DataFrame) -> Check:
    good = fx_daily[~fx_daily["bad_tick"]].assign(currency=lambda d: d["pair"].str[3:])
    merged = panel.merge(good[["currency", "date", "close"]], on=["currency", "date"], how="left")
    seen = merged["fx"].notna()
    diff = int((merged.loc[seen, "fx"] != merged.loc[seen, "close"]).sum())
    return Check(
        "panel: fx = dzienny close Yahoo z silver",
        diff == 0,
        f"różnice: {diff} z {int(seen.sum())}",
    )


def distance_to_fixings(rates: pd.DataFrame, fixings: pd.DataFrame) -> pd.Series:
    """O ile (log) kurs z 00:00 UTC dnia d leży poza przedziałem fixingów z dni d-1 i d.

    Zero oznacza kurs między sąsiednimi fixingami. `rates` i `fixings`: date, rate; indeks wyniku
    to dni `rates`, które mają fixing po obu stronach (najwyżej 5 dni wcześniej i później).
    """
    left = rates.sort_values("date")
    quotes = fixings.sort_values("date").rename(columns={"rate": "fixing"})
    near = pd.Timedelta(days=5)
    before = pd.merge_asof(left, quotes, on="date", tolerance=near, allow_exact_matches=False)
    after = pd.merge_asof(left, quotes, on="date", tolerance=near, direction="forward")
    low = np.log(left["rate"].to_numpy() / before["fixing"].to_numpy())
    high = np.log(left["rate"].to_numpy() / after["fixing"].to_numpy())
    same_side = np.sign(low) * np.sign(high) > 0
    outside = np.where(same_side, np.minimum(np.abs(low), np.abs(high)), 0.0)
    outside[np.isnan(low) | np.isnan(high)] = np.nan
    return pd.Series(outside, index=pd.DatetimeIndex(left["date"])).dropna()


def check_fx_against_fixings(
    panel: pd.DataFrame, fixings: pd.DataFrame, settings: Settings
) -> Check:
    """Kurs Yahoo wobec niezależnego źródła: fixingów EBC (dla COP: kursu TRM).

    Waluty z preprocess.audited_currencies mogą mieć najwyżej 2% dni dalej niż 1% od przedziału
    sąsiednich fixingów. Pozostałe są podane informacyjnie (COP i IDR właśnie dlatego nie wchodzą
    do zakresu potwierdzającego).
    """
    official = fixings[fixings["source"].isin(["ecb", "trm"])]
    rates = panel[(panel["date"] >= pd.Timestamp(settings.sample.start)) & panel["fx"].notna()]
    shares: dict[str, float] = {}
    for cur, part in rates.groupby("currency"):
        quotes = official.loc[official["currency"] == cur, ["date", "rate"]]
        away = distance_to_fixings(part[["date", "fx"]].rename(columns={"fx": "rate"}), quotes)
        if not away.empty:
            shares[str(cur)] = float((away > FAR_FROM_FIXINGS).mean())
    audited = [cur for cur in shares if cur in settings.preprocess.audited_currencies]
    detail = ", ".join(f"{cur} {shares[cur]:.1%}" for cur in sorted(shares, key=shares.__getitem__))
    return Check(
        "silver: kurs Yahoo zgodny z fixingami (dni dalej niż 1%)",
        all(shares[cur] <= MAX_FAR_SHARE for cur in audited),
        detail,
    )


def check_scopes(settings: Settings, features_dir: Path) -> tuple[Check, pd.DataFrame]:
    fs = load_featureset(features_dir, settings.split)
    diag = scope_diagnostics(fs, settings.currency_rules)
    scopes = {name: cfg.currencies for name, cfg in settings.features.scopes.items()}
    bad = scope_violations(diag, scopes, settings.currency_rules.apply_to)
    return Check("zakresy: waluty spełniają currency_rules", not bad, str(bad or "ok")), diag


def quality_info(panel: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Udział notowań bez zmiany i skoków (flagi silver) wg waluty i okresu: informacyjnie."""
    train_end, oos = (
        pd.Timestamp(settings.split.initial_train_end),
        pd.Timestamp(settings.split.oos_start),
    )
    in_scope = panel["currency"].isin(settings.features.currencies)
    data = panel[in_scope & (panel["date"] >= pd.Timestamp(settings.sample.start))]
    period = np.where(
        data["date"] <= train_end, "train", np.where(data["date"] < oos, "test", "oos")
    )
    grouped = data.groupby(["currency", period])
    table = pd.DataFrame(
        {
            "rows": grouped.size(),
            "fx_stale_share": grouped["fx_stale_quote"].mean(),
            "fx_jump_share": grouped["fx_jump"].mean(),
        }
    )
    return pd.DataFrame(table.unstack())


def run_data_checks(
    settings: Settings, processed: Path, features: Path
) -> tuple[list[Check], pd.DataFrame, pd.DataFrame]:
    panel = pd.read_parquet(processed / "panel_daily.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    data = pd.read_parquet(features / "dataset.parquet")
    hypotheses = {
        name: pd.read_parquet(features / "hypotheses" / f"{name}.parquet") for name in TABLES
    }
    silver = read_silver(processed)
    cuts = _cut_dates(data["date"], "2024-06-01")
    cfg = settings.features
    scope_check, diag = check_scopes(settings, features)
    steps: list[Callable[[], Check]] = [
        lambda: check_gold_rows(data),
        lambda: check_targets(data, cfg.horizons, cfg.vol_horizons),
        lambda: check_gold_matches_panel(data, panel, settings),
        lambda: check_prospective_untouched(
            {"panel_daily": panel, "dataset": data, **hypotheses}, settings
        ),
        lambda: check_panel_fx(panel, pd.read_parquet(processed / "fx_daily.parquet")),
        lambda: check_fx_against_fixings(panel, silver["official_fixings"], settings),
        lambda: check_snapshot_alignment(processed, settings),
        lambda: check_feature_truncation(panel, settings, cuts),
        lambda: check_panel_asof(settings, processed, cuts),
    ]
    checks = [step() for step in steps]
    checks += check_hypotheses(settings, silver, hypotheses, cuts)
    return [*checks, scope_check], diag, quality_info(panel, settings)
