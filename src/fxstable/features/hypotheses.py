"""Tabele testów hipotez (gold): jeden plik na hipotezę, każdy wiersz z chwilą prognozy i wyniku.

`origin` mówi, kiedy znane są cechy, a `resolved`, kiedy znany jest wynik. Model w chwili t uczy się
tylko na wierszach z `resolved <= t`. Jednostką jest miesiąc (`monthly`) albo dzień, a zmiany
i premie są w procentach (100 * różnica logarytmów).

Funkcje `*_panel` przyjmują godziny jako argumenty, bo notatniki sprawdzają wrażliwość na nie;
`build_tables` składa z nich tabele zgodne z sekcją `hypotheses` w params.yaml.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from fxstable.config import Settings
from fxstable.features.dataset import FeaturePaths
from fxstable.features.ops import excess, known_at, median_known_between
from fxstable.features.registry import FeatureError
from fxstable.features.settings import ClockTest, HypothesesConfig, MonthlyTest, OvernightTest

DAY, HOUR = pd.Timedelta(days=1), pd.Timedelta(hours=1)
LEVEL_WINDOW = 20  # luka i odchylenia kursów: względem średniej z tylu poprzednich notowań
MAX_PRICE_AGE = pd.Timedelta(hours=3)  # w oknie kwotowania bez handlu: najstarsza dozwolona cena

INPUTS = (
    "crypto_daily", "crypto_hourly", "fx_daily", "official_fixings", "monthly_rates", "p2p_prices",
    "reference_daily", "series_selection",
)  # fmt: skip


@dataclass(frozen=True)
class TableSpec:
    """Opis tabeli hipotezy, w tym cechy porównywanych modeli: B to zawsze A plus stablecoin."""

    keys: tuple[str, ...]
    outcomes: tuple[str, ...]  # kolumny, które z założenia znają przyszłość (nie są cechami)
    baseline: tuple[str, ...]  # model A
    stablecoin: tuple[str, ...]  # to, co dodaje model B

    def columns(self, model: Literal["A", "B"]) -> list[str]:
        return [*self.baseline, *(self.stablecoin if model == "B" else ())]


# Nazwy tabel = nazwy sekcji `hypotheses` w params.yaml i plików data/features/hypotheses/.
TABLES: dict[str, TableSpec] = {
    "clock": TableSpec(
        keys=("currency", "source", "date"),
        outcomes=(
            "target", "resolved", "usable", "usdt_by_date", "premium_by_date", "excess_by_date",
        ),
        baseline=(),
        stablecoin=("excess_in_window",),
    ),
    "monthly": TableSpec(
        keys=("horizon", "currency", "month"),
        outcomes=("target", "devaluation"),
        baseline=("momentum_1", "momentum_3", "momentum_6", "momentum_12", "volatility_12"),
        stablecoin=("premium", "premium_change_3", "premium_median_12"),
    ),
    # odchylenie kursu od samego siebie (np. spread_mep dla MEP) jest puste
    "overnight": TableSpec(
        keys=("rate", "date"),
        outcomes=("target",),
        baseline=(
            "lag", "momentum_5", "volatility_10", "official_5",
            "spread_mep", "spread_ccl", "spread_blue", "spread_official",
        ),
        stablecoin=("night", "gap"),
    ),
    "official": TableSpec(
        keys=("date",), outcomes=("target",), baseline=("lag",), stablecoin=("gap",)
    ),
}  # fmt: skip

Tables = Mapping[str, pd.DataFrame]


def _pct_log(values: pd.Series) -> pd.Series:
    return pd.Series(100 * np.log(values.where(values > 0)), index=values.index)


def _ordinals(days: pd.DatetimeIndex) -> list[int]:
    return [day.toordinal() for day in days]


# --- monthly: miesięczna premia krypto a kurs oficjalny -------------------------------------------


def month_code(text: str) -> int:
    """'2021-01' -> liczba porządkowa miesiąca zgodna z kolumną `origin` tabeli `monthly`."""
    period = pd.Period(text, freq="M")
    return int(period.year) * 12 + int(period.month)


def _label(condition: npt.NDArray[np.bool_], known: pd.Series, names: tuple[str, str]) -> pd.Series:
    """Etykieta grupy; brak danych zostaje brakiem, a nie trafia do drugiej grupy."""
    return pd.Series(np.where(condition, *names), index=known.index).where(known.notna())


def devaluation_ahead(log_rate: pd.Series, *, months: int, size_pct: float) -> pd.Series:
    """1, gdy w ciągu `months` miesięcy po miesiącu t+1 kurs osłabił się o ponad `size_pct` %.

    `log_rate` to 100 * ln kursu jednej waluty, miesiąc po miesiącu. NaN, gdy okno nie jest w
    całości znane. Zdarzenie waży tyle samo bez względu na skalę ruchu, więc wynik nie zależy od
    kilku największych dewaluacji.
    """
    base = log_rate.shift(-1)
    ahead = pd.concat([log_rate.shift(-lead) for lead in range(2, months + 2)], axis=1)
    full = ahead.notna().all(axis=1) & base.notna()
    moved = ahead.max(axis=1) - base > 100 * np.log1p(size_pct / 100)
    return pd.Series(moved, dtype=float).where(full)


def monthly_panel(rates: pd.DataFrame, horizon: int, cfg: MonthlyTest) -> pd.DataFrame:
    """Waluta x miesiąc z tabeli silver `monthly_rates`.

    Dane są średnimi miesięcznymi, więc zmiana od średniej z miesiąca t zawierałaby ruch, który już
    zaszedł w miesiącu t. Dlatego cel biegnie od t+1 do t+1+h: `resolved = origin + 1 + h`.
    Prognoza może więc powstać dopiero po zakończeniu miesiąca t+1, gdy premia z miesiąca t jest już
    opublikowana.

    Dwa podziały służą TYLKO do grupowania wyników, model ich nie widzi:
    * `premium_level`: "high", gdy mediana premii z ostatnich 12 miesięcy przekracza próg;
    * `account`: "closed" przy indeksie Chinna-Ito poniżej progu (miara prawna, niezależna od
      premii).
    """
    parts = []
    for currency, group in rates.groupby("currency"):
        series = group.set_index(pd.PeriodIndex(group["month"], freq="M")).sort_index()
        full = pd.period_range(series.index.min(), series.index.max(), freq="M")
        series = series.reindex(full)
        rate = _pct_log(series["official_rate"])
        premium = pd.Series(100 * np.log1p(series["premium_pct"] / 100), index=full)
        part = pd.DataFrame({"currency": str(currency), "month": full.to_timestamp()}, index=full)
        part["log_rate"], part["premium"] = rate, premium
        part["premium_change_3"] = premium.diff(3)
        part["premium_median_12"] = premium.rolling(12, min_periods=6).median()
        for lag in (1, 3, 6, 12):
            part[f"momentum_{lag}"] = rate.diff(lag)
        part["volatility_12"] = rate.diff().rolling(12, min_periods=6).std()
        part["volume_decile"], part["openness"] = series["volume_decile"], series["openness"]
        part["origin"] = np.asarray(full.year * 12 + full.month, dtype=int)
        part["target"] = rate.shift(-1 - horizon) - rate.shift(-1)
        part["devaluation"] = devaluation_ahead(
            rate, months=cfg.event_months, size_pct=cfg.event_size_pct
        )
        parts.append(part)
    panel = pd.concat(parts, ignore_index=True)
    panel["horizon"], panel["resolved"] = horizon, panel["origin"] + 1 + horizon
    median, openness = panel["premium_median_12"], panel["openness"]
    high = median.to_numpy() > cfg.premium_threshold_pct
    closed = openness.to_numpy() < cfg.closed_below
    panel["premium_level"] = _label(high, median, ("high", "low"))
    panel["account"] = _label(closed, openness, ("closed", "open"))
    return panel


# --- overnight: Argentyna, ruch USDT przy zamkniętym rynku ----------------------------------------


def session_days(quotes: pd.Series) -> pd.DatetimeIndex:
    """Dni sesyjne: dzień roboczy z nowym notowaniem (źródła powtarzają kurs w dni wolne)."""
    known = quotes.dropna().sort_index()
    days = pd.DatetimeIndex(known.index)
    return days[(days.day_of_week < 5) & (known.diff().abs() > 0).to_numpy()]


def overnight_panel(
    quotes: pd.Series,
    prices: pd.Series,
    sessions: pd.DatetimeIndex,
    *,
    close_hour_utc: int = 20,
    origin_hour_utc: int = 13,
) -> pd.DataFrame:
    """Prognoza dziennej zmiany kursu robiona rano, przed otwarciem rynku lokalnego.

    Buenos Aires to UTC-3: 20:00 UTC = zamknięcie o 17:00, 13:00 UTC = 10:00. `night` to ruch USDT,
    gdy rynek lokalny był zamknięty, `gap` to odchylenie USDT od kursu na poprzednim zamknięciu
    względem średniej z 20 poprzednich sesji, `nights` to liczba nocy od poprzedniej sesji (3 po
    zwykłym weekendzie). `prices` to cena USDT z indeksem = chwila dostępności.
    """
    days = sessions.sort_values()
    level = _pct_log(quotes.reindex(days))
    previous = days[:-1].tz_localize("UTC") + close_hour_utc * HOUR
    morning = days[1:].tz_localize("UTC") + origin_hour_utc * HOUR
    at_close = _pct_log(known_at(prices, previous)).to_numpy()
    at_origin = _pct_log(known_at(prices, morning)).to_numpy()
    panel = pd.DataFrame({"target": level.diff()}, index=days)
    panel["lag"] = panel["target"].shift(1)
    panel["night"] = np.r_[np.nan, at_origin - at_close]
    gap = pd.Series(np.r_[np.nan, at_close], index=days) - level.shift(1)
    panel["gap"] = excess(gap, LEVEL_WINDOW)
    panel["nights"] = days.to_series().diff().dt.days
    panel["origin"] = _ordinals(days)
    panel["resolved"] = panel["origin"] + 1
    return panel.rename_axis("date").reset_index()


def local_context(levels: pd.DataFrame, rate: str) -> pd.DataFrame:
    """Cechy bez stablecoina dla kursu `rate`, znane na POPRZEDNIM zamknięciu.

    `levels` to 100 * ln kursów w dniach sesyjnych; kolumna `official` opisuje tempo dewaluacji.
    `spread_*` to odchylenie innego kursu lokalnego od `rate` względem średniej z 20 sesji.
    """
    known = levels.shift(1)
    out = pd.DataFrame(index=levels.index)
    out["momentum_5"] = known[rate].diff(5)
    out["volatility_10"] = known[rate].diff().rolling(10).std()
    out["official_5"] = known["official"].diff(5)
    for other in levels.columns.drop(rate):
        out[f"spread_{other}"] = excess(known[other] - known[rate], LEVEL_WINDOW)
    return out


def overnight_table(silver: Tables, cfg: OvernightTest) -> pd.DataFrame:
    """Tabela `overnight`: wiersz na kurs (`rate`) i sesję."""
    names = {series: name for name, series in cfg.rates.items()}
    reference = silver["reference_daily"]
    quotes = reference[reference["name"].isin(names)].pivot(
        index="date", columns="name", values="value"
    )
    quotes = quotes.rename(columns=names)[pd.Timestamp(cfg.start) :]
    sessions = session_days(quotes[cfg.calendar])
    levels = quotes.reindex(sessions).apply(_pct_log)
    prices = usdt_prices(silver, cfg.currency, "crypto_hourly")
    parts = []
    for rate in [name for name in cfg.rates if name != "official"]:
        panel = overnight_panel(
            quotes[rate],
            prices,
            sessions,
            close_hour_utc=cfg.close_hour_utc,
            origin_hour_utc=cfg.origin_hour_utc,
        )
        panel.insert(0, "rate", rate)
        parts.append(panel.merge(local_context(levels, rate), left_on="date", right_index=True))
    return pd.concat(parts, ignore_index=True)


# --- official: Boliwia, poranna cena P2P a kurs banku centralnego ---------------------------------


def official_panel(
    official: pd.Series, p2p: pd.Series, *, hour_utc: int = 12, lead_days: int = 1
) -> pd.DataFrame:
    """Czy cena P2P z rana dnia d-1 prognozuje kurs oficjalny ogłaszany na dzień d.

    Kurs na dzień d jest już znany wczesnym rankiem dnia d, więc powstaje z transakcji dnia d-1.
    Dlatego prognoza musi powstać rano dnia d-1 (12:00 UTC = 8:00 w La Paz), przed tymi
    transakcjami. `lead_days=0` z godziną 4 odtwarza błędne, spóźnione ustawienie.
    """
    days = pd.DatetimeIndex(official.index).sort_values()
    rate = _pct_log(official.reindex(days))
    moments = (days - lead_days * DAY).tz_localize("UTC") + hour_utc * HOUR
    price = pd.Series(_pct_log(known_at(p2p, moments)).to_numpy(), index=days)
    panel = pd.DataFrame({"target": rate.diff()}, index=days)
    panel["lag"] = panel["target"].shift(1)
    panel["gap"] = excess(price - rate.shift(1), LEVEL_WINDOW)
    panel["p2p_change"] = price.diff()
    panel["origin"] = _ordinals(days)
    panel["resolved"] = panel["origin"] + 1
    return panel.rename_axis("date").reset_index()


def official_table(
    silver: Tables, cfg: HypothesesConfig, *, hour_utc: int | None = None, lead_days: int = 1
) -> pd.DataFrame:
    """Tabela `official`. Nowy kurs dotyczy dni od wtorku do soboty; pozostałe go powtarzają."""
    test = cfg.official
    fixings, p2p = silver["official_fixings"], silver["p2p_prices"]
    rate = fixings[(fixings["source"] == test.source) & (fixings["currency"] == test.currency)]
    offers = p2p[(p2p["platform"] == test.platform) & (p2p["fiat"] == test.currency)]
    panel = official_panel(
        rate.set_index("date")["rate"],
        offers.set_index("available_at_utc")["mid"],
        hour_utc=test.origin_hour_utc if hour_utc is None else hour_utc,
        lead_days=lead_days,
    )
    new_rate: pd.Series = panel["date"].dt.day_of_week.between(1, 5)
    return panel[new_rate & (panel["date"] >= pd.Timestamp(test.start))].reset_index(drop=True)


# --- clock: premia po dacie i w chwili kwotowania -------------------------------------------------


def clock_panel(
    quotes: pd.DataFrame, daily: pd.Series, prices: pd.Series, cfg: ClockTest
) -> pd.DataFrame:
    """Ta sama premia USDT policzona dwa razy dla jednego źródła kursu.

    `by_date`: cena z końca doby UTC o tej samej dacie, czyli zwykłe złączenie po dacie. Powstaje
    PO kwotowaniu kursu, więc zawiera część zmiany, którą ma prognozować. `in_window`: mediana cen
    z okna kwotowania. `target` to zmiana kursu do następnego notowania tego samego źródła.
    `quotes` ma kolumny date, rate, quoted_from_utc i quoted_to_utc; `daily` i `prices` to ceny USDT
    z indeksem = chwila dostępności.
    """
    columns = ["date", "rate", "quoted_from_utc", "quoted_to_utc"]
    out = quotes[columns].sort_values("date").reset_index(drop=True)
    days = pd.DatetimeIndex(out["date"])
    start, end = (pd.DatetimeIndex(out[name]) for name in columns[2:])
    at_midnight = known_at(daily, days.tz_localize("UTC") + DAY, pd.Timedelta(0))
    out["usdt_by_date"] = at_midnight.to_numpy()
    out["usdt_in_window"] = median_known_between(prices, start, end, MAX_PRICE_AGE).to_numpy()
    rate = _pct_log(out["rate"])
    for name in ("by_date", "in_window"):
        out[f"premium_{name}"] = _pct_log(out[f"usdt_{name}"]) - rate
        out[f"excess_{name}"] = excess(out[f"premium_{name}"], cfg.window)
    change = rate.diff()
    out["target"] = change.shift(-1)
    out["origin"] = _ordinals(days)
    out["resolved"] = out["origin"].shift(-1).astype("Int64")
    suspect = (change.abs() > cfg.max_change_pct) | (change == 0)
    out["usable"] = ~(suspect | suspect.shift(-1, fill_value=False))
    return out


def rate_quotes(silver: Tables, currency: str) -> dict[str, pd.DataFrame]:
    """Źródło -> notowania kursu waluty za dolara: Yahoo (00:00 UTC) i kursy oficjalne."""
    fx, fixings = silver["fx_daily"], silver["official_fixings"]
    yahoo = fx[(fx["pair"] == f"USD{currency}") & ~fx["bad_tick"] & ~fx["nonpositive"]]
    yahoo = yahoo.assign(
        rate=yahoo["close"],
        quoted_from_utc=yahoo["snapshot_utc"],
        quoted_to_utc=yahoo["snapshot_utc"],
    )
    official = fixings[fixings["currency"] == currency]
    return {"yahoo": yahoo} | {str(name): part for name, part in official.groupby("source")}


def usdt_prices(
    silver: Tables, currency: str, table: str, venue: str | None = None, base: str = "USDT"
) -> pd.Series:
    """Zamknięcia świec USDT/waluta (indeks = koniec świecy) z giełdy głównej albo wskazanej."""
    if venue is None:
        chosen = silver["series_selection"]
        chosen = chosen[(chosen["currency"] == currency) & (chosen["role"] == "primary")]
        if chosen.empty:
            raise FeatureError(f"{currency}: brak giełdy głównej w series_selection")
        venue = str(chosen["venue"].iloc[0])
    candles = silver[table]
    mask = (candles["venue"] == venue) & (candles["symbol"] == f"{base}/{currency}")
    if not mask.any():
        raise FeatureError(f"{table}: brak świec {venue} {base}/{currency}")
    return candles[mask].set_index("available_at_utc")["close"].sort_index().rename(venue)


def clock_table(silver: Tables, cfg: ClockTest) -> pd.DataFrame:
    """Tabela `clock`: wiersz na walutę, źródło kursu i dzień notowania."""
    parts = []
    for currency in cfg.currencies:
        daily = usdt_prices(silver, currency, "crypto_daily")
        for source, quotes in rate_quotes(silver, currency).items():
            # Yahoo notuje o 00:00 UTC, czyli dokładnie na zamknięciu świecy dziennej
            prices = (
                daily
                if source == "yahoo"
                else usdt_prices(silver, currency, "crypto_hourly", str(daily.name))
            )
            panel = clock_panel(quotes, daily, prices, cfg)
            for position, (name, value) in enumerate(
                {"currency": currency, "source": source, "venue": str(daily.name)}.items()
            ):
                panel.insert(position, name, value)
            parts.append(panel[panel["usdt_by_date"].notna() | panel["usdt_in_window"].notna()])
    return pd.concat(parts, ignore_index=True)


def timing_profile(
    quotes: pd.Series, prices: pd.Series, offsets: Sequence[int], *, window: int = 24
) -> pd.Series:
    """Audyt godziny notowania: korelacja dziennej zmiany kursu z 24-godzinną zmianą USDT.

    `offsets` to godziny końca okna względem 00:00 UTC dnia notowania. Maksimum wskazuje, o której
    godzinie kurs jest naprawdę zapisywany (rynki poruszają się razem, więc zgodność jest
    największa, gdy oba okna pokrywają tę samą dobę).
    """
    change = _pct_log(quotes).diff()
    days = pd.DatetimeIndex(quotes.index)
    single = days.to_series().diff().dt.days.eq(1).to_numpy()
    values = {}
    for offset in offsets:
        end = days.tz_localize("UTC") + offset * HOUR
        level = _pct_log(known_at(prices, end)).to_numpy()
        before = _pct_log(known_at(prices, end - window * HOUR)).to_numpy()
        move = pd.Series(level - before, index=change.index)
        values[offset] = float(change[single].corr(move[single]))
    return pd.Series(values)


# --- etap DVC -------------------------------------------------------------------------------------


def build_tables(silver: Tables, cfg: HypothesesConfig) -> dict[str, pd.DataFrame]:
    """Wszystkie tabele hipotez z tabel silver."""
    monthly = [monthly_panel(silver["monthly_rates"], h, cfg.monthly) for h in cfg.monthly.horizons]
    return {
        "clock": clock_table(silver, cfg.clock),
        "monthly": pd.concat(monthly, ignore_index=True),
        "overnight": overnight_table(silver, cfg.overnight),
        "official": official_table(silver, cfg),
    }


def read_silver(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Tabele silver, z których powstają tabele hipotez."""
    files = {name: processed_dir / f"{name}.parquet" for name in INPUTS}
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        raise FeatureError(f"brak tabel silver {missing}: uruchom fxstable preprocess all")
    return {name: pd.read_parquet(path) for name, path in files.items()}


def _summary(table: pd.DataFrame, column: str, groups: Sequence[str]) -> dict[str, Any]:
    """Zakres dat i liczba wierszy ze znanym wynikiem, łącznie i w grupach."""
    complete = table.dropna(subset=["target"])
    counts: dict[str, int] = {}
    if groups:
        labels = complete[list(groups)].astype(object).fillna("brak").astype(str)
        sizes = labels.agg("/".join, axis=1).value_counts().sort_index()
        counts = {str(label): int(n) for label, n in sizes.items()}
    return {
        "rows": len(table),
        "rows_with_target": len(complete),
        "first": str(table[column].min().date()),
        "last": str(table[column].max().date()),
        "groups": counts,
    }


def run_hypotheses(settings: Settings, paths: FeaturePaths) -> dict[str, Any]:
    """Zapisuje tabele do data/features/hypotheses i raport z licznościami."""
    tables = build_tables(read_silver(paths.processed_dir), settings.hypotheses)
    for name, table in tables.items():
        if table.duplicated(list(TABLES[name].keys)).any():
            raise FeatureError(f"{name}: powtórzone klucze {TABLES[name].keys}")
        paths.hypothesis(name).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(paths.hypothesis(name), index=False)
    report = {
        "clock": _summary(tables["clock"], "date", ["currency", "source"]),
        "monthly": _summary(tables["monthly"], "month", ["horizon", "account"]),
        "overnight": _summary(tables["overnight"], "date", ["rate"]),
        "official": _summary(tables["official"], "date", []),
    }
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (paths.reports_dir / "hypotheses.json").write_text(text, encoding="utf-8", newline="\n")
    return report
