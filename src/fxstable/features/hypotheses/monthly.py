"""H2: miesięczna premia krypto MFW a kurs oficjalny."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from fxstable.features.ops import pct_log
from fxstable.features.settings import MonthlyTest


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
        rate = pct_log(series["official_rate"])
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
