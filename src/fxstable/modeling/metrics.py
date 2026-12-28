"""Metryki prognoz: RMSE względem błądzenia losowego, test Clarka-Westa i korekta Holma."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pandas as pd

Array = npt.ArrayLike


def rmse(y: Array, forecast: Array) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(forecast, float)) ** 2)))


def rmse_vs_rw(y: Array, forecast: Array) -> float:
    """RMSE modelu / RMSE błądzenia losowego bez dryfu (prognoza zwrotu = 0). < 1: model lepszy."""
    return rmse(y, forecast) / rmse(y, 0.0)


def newey_west_t(x: Array, lag: int) -> float:
    """Statystyka t średniej z błędem standardowym Neweya-Westa (wagi Bartletta)."""
    v = np.asarray(x, float)
    n, centered = len(v), v - np.mean(v)
    variance = centered @ centered / n
    for k in range(1, min(lag, n - 1) + 1):
        variance += 2 * (1 - k / (lag + 1)) * (centered[k:] @ centered[:-k]) / n
    return float(np.mean(v) / math.sqrt(variance / n)) if variance > 0 else float("nan")


def clark_west(
    y: pd.Series, small: pd.Series, large: pd.Series, dates: pd.Series, *, horizon: int
) -> tuple[float, float]:
    """Test Clarka-Westa: czy model `large` (zagnieżdżający `small`) jest dokładniejszy.

    Różnicę strat uśredniamy po walutach w każdym dniu (waluty z jednego dnia są skorelowane),
    a błąd standardowy liczymy z lagiem h-1 (cele nakładają się w horyzoncie h).
    Zwraca statystykę t i jednostronną p-wartość (H1: large lepszy).
    """
    adjusted = (y - small) ** 2 - ((y - large) ** 2 - (small - large) ** 2)
    daily = adjusted.groupby(dates.to_numpy()).mean().sort_index()
    t = newey_west_t(daily, horizon - 1)
    return t, 0.5 * math.erfc(t / math.sqrt(2)) if not math.isnan(t) else float("nan")


def holm(p_values: pd.Series) -> pd.Series:
    """Wartości p skorygowane o liczbę porównań w jednej rodzinie testów (Holm, 1979).

    Przy dziewięciu testach bez żadnego efektu szansa na choć jedno p < 0,05 wynosi 37%. Po
    korekcie ta szansa nie przekracza 5%, bez założeń o zależności między testami.
    """
    values = p_values.to_numpy(float)
    order = np.argsort(values)
    steps = values[order] * np.arange(len(values), 0, -1)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(np.maximum.accumulate(steps), 1.0)
    return pd.Series(adjusted, index=p_values.index)
