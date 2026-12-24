"""Małe operacje na seriach wspólne dla cech, celów i tabel hipotez (tylko wstecz)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_log(series: pd.Series) -> pd.Series:
    """Logarytm naturalny; wartości niedodatnie dają NaN (zamiast -inf lub błędu)."""
    return pd.Series(np.log(series.where(series > 0)), index=series.index)


def excess(series: pd.Series, window: int, min_periods: int = 10) -> pd.Series:
    """Odchylenie od średniej z `window` poprzednich wartości: usuwa stały poziom premii."""
    return series - series.shift(1).rolling(window, min_periods=min_periods).mean()


def known_at(
    values: pd.Series, moments: pd.DatetimeIndex, max_age: pd.Timedelta | None = None
) -> pd.Series:
    """Ostatnia wartość znana w podanych chwilach; NaN przed pierwszą i gdy starsza niż `max_age`.

    Indeks `values` to chwila dostępności (np. koniec świecy), a nie początek obserwacji. Z wartości
    o tej samej chwili liczy się ostatnia w kolejności serii.
    """
    ordered = values.dropna().sort_index(kind="stable")
    ordered = ordered[~ordered.index.duplicated(keep="last")]
    found = ordered.reindex(moments, method="ffill", tolerance=max_age)
    return pd.Series(found.to_numpy(float), index=moments)


def mean_known_between(
    values: pd.Series, start: pd.DatetimeIndex, end: pd.DatetimeIndex, max_age: pd.Timedelta
) -> pd.Series:
    """Średnia wartości, które stały się znane w oknie [start, end]; w pustym oknie ostatnia znana.

    Dla świec godzinowych i okna kwotowania to średnia cen z pełnych godzin tego okna.
    """
    ordered = values.dropna().sort_index()
    moments = pd.DatetimeIndex(ordered.index)
    total = np.r_[0.0, np.cumsum(ordered.to_numpy(float))]
    first = moments.searchsorted(start, side="left")
    after = moments.searchsorted(end, side="right")
    count = after - first
    mean = pd.Series((total[after] - total[first]) / np.where(count > 0, count, np.nan), index=end)
    return mean.where(count > 0, known_at(values, end, max_age))
