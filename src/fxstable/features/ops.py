"""Małe operacje na seriach wspólne dla cech, celów i tabel hipotez (tylko wstecz)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_log(series: pd.Series) -> pd.Series:
    """Logarytm naturalny; wartości niedodatnie dają NaN (zamiast -inf lub błędu)."""
    return pd.Series(np.log(series.where(series > 0)), index=series.index)


def pct_log(series: pd.Series) -> pd.Series:
    """100 * ln: różnice takich poziomów to zmiany i premie w procentach."""
    return pd.Series(100 * np.log(series.where(series > 0)), index=series.index)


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


def median_known_between(
    values: pd.Series, start: pd.DatetimeIndex, end: pd.DatetimeIndex, max_age: pd.Timedelta
) -> pd.Series:
    """Mediana wartości, które stały się znane w oknie [start, end]; w pustym oknie ostatnia znana.

    Dla świec godzinowych i okna kwotowania to mediana cen z pełnych godzin tego okna. Mediana, a
    nie średnia, bo jedna pomyłkowa transakcja potrafi zawyżyć cenę kilkanaście razy (Bitso,
    USDT/COP, 24.02.2023: 65 000 zamiast ok. 4 700).
    """
    ordered = values.dropna().sort_index()
    prices, moments = ordered.to_numpy(float), pd.DatetimeIndex(ordered.index)
    first = moments.searchsorted(start, side="left")
    after = moments.searchsorted(end, side="right")
    typical = [
        float(np.median(prices[i:j])) if j > i else np.nan
        for i, j in zip(first, after, strict=True)
    ]
    return pd.Series(typical, index=end).where(after > first, known_at(values, end, max_age))


def winsorize(series: pd.Series) -> pd.Series:
    return series.clip(lower=float(series.quantile(0.01)), upper=float(series.quantile(0.99)))


def noise_stats(daily: pd.Series, five_day: pd.Series) -> dict[str, float]:
    """AR(1) zwrotów dziennych i VR(5) (winsoryzowane 1%); AR(1) < 0 i VR < 1 oznaczają szum."""
    r1, r5 = winsorize(daily.dropna()), winsorize(five_day.dropna())
    return {"ar1": float(r1.autocorr(1)), "vr5": float(r5.var() / (5 * r1.var()))}
