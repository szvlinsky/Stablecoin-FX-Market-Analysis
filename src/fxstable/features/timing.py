"""Zgodność kursu dziennego z godziną, o której powstał: wspólna dla audytu i raportu."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from fxstable.features.ops import known_at, median_known_between, pct_log

HOUR = pd.Timedelta(hours=1)


def abs_diff_bp(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> pd.Series:
    return pd.Series(np.abs(np.log(a) - np.log(b)) * 1e4).dropna()


def best_offset(curve: pd.DataFrame, column: str = "median_bp") -> int:
    return int(curve.index[int(np.nanargmin(curve[column].to_numpy(float)))])


def fixing_curve(
    fixings: pd.DataFrame, rate: pd.Series, shifts: Iterable[int] = range(-6, 7)
) -> pd.DataFrame:
    """Kurs oficjalny wobec mediany kursu rynkowego z okna kwotowania przesuniętego o k godzin.

    `fixings` ma kolumny rate, quoted_from_utc i quoted_to_utc, a `rate` to kurs godzinowy z
    indeksem = chwila, w której był znany. Minimum przy k = 0 potwierdza godziny kwotowania
    przyjęte w `ingestion/sources/fixings.py`.
    """
    start, end = (pd.DatetimeIndex(fixings[c]) for c in ("quoted_from_utc", "quoted_to_utc"))
    rows = []
    for k in shifts:
        move = pd.Timedelta(hours=k)
        market = median_known_between(rate, start + move, end + move, pd.Timedelta(hours=2))
        diff = abs_diff_bp(fixings["rate"].to_numpy(float), market.to_numpy(float))
        rows.append({"shift_h": k, "median_bp": diff.median(), "n": len(diff)})
    return pd.DataFrame(rows).set_index("shift_h")


def audit_fixings(fixings: pd.DataFrame, fx_hourly: pd.DataFrame) -> pd.DataFrame:
    """Dla każdego kursu oficjalnego: przesunięcie okna, przy którym najlepiej pasuje do rynku."""
    rows = []
    for (currency, source), part in fixings.groupby(["currency", "source"]):
        bars = fx_hourly[fx_hourly["pair"] == f"USD{currency}"]
        if bars.empty:
            continue
        curve = fixing_curve(part, bars.set_index("available_at_utc")["close"])
        median = curve["median_bp"]
        rows.append(
            {
                "currency": currency,
                "source": source,
                "best_shift_h": best_offset(curve),
                "median_bp_at0": float(median[0]),
                "median_bp_next": float(median.drop(0).min()),
                "n_days": int(curve["n"][0]),
            }
        )
    return pd.DataFrame(rows)


def timing_profile(
    quotes: pd.Series, prices: pd.Series, offsets: Sequence[int], *, window: int = 24
) -> pd.Series:
    """Audyt godziny notowania: korelacja dziennej zmiany kursu z 24-godzinną zmianą USDT.

    `offsets` to godziny końca okna względem 00:00 UTC dnia notowania. Maksimum wskazuje, o której
    godzinie kurs jest naprawdę zapisywany (rynki poruszają się razem, więc zgodność jest
    największa, gdy oba okna pokrywają tę samą dobę).
    """
    change = pct_log(quotes).diff()
    days = pd.DatetimeIndex(quotes.index)
    single = days.to_series().diff().dt.days.eq(1).to_numpy()
    values = {}
    for offset in offsets:
        end = days.tz_localize("UTC") + offset * HOUR
        level = pct_log(known_at(prices, end)).to_numpy()
        before = pct_log(known_at(prices, end - window * HOUR)).to_numpy()
        move = pd.Series(level - before, index=change.index)
        values[offset] = float(change[single].corr(move[single]))
    return pd.Series(values)
