"""Wspólna reguła oceny: cena stablecoina pomaga, gdy model B jest lepszy od OBU modeli bez niej."""

from __future__ import annotations

import pandas as pd

from fxstable.modeling.evaluation import diebold_mariano, r2_oos
from fxstable.modeling.metrics import clark_west


def beats_both(
    frame: pd.DataFrame, first: str, second: str, *, horizon: int, target: str = "target"
) -> dict[str, float]:
    """Model `second` (B) wobec `first` (A) i błądzenia losowego naraz.

    Hipoteza zerowa mówi, że B nie jest lepszy od co najmniej jednego z nich, więc wspólne p to
    większe z dwóch p (test przecięcia-sumy, Berger 1982). Dwustronny test DM nie rozróżnia
    kierunku: gdy B przegrywa z którymś modelem, p = 1.
    """
    used = frame.dropna(subset=[target, first, second])
    y, dates, a, b = used[target], used["origin"], used[first], used[second]
    walk = 0 * y
    r2_a, r2_b = r2_oos(y, walk, a), r2_oos(y, walk, b)
    nested = [clark_west(y, base, b, dates, horizon=horizon)[1] for base in (walk, a)]
    equal = [diebold_mariano(y, base, b, dates, horizon=horizon)[1] for base in (walk, a)]
    return {
        "r2_a": r2_a,
        "r2_b": r2_b,
        "p_dm": max(equal) if r2_b > max(0.0, r2_a) else 1.0,
        "p_cw": max(nested),
    }
