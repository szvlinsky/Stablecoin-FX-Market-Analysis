"""Cele prognozy: zwrot logarytmiczny i zmienność w horyzoncie h (wiersze z kursem)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from fxstable.features.ops import safe_log


def max_calendar_span(h: int) -> int:
    """Największy dopuszczalny odstęp kalendarzowy (dni) między t a t+h wierszami.

    h dni roboczych to ok. 7h/5 dni kalendarzowych; zapas 4 dni pokrywa święta. Dłuższy
    odstęp oznacza dziurę w danych, więc cel jest wtedy pusty.
    """
    return math.ceil(h * 7 / 5) + 4


def add_targets(
    frame: pd.DataFrame, horizons: Sequence[int], vol_horizons: Sequence[int]
) -> pd.DataFrame:
    """Dopisuje y{h} (zwrot), v{h} (średni |zwrot| dzienny w t+1..t+h) i end{h} (koniec okna).

    `frame` ma kolumny date i lvl (poziom celu), jeden wiersz na dzień z obserwowanym kursem.
    Cele patrzą w przód z konstrukcji; end{h} służy do embargo (purging) przy walidacji.
    """
    lvl, date = frame["lvl"], frame["date"]
    abs_ret = safe_log(lvl).diff().abs()
    out: dict[str, pd.Series] = {}
    for h in horizons:
        end, future = date.shift(-h), lvl.shift(-h)
        valid = future.notna() & ((end - date).dt.days <= max_calendar_span(h))
        out[f"y{h}"] = safe_log(future / lvl).where(valid)
        out[f"end{h}"] = end.where(valid)
        if h in vol_horizons:
            out[f"v{h}"] = abs_ret.rolling(h).mean().shift(-h).where(valid)
    return pd.DataFrame(out, index=frame.index)
