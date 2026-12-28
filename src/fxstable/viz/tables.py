"""Tabele do pracy: polskie liczby, zapis do CSV."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fxstable.viz import theme


def _text(value: Any, places: int) -> str:
    if pd.isna(value):
        return "–"
    if not isinstance(value, int | float | np.number):
        return str(value)
    smallest = 10.0**-places
    if places >= 3 and 0 < value < smallest:  # p-wartość bliska zera to nie „0,000”
        return "<" + theme.number(smallest, places)
    return theme.number(float(value), places)


def polish(frame: pd.DataFrame, digits: int | Mapping[str, int] = 2) -> pd.DataFrame:
    """Ramka z liczbami zamienionymi na polski zapis; brak danych to pauza."""
    out = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        places = digits if isinstance(digits, int) else digits.get(str(column), 2)
        if pd.api.types.is_integer_dtype(frame[column]):
            places = 0
        out[column] = [_text(value, places) for value in frame[column]]
    return out


def save(text: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    """CSV do Excela (średnik, UTF-8 z BOM); LF, żeby skrót pliku nie zależał od systemu."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text.to_csv(path, sep=";", index=index, encoding="utf-8-sig", lineterminator="\n")
