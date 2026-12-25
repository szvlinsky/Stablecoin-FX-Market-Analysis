"""Tabele do pracy: polskie liczby, podpis nad tabelą, zapis do CSV i kontrola liczb w opisach."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from fxstable.config import PROJECT_ROOT
from fxstable.viz import theme

if TYPE_CHECKING:
    from pandas.io.formats.style import Styler

TABLES = PROJECT_ROOT / "reports" / "thesis" / "tables"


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


def show(
    frame: pd.DataFrame,
    caption: str,
    *,
    digits: int | Mapping[str, int] = 2,
    name: str | None = None,
    index: bool = True,
    folder: Path = TABLES,
) -> Styler:
    """Tabela gotowa do wklejenia. `name` zapisuje ją także jako CSV (średnik, UTF-8 z BOM)."""
    text = polish(frame, digits)
    if name is not None:
        save(text, folder / f"{name}.csv", index=index)
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    style = text.style.set_caption(caption).set_table_styles(
        [
            {
                "selector": "caption",
                "props": "caption-side: top; text-align: left; font-weight: bold; padding: 4px 0;",
            },
            {"selector": "th", "props": "text-align: left; vertical-align: bottom;"},
            {"selector": "td", "props": "text-align: left; vertical-align: top;"},
        ]
    )
    style = style.set_properties(subset=pd.Index(numeric), **{"text-align": "right"})
    return style if index else style.hide(axis="index")


def verify_quotes(quotes: Mapping[str, tuple[float, str]]) -> None:
    """Porównuje liczby wpisane w opisach z policzonymi; każda różnica zatrzymuje notatnik.

    Dzięki temu zmiana danych lub kodu nie zostawi w tekście nieaktualnych liczb.
    """
    wrong = []
    for label, (value, text) in quotes.items():
        actual = theme.number(float(value), len(text.partition(",")[2]))
        if actual != text:
            wrong.append(f"{label}: w tekście {text}, policzone {actual}")
    if wrong:
        raise AssertionError("Opisy nie zgadzają się z wynikami:\n" + "\n".join(wrong))
    print(f"Sprawdzono liczby cytowane w opisach: {len(quotes)}, wszystkie zgodne z wynikami.")
