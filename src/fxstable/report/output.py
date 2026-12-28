"""Zapis raportu: tabele CSV, rysunki i liczby cytowane w tekście pracy."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from fxstable.viz import tables, theme

Quotes = Mapping[str, tuple[Any, int]]  # opis -> (wartość, miejsca po przecinku)


class Output:
    """Zbiera wyniki sekcji. `numbers.json` trafia do gita, więc widać każdą zmianę liczby."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.numbers: dict[str, dict[str, float | None]] = {}

    def table(
        self, name: str, frame: pd.DataFrame, digits: int | Mapping[str, int] = 2
    ) -> pd.DataFrame:
        tables.save(tables.polish(frame, digits), self.folder / "tables" / f"{name}.csv")
        return frame

    def figure(self, name: str, figure: Figure) -> None:
        theme.save(figure, name, self.folder / "figures")
        plt.close(figure)

    def quote(self, section: str, values: Quotes) -> None:
        """Liczby cytowane w tekście, z taką dokładnością, z jaką podaje je praca."""
        rounded = {
            label: None if pd.isna(value) else round(float(value), digits) + 0.0
            for label, (value, digits) in values.items()
        }
        self.numbers.setdefault(section, {}).update(rounded)

    def save_numbers(self) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / "numbers.json"
        text = json.dumps(self.numbers, indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        return path
