"""Kontrakt tabeli Parquet: kolumny z typami, klucz i kolejność chwil. Sprawdza go każdy zapis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import pandas as pd

_CASTS: dict[str, Any] = {"float": "float64", "int": "int64", "bool": "bool"}
_UTC_TYPES = frozenset({"datetime64[ns, UTC]", "datetime64[us, UTC]"})


class ContractError(ValueError):
    """Tabela łamie swój kontrakt, więc dalsze etapy nie mają sensu."""


def check_unique(df: pd.DataFrame, keys: Sequence[str], name: str) -> list[str]:
    duplicated = int(df.duplicated(list(keys)).sum())
    return [f"{name}: {duplicated} zduplikowanych kluczy {list(keys)}"] if duplicated else []


def check_utc(df: pd.DataFrame, columns: Sequence[str], name: str) -> list[str]:
    bad = [c for c in columns if str(df[c].dtype) not in _UTC_TYPES]
    return [f"{name}: kolumny bez strefy UTC: {bad}"] if bad else []


def check_order(df: pd.DataFrame, columns: Sequence[str], name: str) -> list[str]:
    """Chwile w podanych kolumnach nie mogą maleć (np. początek okna, koniec, dostępność)."""
    late = sum(int((df[earlier] > df[later]).sum()) for earlier, later in pairwise(columns))
    return [f"{name}: {late} wierszy z odwróconą kolejnością {list(columns)}"] if late else []


@dataclass(frozen=True)
class Table:
    name: str
    key: tuple[str, ...]
    # Kolumna -> typ: str, float, int, bool albo any (bez rzutowania: czas, wartości nullable).
    # Puste, gdy kolumny zależą od konfiguracji (panel, gold).
    columns: Mapping[str, str] = field(default_factory=dict, hash=False)
    moments: tuple[str, ...] = ()  # kolumny czasu w kolejności, w jakiej muszą następować

    def conform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Wymusza kolumny, ich kolejność i typy; brak kolumny to błąd."""
        missing = [column for column in self.columns if column not in frame.columns]
        if missing:
            raise ContractError(f"{self.name}: brak kolumn {missing}")
        out = frame[list(self.columns)].copy()
        for column, kind in self.columns.items():
            if kind in _CASTS:
                out[column] = out[column].astype(_CASTS[kind])
        return out.reset_index(drop=True)

    def empty(self) -> pd.DataFrame:
        return self.conform(pd.DataFrame(columns=list(self.columns)))

    def violations(self, frame: pd.DataFrame) -> list[str]:
        found: list[str] = []
        if self.columns and list(frame.columns) != list(self.columns):
            found.append(f"{self.name}: kolumny niezgodne z kontraktem")
        found += check_unique(frame, self.key, self.name)
        if not frame.empty:
            stamps = [str(column) for column in frame if str(column).endswith("_utc")]
            found += check_utc(frame, stamps, self.name)
            found += check_order(frame, self.moments, self.name)
        return found

    def write(self, frame: pd.DataFrame, path: Path) -> None:
        found = self.violations(frame)
        if found:
            raise ContractError("; ".join(found))
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
