"""Kontrakt jakości: sprawdzenia zwracają listę naruszeń; etap decyduje, czy przerwać."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import pandas as pd


class PreprocessingError(Exception):
    """Naruszenie kontraktu danych, po którym dalsze etapy nie mają sensu."""


def check_unique(df: pd.DataFrame, keys: Sequence[str], name: str) -> list[str]:
    duplicated = int(df.duplicated(list(keys)).sum())
    return [f"{name}: {duplicated} zduplikowanych kluczy {list(keys)}"] if duplicated else []


def check_utc(df: pd.DataFrame, columns: Sequence[str], name: str) -> list[str]:
    allowed = {"datetime64[ns, UTC]", "datetime64[us, UTC]"}
    bad = [c for c in columns if str(df[c].dtype) not in allowed]
    return [f"{name}: kolumny bez strefy UTC: {bad}"] if bad else []


def check_order(df: pd.DataFrame, columns: Sequence[str], name: str) -> list[str]:
    """Chwile w podanych kolumnach nie mogą maleć (np. początek okna, koniec, dostępność)."""
    late = 0
    for earlier, later in pairwise(columns):
        late += int((df[earlier] > df[later]).sum())
    return [f"{name}: {late} wierszy z odwróconą kolejnością {list(columns)}"] if late else []


def raise_on(violations: Sequence[str]) -> None:
    if violations:
        raise PreprocessingError("; ".join(violations))


def panel_violations(panel: pd.DataFrame) -> dict[str, int]:
    """Niezmienniki panelu: żadna obserwacja nie jest nowsza niż moment decyzji; wiek >= 0."""
    result: dict[str, int] = {}
    for column in panel.columns:
        if column.endswith("_avail"):
            known = panel[column].notna()
            late = panel.loc[known, column] > panel.loc[known, "origin_utc"]
            result[f"{column}>origin"] = int(late.sum())
        elif column.endswith("_age_d"):
            result[f"{column}<0"] = int((panel[column] < 0).sum())
    result["duplicated_currency_date"] = int(panel.duplicated(["currency", "date"]).sum())
    return result
