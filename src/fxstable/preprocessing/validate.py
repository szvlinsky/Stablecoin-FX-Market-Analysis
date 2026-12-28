"""Błąd warstwy silver i niezmienniki czasu panelu."""

from __future__ import annotations

import pandas as pd


class PreprocessingError(Exception):
    """Brak danych albo złamany niezmiennik, po którym dalsze etapy nie mają sensu."""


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
