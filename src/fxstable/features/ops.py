"""Małe operacje na seriach wspólne dla cech i celów."""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_log(series: pd.Series) -> pd.Series:
    """Logarytm naturalny; wartości niedodatnie dają NaN (zamiast -inf lub błędu)."""
    return pd.Series(np.log(series.where(series > 0)), index=series.index)
