"""Wartości SHAP modeli XGBoost odtworzonych z parametrów zapisanych przez `evaluate`."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from optuna.trial import FixedTrial

from fxstable.modeling.models import boosting, shap_values

WHOLE = ("n_estimators", "max_depth")
PARAMETERS = (*WHOLE, "learning_rate", "min_child_weight", "reg_lambda", "colsample_bytree")


def mean_abs_shap(panel: pd.DataFrame, columns: Sequence[str], blocks: pd.DataFrame) -> pd.Series:
    """Średnia |SHAP| każdej cechy; model bloku uczy się na wynikach znanych na jego początku."""
    names, edges = list(columns), [*blocks["begin"].astype(int), np.inf]
    pieces = []
    for position, row in enumerate(blocks.to_dict("records")):
        begin, end = edges[position], edges[position + 1]
        train = panel[panel["resolved"] <= begin]
        test = panel[(panel["origin"] >= begin) & (panel["origin"] < end)]
        chosen = {name: int(row[name]) if name in WHOLE else row[name] for name in PARAMETERS}
        model = boosting(FixedTrial(chosen)).fit(train[names], train["target"])
        pieces.append(shap_values(model, test[names]))
    return pd.concat(pieces)[names].abs().mean()
