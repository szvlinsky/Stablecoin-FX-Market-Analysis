"""Modele porównywane w pracy i zakresy, w których szuka parametrów Optuna.

Jedna definicja dla wszystkich notatników: panel 59 walut, panel dzienny i Argentyna używają tych
samych modeli, więc różnice wyników pochodzą z danych, a nie z ustawień.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import LinearRegression, Ridge  # type: ignore[import-untyped]
from sklearn.pipeline import make_pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]


def linear() -> Any:
    """OLS bez parametrów do strojenia: punkt odniesienia dla modeli złożonych."""
    return make_pipeline(SimpleImputer(strategy="median"), LinearRegression())


def ridge(trial: optuna.trial.BaseTrial) -> Any:
    """Regresja grzbietowa: Optuna stroi siłę kary."""
    alpha = trial.suggest_float("alpha", 1.0, 1e6, log=True)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def boosting(trial: optuna.trial.BaseTrial) -> xgb.XGBRegressor:
    """Drzewa wzmacniane gradientowo (XGBoost).

    Płytkie drzewa i szeroki zakres kary, bo próby są małe, a sygnał słaby. Jeden wątek i stałe
    ziarno dają ten sam wynik na każdym komputerze; równoległość jest poziom wyżej, w `tuning`.
    """
    return xgb.XGBRegressor(
        n_estimators=trial.suggest_int("n_estimators", 30, 300),
        max_depth=trial.suggest_int("max_depth", 1, 5),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        min_child_weight=trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 0.01, 1000.0, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        subsample=0.8,
        tree_method="hist",
        random_state=0,
        n_jobs=1,
    )


SPACES: dict[str, Callable[[Any], Any]] = {"XGBoost": boosting, "Ridge": ridge}


def shap_values(model: xgb.XGBRegressor, rows: pd.DataFrame) -> pd.DataFrame:
    """Wkład każdej cechy w prognozę (TreeSHAP wbudowany w XGBoost).

    Suma wkładów w wierszu i kolumny `stała` równa się prognozie modelu.
    """
    parts = model.get_booster().predict(xgb.DMatrix(rows), pred_contribs=True)
    return pd.DataFrame(np.asarray(parts), index=rows.index, columns=[*rows.columns, "stała"])
