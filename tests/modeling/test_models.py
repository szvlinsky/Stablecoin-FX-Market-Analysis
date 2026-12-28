from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
import pytest

from fxstable.modeling.models import SPACES, boosting, shap_values


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(1)
    rows = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    return rows, 2 * rows["a"] + rng.normal(size=300)


@pytest.mark.parametrize("name", list(SPACES))
def test_models_give_the_same_forecast_every_time(
    name: str, data: tuple[pd.DataFrame, pd.Series]
) -> None:
    rows, target = data
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=2))
    trial = study.ask()
    SPACES[name](trial)
    chosen = optuna.trial.FixedTrial(trial.params)
    first, second = (SPACES[name](chosen).fit(rows, target).predict(rows) for _ in range(2))
    np.testing.assert_array_equal(first, second)


def test_shap_values_add_up_to_the_forecast(data: tuple[pd.DataFrame, pd.Series]) -> None:
    rows, target = data
    params = {
        "n_estimators": 60,
        "max_depth": 2,
        "learning_rate": 0.1,
        "min_child_weight": 1.0,
        "reg_lambda": 1.0,
        "colsample_bytree": 1.0,
    }
    model = boosting(optuna.trial.FixedTrial(params)).fit(rows, target)
    parts = shap_values(model, rows)
    np.testing.assert_allclose(parts.sum(axis=1), model.predict(rows), atol=1e-4)
    assert parts[["a", "b", "c"]].abs().mean().idxmax() == "a"
