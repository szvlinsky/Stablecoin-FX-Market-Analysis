from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import Ridge  # type: ignore[import-untyped]

from fxstable.modeling.evaluation import Regressor
from fxstable.modeling.tuning import tuned_forecast, tuned_forecasts


def make_panel(periods: int = 90, horizon: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    parts = []
    for currency in ("AAA", "BBB", "CCC", "DDD"):
        x = rng.normal(size=periods)
        y = 0.5 * x + rng.normal(size=periods)
        frame = {"currency": currency, "origin": range(periods), "x": x, "target": y}
        parts.append(pd.DataFrame(frame))
    panel = pd.concat(parts, ignore_index=True)
    panel["resolved"] = panel["origin"] + horizon
    return panel


def ridge(trial: optuna.Trial) -> Regressor:
    model: Regressor = Ridge(alpha=trial.suggest_float("alpha", 0.1, 1e4, log=True))
    return model


SETUP: dict[str, Any] = {
    "columns": ["x"],
    "make_model": ridge,
    "blocks": [(60, 75), (75, 90)],
    "validation_start": 20,
    "validation_window": 40,
    "trials": 5,
    "min_train": 40,
}


def run(panel: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    return tuned_forecast(panel, **SETUP)


def test_parameters_for_a_block_ignore_everything_after_its_start() -> None:
    panel = make_panel()
    changed = panel.copy()
    changed.loc[changed["resolved"] > 60, "target"] *= -50
    (first, chosen), (second, other) = run(panel), run(changed)
    assert chosen.loc[0, "alpha"] == other.loc[0, "alpha"]
    assert chosen.loc[0, "validation_loss"] == other.loc[0, "validation_loss"]
    same = panel["origin"] == 60
    pd.testing.assert_series_equal(first[same], second[same])


def test_forecasts_cover_exactly_the_test_blocks() -> None:
    panel = make_panel()
    forecast, chosen = run(panel)
    pd.testing.assert_series_equal(forecast.notna(), panel["origin"] >= 60, check_names=False)
    assert chosen["begin"].tolist() == [60, 75]


def test_parallel_run_equals_the_sequential_one() -> None:
    panels = {"first": make_panel(), "second": make_panel(horizon=5)}
    together = tuned_forecasts({key: {"panel": p, **SETUP} for key, p in panels.items()}, workers=2)
    for key, panel in panels.items():
        forecast, chosen = run(panel)
        pd.testing.assert_series_equal(together[key][0], forecast)
        pd.testing.assert_frame_equal(together[key][1], chosen)


def test_fixed_parameters_skip_the_search_but_keep_blocks_and_refits() -> None:
    panel = make_panel()
    one_block = SETUP | {"blocks": [(60, 90)]}
    tuned, chosen = tuned_forecast(panel, **one_block)
    fixed = {"alpha": chosen.loc[0, "alpha"]}
    forecast, history = tuned_forecast(panel, **one_block, fixed=fixed)
    pd.testing.assert_series_equal(forecast, tuned)
    assert history["validation_loss"].isna().all()
