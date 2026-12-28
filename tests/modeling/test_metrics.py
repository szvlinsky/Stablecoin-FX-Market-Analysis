import math

import numpy as np
import pandas as pd
import pytest

from fxstable.modeling.metrics import clark_west, holm, newey_west_t, rmse, rmse_vs_rw


def test_rmse_vs_rw_is_one_for_the_zero_forecast_and_below_one_for_a_better_one() -> None:
    y = np.array([1.0, -2.0, 3.0])
    assert rmse_vs_rw(y, np.zeros(3)) == pytest.approx(1.0)
    assert rmse_vs_rw(y, 0.5 * y) == pytest.approx(0.5)
    assert rmse(y, y) == 0.0


def test_newey_west_matches_the_plain_t_statistic_at_lag_zero() -> None:
    x = np.random.default_rng(0).normal(0.3, 1.0, 200)
    plain = x.mean() / (x.std(ddof=0) / math.sqrt(len(x)))
    assert newey_west_t(x, 0) == pytest.approx(plain)
    assert math.isnan(newey_west_t(np.ones(5), 2))  # zerowa wariancja


def test_clark_west_detects_real_signal_but_not_noise() -> None:
    rng = np.random.default_rng(1)
    n = 600
    dates = pd.Series(np.repeat(np.arange(n // 3), 3))
    signal = pd.Series(rng.normal(size=n))
    y = 0.5 * signal + pd.Series(rng.normal(size=n))
    zero = pd.Series(np.zeros(n))
    t, p = clark_west(y, zero, 0.5 * signal, dates, horizon=1)
    assert t > 3 and p < 0.01
    t, p = clark_west(y, zero, pd.Series(rng.normal(scale=0.5, size=n)), dates, horizon=1)
    assert p > 0.05


def test_holm_multiplies_ordered_p_values_and_never_lets_them_decrease() -> None:
    adjusted = holm(pd.Series([0.04, 0.01, 0.03, 0.9], index=["a", "b", "c", "d"]))
    # 0,01*4 = 0,04; 0,03*3 = 0,09; 0,04*2 = 0,08, ale nie mniej niż poprzednie 0,09; 0,9*1
    assert adjusted.to_dict() == pytest.approx({"b": 0.04, "c": 0.09, "a": 0.09, "d": 0.9})
    assert holm(pd.Series([0.6, 0.7])).tolist() == [1.0, 1.0]
