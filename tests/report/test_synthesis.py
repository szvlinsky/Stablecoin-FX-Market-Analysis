import numpy as np
import pandas as pd
import pytest

from fxstable.report.quote_timing import partial_correlation
from fxstable.report.synthesis import closing, permutation_p


def test_permutation_p_sees_a_shift_but_not_a_single_large_value() -> None:
    rng = np.random.default_rng(0)
    chosen = np.arange(40) < 15
    noise = rng.normal(size=40)
    assert permutation_p(noise + 2 * chosen, chosen, draws=999) < 0.01
    outlier = noise.copy()
    outlier[0] = 1e6  # rangi: jedna waluta z ogromnym zyskiem nie rozstrzyga
    assert permutation_p(outlier, chosen, draws=999) == pytest.approx(
        permutation_p(noise, chosen, draws=999), abs=0.1
    )


def test_permutation_p_is_uniform_without_a_difference() -> None:
    rng = np.random.default_rng(1)
    chosen = np.arange(30) < 12
    found = [permutation_p(rng.normal(size=30), chosen, draws=199, seed=i) for i in range(200)]
    assert np.mean(np.array(found) < 0.1) == pytest.approx(0.1, abs=0.06)


def test_closing_splits_the_change_of_the_premium_between_both_rates() -> None:
    months = pd.date_range("2021-01-01", periods=8, freq="MS")
    official = np.array([0, 0, 0, 0, 5, 9, 12, 20], float)
    premium = np.array([10, 12, 15, 20, 16, 12, 9, 4], float)
    frame = pd.DataFrame(
        {
            "currency": "AAA",
            "month": months,
            "origin": months.year * 12 + months.month,
            "horizon": 3,
            "log_rate": official,
            "premium": premium,
        }
    )
    frame["target"] = frame["log_rate"].shift(-4) - frame["log_rate"].shift(-1)
    both = pd.concat([frame, frame.assign(currency="BBB")]).sample(frac=1, random_state=0)
    found = closing(both).dropna()
    assert found.groupby("currency").size().to_dict() == {"AAA": 4, "BBB": 4}  # bez przecieku
    before = found["left"] - (found["parallel"] - found["target"])
    assert before.tolist() == premium[1:5].tolist() * 2


def test_partial_correlation_removes_the_common_part() -> None:
    rng = np.random.default_rng(0)
    market, noise = pd.Series(rng.normal(size=4000)), rng.normal(size=(2, 4000))
    first, second = market + 0.3 * noise[0], market + 0.3 * noise[1]
    assert first.corr(second) > 0.85
    assert partial_correlation(first, second, market) == pytest.approx(0, abs=0.05)
