import numpy as np
import pytest

from fxstable.report.synthesis import permutation_p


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
