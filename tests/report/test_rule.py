import numpy as np
import pandas as pd

from fxstable.report.rule import beats_both


def panel(b_noise: float, a_noise: float) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    y = rng.normal(size=400)
    return pd.DataFrame(
        {
            "target": y,
            "origin": np.arange(400),
            "a": 0.3 * y + a_noise * rng.normal(size=400),
            "b": 0.6 * y + b_noise * rng.normal(size=400),
        }
    )


def test_model_must_beat_the_random_walk_and_model_a() -> None:
    better = beats_both(panel(0.1, 0.1), "a", "b", horizon=1)
    assert better["r2_b"] > better["r2_a"] > 0
    assert better["p_dm"] < 0.01 and better["p_cw"] < 0.01


def test_beating_only_a_bad_model_a_is_not_enough() -> None:
    noisy = panel(0.0, 3.0).assign(b=lambda t: 3 * t["target"])  # lepszy od A, gorszy od zera
    found = beats_both(noisy, "a", "b", horizon=1)
    assert 0 > found["r2_b"] > found["r2_a"]
    assert found["p_dm"] == 1.0
