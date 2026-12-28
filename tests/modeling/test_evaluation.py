from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression  # type: ignore[import-untyped]

from fxstable.modeling.evaluation import (
    auroc,
    bootstrap_r2,
    clustered_ols,
    diebold_mariano,
    event_share,
    mae_gain,
    r2_oos,
    recursive_forecast,
    score,
    wild_cluster_p,
)


def make_panel(periods: int = 120, horizon: int = 3, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for currency in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"):
        x = rng.normal(size=periods)
        y = 0.8 * x + rng.normal(scale=0.5, size=periods)
        parts.append(pd.DataFrame({"currency": currency, "origin": range(periods), "x": x, "y": y}))
    panel = pd.concat(parts, ignore_index=True)
    panel["resolved"] = panel["origin"] + horizon
    return panel


def test_r2_oos_is_zero_for_the_benchmark_and_one_for_a_perfect_forecast() -> None:
    y = np.array([1.0, -2.0, 0.5])
    assert r2_oos(y, np.zeros(3), np.zeros(3)) == 0
    assert r2_oos(y, np.zeros(3), y) == 1


def test_recursive_forecast_ignores_everything_after_the_origin() -> None:
    panel = make_panel()
    first = recursive_forecast(panel, "y", ["x"], LinearRegression, start=60, min_train=50)
    changed = panel.copy()
    changed.loc[changed["resolved"] > 80, "y"] += 100  # przyszłość widziana z chwili 80
    second = recursive_forecast(changed, "y", ["x"], LinearRegression, start=60, min_train=50)
    early = panel["origin"].between(60, 80)
    pd.testing.assert_series_equal(first[early], second[early])
    assert not np.allclose(first[panel["origin"] > 90], second[panel["origin"] > 90])


def test_recursive_forecast_waits_for_enough_training_rows() -> None:
    panel = make_panel()
    out = recursive_forecast(panel, "y", ["x"], LinearRegression, start=0, min_train=60)
    assert out[panel["origin"] < 12].isna().all()  # 6 walut * 10 okresów rozstrzygniętych
    assert out[panel["origin"] > 13].notna().all()


def test_diebold_mariano_sign_and_symmetry() -> None:
    panel = make_panel()
    zero = pd.Series(0.0, index=panel.index)
    good = 0.8 * panel["x"]
    forward, p_value = diebold_mariano(panel["y"], zero, good, panel["origin"], horizon=3)
    backward, _ = diebold_mariano(panel["y"], good, zero, panel["origin"], horizon=3)
    assert forward > 3 and p_value < 0.01
    assert backward == pytest.approx(-forward)


def test_bootstrap_interval_contains_the_estimate() -> None:
    panel = make_panel()
    zero = pd.Series(0.0, index=panel.index)
    forecast = 0.8 * panel["x"]
    low, high = bootstrap_r2(panel["y"], zero, forecast, panel["currency"], draws=500)
    assert low < r2_oos(panel["y"], zero, forecast) < high


def test_score_skips_the_interval_when_there_are_too_few_clusters() -> None:
    panel = make_panel()
    panel["zero"], panel["model"] = 0.0, 0.8 * panel["x"]
    one = score(panel[panel["currency"] == "AAA"], "y", "zero", "model", horizon=3)
    assert np.isnan(one["ci_low"]) and one["r2_oos"] > 0


def test_event_share_and_auroc_have_sensible_limits() -> None:
    panel = make_panel()
    event = (panel["y"] > 1).astype(float)
    share = event_share(event, panel["currency"], draws=300)
    assert share["ci_low"] < share["share"] < share["ci_high"]
    assert share["share"] == pytest.approx(100 * event.mean())
    assert auroc(event, panel["y"], panel["currency"], draws=50)["auroc"] == 1
    noise = pd.Series(np.random.default_rng(9).normal(size=len(panel)), index=panel.index)
    area = auroc(event, noise, panel["currency"], draws=200)
    assert area["ci_low"] < 0.5 < area["ci_high"]


def test_clustered_ols_recovers_the_slope_and_fixed_effects_remove_levels() -> None:
    panel = make_panel()
    level = panel["currency"].map({"AAA": 0, "BBB": 5, "CCC": 9, "DDD": -4, "EEE": 2, "FFF": 7})
    shifted = panel.assign(y=panel["y"] + 3 * level, x=panel["x"] + level)
    pooled = clustered_ols(shifted, "y", ["x"], "currency")
    fixed = clustered_ols(shifted, "y", ["x"], "currency", within=True)
    assert fixed["beta"].iloc[0] == pytest.approx(0.8, abs=0.05)
    assert pooled["beta"].iloc[0] > 2  # bez efektów stałych: różnice między krajami
    assert fixed["clusters"].iloc[0] == 6 and fixed["p"].iloc[0] < 0.001


def test_clustered_errors_with_single_rows_match_the_white_formula() -> None:
    panel = make_panel().assign(row=range(720))
    x = (panel["x"] - panel["x"].mean()).to_numpy()
    y = (panel["y"] - panel["y"].mean()).to_numpy()
    beta = (x @ y) / (x @ x)
    white = np.sqrt(np.sum(x**2 * (y - beta * x) ** 2) * 720 / 719) / (x @ x)
    assert clustered_ols(panel, "y", ["x"], "row")["se"].iloc[0] == pytest.approx(white)


def test_mae_gain_gives_a_large_miss_no_extra_weight() -> None:
    actual, forecast = np.array([1.0, 1.0, 100.0]), np.array([1.0, 1.0, 50.0])
    assert mae_gain(actual, 0 * actual, forecast) == pytest.approx(52 / 102)
    assert mae_gain(actual, 0 * actual, 0 * actual) == 0


def _clusters(slope: float, seed: int, dominant: float = 1.0) -> pd.DataFrame:
    """20 klastrów po 40 obserwacji; `dominant` mnoży wielkość x w pierwszym klastrze."""
    rng = np.random.default_rng(seed)
    code = np.repeat(np.arange(20), 40)
    x = rng.normal(size=800) * np.where(code == 0, dominant, 1)
    noise = rng.normal(size=800) + rng.normal(size=20)[code] * x  # związek inny w każdym klastrze
    return pd.DataFrame({"y": slope * x + noise, "x": x, "z": rng.normal(size=800), "c": code})


def test_wild_cluster_p_finds_an_effect_and_agrees_with_clustered_errors() -> None:
    strong = _clusters(2.0, seed=1)
    assert wild_cluster_p(strong, "y", ["x", "z"], "c", draws=999) < 0.01
    weak = _clusters(0.3, seed=4)
    usual = clustered_ols(weak, "y", ["x", "z"], "c", within=True).loc["x", "p"]
    assert wild_cluster_p(weak, "y", ["x", "z"], "c") == pytest.approx(usual, abs=0.05)


def test_wild_cluster_p_is_not_fooled_by_one_dominant_cluster() -> None:
    """Bez efektu, z jednym dominującym klastrem: zwykłe błędy odrzucają zbyt często."""
    usual, wild = [], []
    for seed in range(60):
        frame = _clusters(0.0, seed, dominant=8.0)
        usual.append(clustered_ols(frame, "y", ["x"], "c", within=True).loc["x", "p"])
        wild.append(wild_cluster_p(frame, "y", ["x"], "c", draws=199, seed=seed))
    assert np.mean(np.array(usual) < 0.05) > 0.3
    assert np.mean(np.array(wild) < 0.05) < 0.5 * np.mean(np.array(usual) < 0.05)
