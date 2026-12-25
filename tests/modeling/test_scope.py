from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fxstable.config import CurrencyRules, Split
from fxstable.features.dataset import build_dataset
from fxstable.features.settings import FeaturesConfig
from fxstable.modeling.data import FeatureSet
from fxstable.modeling.scope import scope_diagnostics, scope_violations

SPLIT = Split(initial_train_end=date(2026, 1, 9), oos_start=date(2026, 1, 20))
RULES = CurrencyRules(apply_to=["pooled"], min_train_rows=15, min_ar1=-0.15, min_vr5=0.8)


@pytest.fixture
def featureset(make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig) -> FeatureSet:
    panel = make_panel(n=200, end="2026-02-20")
    noisy = panel["currency"] == "TRY"
    # szum notowań: naprzemienne odchylenia kursu dają ujemną autokorelację zwrotów
    sign = np.where(np.arange(noisy.sum()) % 2 == 0, 1.02, 0.98)
    panel.loc[noisy, "fx"] = panel.loc[noisy, "fx"].to_numpy() * sign
    data, dictionary, _ = build_dataset(panel, config, pd.Timestamp("2025-06-02"))
    return FeatureSet(data, dictionary, SPLIT)


def test_noisy_currency_fails_the_noise_criteria_and_clean_one_passes(
    featureset: FeatureSet,
) -> None:
    diag = scope_diagnostics(featureset, RULES)
    assert diag["eligible"].astype(bool)["ARS"] and not diag["ok_noise"].astype(bool)["TRY"]
    assert diag["ar1"].astype(float)["TRY"] < -0.3
    assert (diag["train_rows"] >= RULES.min_train_rows).all()


def test_history_criterion_uses_the_common_sample(featureset: FeatureSet) -> None:
    strict = CurrencyRules(apply_to=["pooled"], min_train_rows=10_000, min_ar1=-1, min_vr5=0.01)
    assert not scope_diagnostics(featureset, strict)["eligible"].any()


def test_violations_list_only_ineligible_currencies_in_checked_scopes(
    featureset: FeatureSet,
) -> None:
    diag = scope_diagnostics(featureset, RULES)
    scopes = {"pooled": ["ARS", "TRY"], "extended": ["ARS", "TRY", "XXX"]}
    assert scope_violations(diag, scopes, ["pooled"]) == {"pooled": ["TRY"]}
    assert scope_violations(diag, scopes, ["extended"]) == {"extended": ["TRY", "XXX"]}
    assert scope_violations(diag, {"pooled": ["ARS"]}, ["pooled"]) == {}
