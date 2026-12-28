from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from fxstable.config import Settings
from fxstable.features.settings import FeaturesConfig


def test_lookback_covers_the_longest_window_and_lag(
    make_config: Callable[..., FeaturesConfig],
) -> None:
    assert make_config().lookback_rows == 11
    assert make_config(lags=[1, 20]).lookback_rows == 21


def test_currencies_are_the_ordered_union_of_scopes(
    make_config: Callable[..., FeaturesConfig],
) -> None:
    cfg = make_config(
        scopes={"a": {"currencies": ["TRY", "ARS"]}, "b": {"currencies": ["ARS", "BRL"]}}
    )
    assert cfg.currencies == ["TRY", "ARS", "BRL"]


@pytest.mark.parametrize(
    "override",
    [
        {"windows": {"short": 10, "medium": 5, "long": 63}},
        {"horizons": [1, 1]},
        {"horizons": [0, 5]},
        {"vol_horizons": [3]},  # spoza horizons
        {"vol_horizons": [1]},  # h=1: pojedynczy |zwrot|
        {"groups": {"model_a": ["base"]}},  # brak model_b
        {"groups": {"model_a": ["base", "nope"], "model_b": ["model_a"]}},
        {"groups": {"model_a": ["model_b"], "model_b": ["model_a"]}},  # cykl
        {"groups": {"model_a": ["base", "premium"], "model_b": ["base"]}},  # A nie zawiera się w B
        {"oops": 1},
    ],
)
def test_invalid_features_config_is_rejected(
    make_config: Callable[..., FeaturesConfig], override: dict[str, Any]
) -> None:
    with pytest.raises((ValidationError, ValueError)):
        make_config(**override)


def test_fingerprint_changes_with_the_configuration(
    make_config: Callable[..., FeaturesConfig],
) -> None:
    assert make_config().fingerprint() == make_config().fingerprint()
    assert make_config(lags=[1, 2]).fingerprint() != make_config().fingerprint()


def test_features_must_match_preprocess_currencies(make_settings: Callable[..., Settings]) -> None:
    assert isinstance(make_settings().features, FeaturesConfig)
    with pytest.raises(ValidationError, match="spoza preprocess.currencies"):
        make_settings(features={"scopes": {"pooled": {"currencies": ["XXX"]}}})
    with pytest.raises(ValidationError, match="target_series"):
        make_settings(features={"target_series": {"XXX": "parallel"}})
