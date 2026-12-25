import pandas as pd
import pytest

from fxstable.features.registry import FeatureError, feature_group, registered, resolve

GROUPS = {
    "model_a": ["base", "risk"],
    "model_b": ["model_a", "premium", "risk"],
}


def test_resolve_expands_nested_sets_in_order_without_duplicates() -> None:
    assert resolve(GROUPS, "model_a") == ["base", "risk"]
    assert resolve(GROUPS, "model_b") == ["base", "risk", "premium"]


def test_resolve_rejects_unknown_groups_and_cycles() -> None:
    with pytest.raises(FeatureError, match="nieznana grupa"):
        resolve({"x": ["nope"]}, "x")
    with pytest.raises(FeatureError, match="cykl"):
        resolve({"a": ["b"], "b": ["a"]}, "a")


def test_registry_exposes_descriptions_and_requirements() -> None:
    known = registered()
    assert {"base", "premium", "parallel", "crypto_range", "cross_venue"} <= set(known)
    assert known["premium"].requires == ("cr_lc_close", "cr_usd_close", "fx")
    assert known["premium"].description.startswith("Premia stablecoina")


def test_a_group_name_can_be_registered_only_once() -> None:
    registered()

    def duplicate(p: pd.DataFrame, cfg: object) -> pd.DataFrame:
        return p

    with pytest.raises(FeatureError, match="już zarejestrowana"):
        feature_group("base")(duplicate)
