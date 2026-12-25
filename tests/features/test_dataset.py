import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fxstable.config import Settings
from fxstable.features.dataset import FeaturePaths, build_dataset, needed_groups, run_features
from fxstable.features.registry import FeatureError
from fxstable.features.settings import FeaturesConfig

START = pd.Timestamp("2025-12-01")


def test_dataset_has_features_targets_and_only_rows_from_the_sample_start(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    data, dictionary, infinite = build_dataset(make_panel(), config, START)
    assert set(data["currency"]) == {"ARS", "TRY"}
    assert data["date"].min() >= START
    assert {"y1", "y5", "v5", "end1", "end5", "has_stablecoin", "lvl"} <= set(data.columns)
    assert "v1" not in data.columns
    assert set(dictionary["cecha"]) <= set(data.columns)
    assert infinite == 0
    assert not data.duplicated(["currency", "date"]).any()


def test_features_are_computed_on_full_history_not_restarted_at_the_sample_start(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    data, _, _ = build_dataset(make_panel(), config, START)
    first = data[data["currency"] == "TRY"].iloc[0]
    assert not np.isnan(
        first["base_vol_long"]
    )  # okno 10 jest wypełnione dzięki historii przed startem


def test_dictionary_marks_membership_in_feature_sets(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    _, dictionary, _ = build_dataset(make_panel(), config, START)
    by_group = dictionary.groupby("grupa")[["w_model_a", "w_model_b"]].first()
    assert list(by_group.loc["base"]) == [True, True]
    assert list(by_group.loc["premium"]) == [False, True]
    assert dictionary["opis"].ne("").all()


def test_missing_source_columns_fail_loudly_with_a_hint(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    panel = make_panel().drop(columns=["fear_greed_index"])
    with pytest.raises(FeatureError, match="sentiment.*fear_greed_index"):
        build_dataset(panel, config, START)


def test_target_level_follows_target_series(
    make_panel: Callable[..., pd.DataFrame], make_config: Callable[..., FeaturesConfig]
) -> None:
    panel = make_panel()
    parallel, _, _ = build_dataset(panel, make_config(target_series={"ARS": "parallel"}), START)
    official, _, _ = build_dataset(panel, make_config(), START)
    ars = parallel[parallel["currency"] == "ARS"].iloc[-1]
    assert ars["lvl"] == pytest.approx(
        panel[panel["currency"] == "ARS"]["bluelytics_blue"].iloc[-1]
    )
    assert official[official["currency"] == "ARS"]["lvl"].iloc[-1] == pytest.approx(
        panel[panel["currency"] == "ARS"]["fx"].iloc[-1]
    )
    with pytest.raises(FeatureError, match="kursu równoległego"):
        build_dataset(panel, make_config(target_series={"TRY": "parallel"}), START)


def test_only_groups_used_by_some_set_are_computed(
    make_config: Callable[..., FeaturesConfig],
) -> None:
    cfg = make_config(groups={"model_a": ["base"], "model_b": ["model_a", "premium"]})
    assert [spec.name for spec in needed_groups(cfg)] == ["base", "premium"]


def test_run_features_writes_dataset_dictionary_and_report(
    tmp_path: Path, make_panel: Callable[..., pd.DataFrame], make_settings: Callable[..., Settings]
) -> None:
    settings = make_settings()
    paths = FeaturePaths(tmp_path / "silver", tmp_path / "gold", tmp_path / "reports")
    paths.processed_dir.mkdir()
    make_panel(("TRY",)).to_parquet(paths.panel, index=False)
    report = run_features(settings, paths)
    dataset = pd.read_parquet(paths.dataset)
    assert dataset["date"].min() >= pd.Timestamp(settings.sample.start)
    # końce linii LF, bo skrót pliku w dvc.lock ma być ten sam na Windows i Linux
    assert b"\r" not in paths.dictionary.read_bytes()
    assert b"\r" not in (paths.reports_dir / "features.json").read_bytes()
    stored = json.loads((paths.reports_dir / "features.json").read_text("utf-8"))
    assert stored["features_fingerprint"] == settings.features.fingerprint()
    assert report["rows"] == {"TRY": len(dataset)}
    assert report["rows_with_target"]["y5"]["TRY"] < len(
        dataset
    )  # ostatnie wiersze bez przyszłości


def test_run_features_asks_for_silver_when_the_panel_is_missing(
    tmp_path: Path, make_settings: Callable[..., Settings]
) -> None:
    paths = FeaturePaths(tmp_path / "silver", tmp_path / "gold", tmp_path / "reports")
    with pytest.raises(FeatureError, match="preprocess all"):
        run_features(make_settings(), paths)
