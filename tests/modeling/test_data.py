from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fxstable.config import Split
from fxstable.features.dataset import build_dataset
from fxstable.features.registry import FeatureError
from fxstable.features.settings import FeaturesConfig
from fxstable.modeling.data import FEATURE_NAME, FeatureSet, load_featureset

START = pd.Timestamp("2025-11-03")
SPLIT = Split(initial_train_end=date(2025, 12, 12), oos_start=date(2026, 1, 12))
OOS = pd.Timestamp(SPLIT.oos_start)


@pytest.fixture
def featureset(make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig) -> FeatureSet:
    data, dictionary, _ = build_dataset(make_panel(), config, START)
    return FeatureSet(data, dictionary, SPLIT)


def test_columns_and_groups_follow_the_dictionary(featureset: FeatureSet) -> None:
    a, b = featureset.columns("model_a"), featureset.columns("model_b")
    assert a and set(a) < set(b)
    assert featureset.group_of()["prem_dev"] == "premium"
    assert all(FEATURE_NAME.match(name) for name in b)
    with pytest.raises(FeatureError, match="nieznany zestaw"):
        featureset.columns("model_z")


def test_roundtrip_from_disk_checks_names(
    featureset: FeatureSet, tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("features")
    featureset.frame.to_parquet(out / "dataset.parquet", index=False)
    featureset.dictionary.to_csv(out / "dictionary.csv", index=False)
    loaded = load_featureset(out, SPLIT)
    assert loaded.columns("model_b") == featureset.columns("model_b")
    bad = featureset.dictionary.assign(cecha=lambda d: d["cecha"].str.replace("_", " ", n=1))
    bad.to_csv(out / "dictionary.csv", index=False)
    with pytest.raises(FeatureError, match="LightGBM"):
        load_featureset(out, SPLIT)


def test_task_frame_drops_purged_rows_and_unknown_targets(featureset: FeatureSet) -> None:
    task = featureset.task_frame(5)
    assert task["target"].notna().all()
    assert featureset.frame.loc[task.index, "has_stablecoin"].all()  # próba wspólna
    assert set(task["split"]) == {"dev", "oos"}
    dev, oos = task[task["split"] == "dev"], task[task["split"] == "oos"]
    assert (dev["t_end"] < OOS).all() and (dev["date"] < OOS).all()
    assert (oos["date"] >= OOS).all()
    # wiersze z początkiem przed OOS i celem po OOS zostały odrzucone (purge)
    f = featureset.frame
    crossing = f[(f["date"] < OOS) & (f["end5"] >= OOS) & f["has_stablecoin"] & f["y5"].notna()]
    assert len(crossing) > 0 and not task.index.isin(crossing.index).any()


def test_task_frame_gives_integer_moments_for_the_recursive_forecast(
    featureset: FeatureSet,
) -> None:
    task = featureset.task_frame(5)
    row = task.iloc[0]
    assert task["origin"].dtype == task["resolved"].dtype == np.dtype(int)
    assert row["origin"] == row["date"].toordinal() and row["resolved"] == row["t_end"].toordinal()
    assert (task["resolved"] - task["origin"] >= 5).all()  # 5 dni roboczych to co najmniej 5 dni


def test_target_kinds(featureset: FeatureSet) -> None:
    clf = featureset.task_frame(5, kind="classification")
    assert set(clf["target"].unique()) <= {0.0, 1.0}
    ret = featureset.task_frame(5)
    both = ret.join(clf["target"].rename("target_clf"), how="inner")
    assert ((both["target"] > 0).astype(float) == both["target_clf"]).all()
    with pytest.raises(FeatureError, match="brak celu"):
        featureset.task_frame(3)  # horyzont spoza `horizons`


def test_coverage_counts_rows_per_currency_and_period(featureset: FeatureSet) -> None:
    cover = featureset.coverage(5)
    assert list(cover.columns) == ["train", "test", "oos"]
    assert cover.to_numpy().sum() == len(featureset.task_frame(5))
    assert (cover["oos"] > 0).all()
