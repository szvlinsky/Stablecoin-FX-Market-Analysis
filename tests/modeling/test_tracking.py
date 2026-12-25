import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from fxstable.config import Settings
from fxstable.modeling.experiments import KEYS, Evaluation
from fxstable.modeling.tracking import (
    MEASURES,
    TrackingError,
    flatten,
    log_evaluation,
    provenance,
    run_metrics,
)


def make_result() -> Evaluation:
    names = dict(zip(KEYS, ("barometer", "official_rate", 3, "closed", "OLS"), strict=True))
    row = names | dict.fromkeys(MEASURES, 0.5) | {"p_dm_b_vs_a": float("nan")}
    return Evaluation(pd.DataFrame(), pd.DataFrame([row]), pd.DataFrame(), optuna=True)


def test_nested_settings_become_flat_parameters() -> None:
    assert flatten({"a": 1, "b": {"c": {"d": 2}}}) == {"a": 1, "b.c.d": 2}


def test_missing_measures_are_not_logged() -> None:
    logged = run_metrics(make_result().metrics)
    assert logged["official_rate.h3.closed.r2_b"] == 0.5
    assert not any("p_dm_b_vs_a" in name for name in logged)


def test_provenance_identifies_the_data(tmp_path: Path) -> None:
    before = provenance(tmp_path)["dvc_lock_sha256"]
    (tmp_path / "dvc.lock").write_text("stages: {}")
    assert before == "brak" != provenance(tmp_path)["dvc_lock_sha256"]


def test_without_mlflow_the_error_says_what_to_install(
    make_settings: Callable[..., Settings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(TrackingError, match="uv sync --group tracking"):
        log_evaluation(make_result(), make_settings(), store=tmp_path / "log.db")


def test_run_is_stored_in_the_local_database(
    make_settings: Callable[..., Settings], tmp_path: Path
) -> None:
    pytest.importorskip("mlflow")
    store = tmp_path / "log.db"
    assert log_evaluation(make_result(), make_settings(), store=store) == 1
    with sqlite3.connect(store) as base:
        tags = dict(base.execute("select key, value from tags").fetchall())
        metrics = dict(base.execute("select key, value from metrics").fetchall())
    assert tags["optuna"] == "true" and tags["git_commit"]
    assert metrics["official_rate.h3.closed.r2_b"] == 0.5
