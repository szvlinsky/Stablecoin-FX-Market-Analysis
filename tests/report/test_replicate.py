import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from fxstable.config import Settings
from fxstable.modeling.experiments import KEYS
from fxstable.report.replicate import MEASURES, compare_metrics, compare_numbers, extended

MakeSettings = Callable[..., Settings]
FROZEN = {"sample": {"raw_asof": "2026-01-31T12:00:00Z"}}


def test_only_the_end_of_the_sample_moves(make_settings: MakeSettings) -> None:
    thesis = make_settings(**FROZEN, split={"prospective_start": "2026-01-31"})
    longer = extended(thesis, date(2026, 4, 30))
    assert longer.sample.end == date(2026, 4, 30)
    assert longer.sample.raw_asof is None and longer.split.prospective_start is None
    changed = {"sample", "split"}
    assert longer.model_dump(exclude=changed) == thesis.model_dump(exclude=changed)
    assert longer.split.oos_start == thesis.split.oos_start
    assert thesis.sample.raw_asof is not None  # ustawienia pracy bez zmian


def test_replication_needs_days_after_the_thesis(make_settings: MakeSettings) -> None:
    with pytest.raises(ValueError, match="po 2026-01-30"):
        extended(make_settings(), date(2026, 1, 30))


def _metrics(r2: float, group: str = "all") -> pd.DataFrame:
    row = dict.fromkeys(KEYS, group) | dict.fromkeys(MEASURES, r2)
    return pd.DataFrame([row])


def test_metrics_stand_side_by_side_and_missing_days_stay_empty() -> None:
    table = compare_metrics(_metrics(0.2), _metrics(0.1), _metrics(0.0).iloc[:0])
    assert table[["r2_b_thesis", "r2_b_longer"]].to_numpy().tolist() == [[0.2, 0.1]]
    assert table["r2_b_recent"].isna().all()


def test_changed_numbers_are_marked(tmp_path: Path) -> None:
    paths = tmp_path / "a.json", tmp_path / "b.json"
    paths[0].write_text(json.dumps({"s": {"x": 1.0, "y": 2.0, "z": None}}), encoding="utf-8")
    paths[1].write_text(json.dumps({"s": {"x": 1.0, "y": 3.0, "z": None}}), encoding="utf-8")
    table = compare_numbers(*paths).set_index("label")
    assert table["changed"].to_dict() == {"x": False, "y": True, "z": False}
