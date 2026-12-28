"""Spójność dvc.yaml z params.yaml i kodem (literówka w ścieżce parametru psuje potok po cichu)."""

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from fxstable.config import DEFAULT_PARAMS_PATH, PROJECT_ROOT

STAGES: dict[str, Any] = yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text())["stages"]
LOCK: dict[str, Any] = yaml.safe_load((PROJECT_ROOT / "dvc.lock").read_text("utf-8"))["stages"]
PARAMS: dict[str, Any] = yaml.safe_load(DEFAULT_PARAMS_PATH.read_text())


def _has_path(tree: dict[str, Any], dotted: str) -> bool:
    node: Any = tree
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


@pytest.mark.parametrize("stage", STAGES)
def test_stage_params_exist_in_params_yaml(stage: str) -> None:
    missing = [p for p in STAGES[stage].get("params", []) if not _has_path(PARAMS, p)]
    assert not missing, f"{stage}: brak w params.yaml: {missing}"


def test_every_stage_dependency_is_either_in_the_repo_or_produced_by_a_stage() -> None:
    outs = {
        str(o if isinstance(o, str) else next(iter(o)))
        for s in STAGES.values()
        for o in s.get("outs", [])
    }
    for name, stage in STAGES.items():
        for dep in stage.get("deps", []):
            produced = any(out == dep or out.startswith(f"{dep}/") for out in outs)
            assert produced or (Path(PROJECT_ROOT) / dep).exists(), f"{name}: brak {dep}"


def _value(dotted: str) -> Any:
    node: Any = PARAMS
    for key in dotted.split("."):
        node = node[key]
    return node


@pytest.mark.parametrize("stage", STAGES)
def test_results_were_computed_with_the_current_params(stage: str) -> None:
    """Zmiana params.yaml bez `dvc repro` zostawiłaby w repozytorium wyniki starych ustawień."""
    locked = LOCK[stage].get("params", {}).get("params.yaml", {})
    assert set(locked) == set(STAGES[stage].get("params", []))
    stale = [name for name, value in locked.items() if value != _value(name)]
    assert not stale, f"{stage}: uruchom dvc repro, zmienione parametry: {stale}"


def test_reports_in_git_are_the_ones_dvc_produced() -> None:
    outs = [out for stage in LOCK.values() for out in stage.get("outs", [])]
    reports = [out for out in outs if out["path"].endswith(".json")]
    assert len(reports) >= 6
    for out in reports:
        content = (PROJECT_ROOT / out["path"]).read_bytes()
        assert hashlib.md5(content).hexdigest() == out["md5"], out["path"]
