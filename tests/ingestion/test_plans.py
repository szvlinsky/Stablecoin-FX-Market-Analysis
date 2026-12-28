from collections.abc import Callable
from datetime import UTC, datetime

import pytest
import yaml

from fxstable.config import DEFAULT_PARAMS_PATH, PROJECT_ROOT, Settings, load_settings
from fxstable.ingestion.plans import SOURCE_NAMES, SOURCES, collect_plans

NOW = datetime(2026, 2, 5, tzinfo=UTC)


@pytest.mark.parametrize("name", SOURCES)
def test_every_registered_source_builds_its_plan_without_the_network(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test")
    plan = collect_plans(load_settings(DEFAULT_PARAMS_PATH), [name], now=NOW)
    assert plan.jobs and not plan.errors


def test_missing_key_is_an_error_of_one_source_only(
    make_settings: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    plan = collect_plans(make_settings(), ["fred", "bis"], now=NOW)
    assert set(plan.errors) == {"fred"}
    assert {job.source for job in plan.jobs} == {"bis"}


def test_unknown_source_is_rejected(make_settings: Callable[..., Settings]) -> None:
    with pytest.raises(ValueError, match="Nieznane źródła"):
        collect_plans(make_settings(), ["reuters"], now=NOW)


def test_dvc_tracks_the_settings_of_every_source() -> None:
    stage = yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text("utf-8"))["stages"]["ingest"]
    assert set(SOURCE_NAMES) <= set(stage["params"])
