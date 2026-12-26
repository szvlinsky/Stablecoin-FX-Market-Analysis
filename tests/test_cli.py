import logging
import re
from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fxstable import cli
from fxstable.cli import app, resolve_sources
from fxstable.ingestion.datasets import FRED
from fxstable.ingestion.plans import SOURCE_NAMES
from fxstable.ingestion.sources.base import FetchOutput, Job, PlanResult


def test_cli_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in (
        "ingest",
        "catalog",
        "preprocess",
        "features",
        "hypotheses",
        "evaluate",
        "audit",
    ):
        assert command in result.output


@pytest.mark.parametrize("broken", ["zadanie", "plan"])
def test_incomplete_ingest_ends_with_an_error_code_but_keeps_the_manifest(
    broken: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fetch(since: datetime | None) -> FetchOutput:
        raise RuntimeError("padło")

    job = Job("fred", "g", "VIXCLS", FRED, {"series_id": "VIXCLS"}, fetch)
    plan = PlanResult([job], {}) if broken == "zadanie" else PlanResult([], {"fred": "brak klucza"})
    monkeypatch.setattr(cli, "collect_plans", lambda *args, **kwargs: plan)
    result = CliRunner().invoke(app, ["ingest", "fred", "--raw-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert len(list((tmp_path / "_runs").glob("*.json"))) == 1
    assert "ERROR   fxstable.cli: " in result.stderr


def test_log_goes_to_stderr_with_the_time_of_the_command() -> None:
    result = CliRunner().invoke(app, ["catalog", "--raw-dir", "does-not-exist-fxstable"])
    assert result.stdout == ""
    assert re.search(r"^\d{4}-\d\d-\d\dT[\d:]{8}Z INFO .* catalog: \d+\.\d s$", result.stderr, re.M)
    # httpx na INFO wypisałby adresy z kluczami API
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)


def test_ingest_help_mentions_sources() -> None:
    result = CliRunner().invoke(app, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "source" in result.output
    assert "all" in result.output


def test_catalog_without_data_exits_with_hint() -> None:
    result = CliRunner().invoke(app, ["catalog", "--raw-dir", "does-not-exist-fxstable"])
    assert result.exit_code == 1


@pytest.mark.parametrize(
    ("targets", "options", "expected"),
    [
        (None, None, list(SOURCE_NAMES)),
        (["all"], None, list(SOURCE_NAMES)),
        (["fred", "all"], None, list(SOURCE_NAMES)),
        (["fred", "ccxt"], None, ["fred", "ccxt"]),
        (None, ["fred"], ["fred"]),
        (["ccxt"], ["fred"], ["ccxt", "fred"]),
    ],
)
def test_resolve_sources(
    targets: list[str] | None, options: list[str] | None, expected: list[str]
) -> None:
    assert resolve_sources(targets, options) == expected
