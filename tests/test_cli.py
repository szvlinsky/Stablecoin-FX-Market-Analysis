import pytest
from typer.testing import CliRunner

from fxstable.cli import app, resolve_sources
from fxstable.ingestion.plans import SOURCE_NAMES


def test_cli_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "catalog" in result.output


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
