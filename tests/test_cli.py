from typer.testing import CliRunner

from fxstable.cli import app


def test_cli_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "catalog" in result.output


def test_ingest_help_mentions_source_option() -> None:
    result = CliRunner().invoke(app, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "source" in result.output


def test_catalog_without_data_exits_with_hint() -> None:
    result = CliRunner().invoke(app, ["catalog", "--raw-dir", "does-not-exist-fxstable"])
    assert result.exit_code == 1
