from typer.testing import CliRunner

from fxstable.cli import app


def test_cli_lists_discover_command() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "discover" in result.output


def test_discover_help_mentions_venue_option() -> None:
    result = CliRunner().invoke(app, ["discover", "--help"])
    assert result.exit_code == 0
    assert "venue" in result.output
