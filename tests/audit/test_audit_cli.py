import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from audit_helpers import make_market
from fxstable.audit import cli as audit_cli
from fxstable.cli import app

runner = CliRunner()
PARAMS = Path(__file__).resolve().parents[2] / "params.yaml"


def _args(tmp_path: Path, processed: Path, *extra: str) -> list[str]:
    return [
        "audit", "fx-timing", "-c", "TRY", "--params", str(PARAMS),
        "--processed-dir", str(processed), "--out-dir", str(tmp_path / "out"),
        "--cache-dir", str(tmp_path / "cache"), *extra,
    ]  # fmt: skip


def _silver(path: Path, fx_daily: pd.DataFrame, selection: pd.DataFrame) -> Path:
    path.mkdir()
    fx_daily.to_parquet(path / "fx_daily.parquet")
    selection.to_parquet(path / "series_selection.parquet")
    return path


def test_fx_timing_command_writes_summary_report_and_plots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    market = make_market(days=200, theta=0.2)
    daily = market.daily.reset_index(names="date").assign(pair="USDTRY", bad_tick=False)
    selection = pd.DataFrame(
        [{"currency": "TRY", "role": "primary", "venue": "alpha", "symbol": "USDT/TRY"}]
    )
    processed = _silver(tmp_path / "silver", daily, selection)
    monkeypatch.setattr(audit_cli, "yahoo_hourly", lambda ticker, days: market.fx)
    monkeypatch.setattr(audit_cli, "ccxt_hourly", lambda venue, symbol, days: market.crypto)
    result = runner.invoke(app, _args(tmp_path, processed, "--plots"))
    assert result.exit_code == 0, result.output
    assert "close dzienny" in result.output
    out = tmp_path / "out"
    summary = pd.read_csv(out / "summary.csv", index_col="currency")
    assert summary.loc["TRY", "snap_best_h"] == 0
    report: dict[str, Any] = json.loads((out / "report.json").read_text())
    assert report["errors"] == {} and "TRY" in report["summary"]
    assert (out / "TRY.png").exists() and (out / "TRY_snapshot.csv").exists()
    assert (tmp_path / "cache" / "yahoo_USDTRY=X.parquet").exists()


def test_a_failing_currency_is_reported_and_sets_a_nonzero_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daily = pd.DataFrame(
        {"pair": ["USDTRY"], "date": [pd.Timestamp("2025-01-07")], "bad_tick": [False],
         "close": [1.0], "high": [1.0], "low": [1.0]}
    )  # fmt: skip
    selection = pd.DataFrame({"currency": [], "role": [], "venue": [], "symbol": []})
    processed = _silver(tmp_path / "silver", daily, selection)

    def boom(ticker: str, days: int) -> pd.DataFrame:
        raise RuntimeError("brak sieci")

    monkeypatch.setattr(audit_cli, "yahoo_hourly", boom)
    result = runner.invoke(app, _args(tmp_path, processed))
    assert result.exit_code == 1
    errors = json.loads((tmp_path / "out" / "report.json").read_text())["errors"]
    assert "brak sieci" in errors["TRY"]
