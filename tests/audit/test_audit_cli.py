import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from audit_helpers import make_market
from fxstable.cli import app

runner = CliRunner()
PARAMS = Path(__file__).resolve().parents[2] / "params.yaml"
OHLC = ["open", "high", "low", "close"]


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    """Tabele silver jednej waluty: kurs dzienny i godzinowy oraz godzinowa cena USDT."""
    market = make_market(days=200, theta=0.2)
    path = tmp_path / "silver"
    path.mkdir()
    fx = market.fx.rename_axis("open_time_utc").reset_index().assign(pair="USDTRY")
    fx["available_at_utc"] = fx["open_time_utc"] + pd.Timedelta(hours=1)
    noon = fx[fx["available_at_utc"].dt.hour == 12]  # bank centralny: kurs rynkowy z 12:00 UTC
    fixings = pd.DataFrame(
        {
            "currency": "TRY", "source": "ecb", "rate": noon["close"],
            "quoted_from_utc": noon["available_at_utc"], "quoted_to_utc": noon["available_at_utc"],
        }
    )  # fmt: skip
    crypto = market.crypto.rename_axis("open_time_utc").reset_index()
    crypto = crypto.assign(venue="alpha", symbol="USDT/TRY")
    tables = {
        "fx_daily": market.daily.reset_index(names="date").assign(pair="USDTRY", bad_tick=False),
        "fx_hourly": fx,
        "official_fixings": fixings,
        "crypto_hourly": crypto.assign(**dict.fromkeys(OHLC, crypto["open"])),
        "series_selection": pd.DataFrame(
            [{"currency": "TRY", "role": "primary", "venue": "alpha", "symbol": "USDT/TRY"}]
        ),
    }
    for name, table in tables.items():
        table.to_parquet(path / f"{name}.parquet")
    return path


def audit(processed: Path, out: Path, *extra: str) -> Any:
    return runner.invoke(
        app,
        ["audit", "fx-timing", "-c", "TRY", "--params", str(PARAMS), "--processed-dir",
         str(processed), "--out-dir", str(out), *extra],
    )  # fmt: skip


def test_fx_timing_command_writes_summary_report_and_plots(processed: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = audit(processed, out, "--plots")
    assert result.exit_code == 0, result.output
    assert "close dzienny" in result.output
    summary = pd.read_csv(out / "summary.csv", index_col="currency")
    assert summary.loc["TRY", "snap_best_h"] == 0
    hours = pd.read_csv(out / "fixings.csv").iloc[0]
    assert hours["best_shift_h"] == 0 and hours["median_bp_at0"] < 1e-6 < hours["median_bp_next"]
    report: dict[str, Any] = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["errors"] == {} and "TRY" in report["summary"]
    assert (out / "TRY.png").exists() and (out / "TRY_snapshot.csv").exists()


def test_a_currency_without_hourly_bars_is_reported_and_sets_a_nonzero_exit_code(
    processed: Path, tmp_path: Path
) -> None:
    hours = pd.read_parquet(processed / "fx_hourly.parquet")
    hours.assign(pair="USDBRL").to_parquet(processed / "fx_hourly.parquet")
    result = audit(processed, tmp_path / "out")
    assert result.exit_code == 1
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert "brak świec 1h USDTRY" in report["errors"]["TRY"]
