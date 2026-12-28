from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from fxstable.app.barometer import Barometer, percent
from fxstable.app.data import replications
from fxstable.config import load_settings
from fxstable.report.inputs import Inputs

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from fxstable.app import api

MODEL = Barometer(
    intercept=1.0,
    momentum_3=0.5,
    premium=0.4,
    observations=300,
    premium_range=(-5.0, 50.0),
    errors={"closed": (-6.0, 8.0), "open": (-3.0, 3.0)},
)


def write_results(folder: Path) -> Inputs:
    row = {"experiment": "barometer", "task": "official_rate", "horizon": 6}
    row |= {"model": "OLS", "group": "closed"}
    measures = pd.DataFrame([row | {"r2_a": 0.1, "r2_b": float("nan")}])
    measures.to_csv(folder / "metrics.csv", index=False)
    extra = {"date": pd.Timestamp("2021-01-01"), "currency": "ARS", "version": "B"}
    forecasts = pd.DataFrame([row | extra | {"target": 20.0, "forecast": 12.0}])
    forecasts.to_parquet(folder / "forecasts.parquet")
    return Inputs(load_settings(), folder, folder, folder)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    data = write_results(tmp_path)
    api.app.dependency_overrides = {
        api.inputs: lambda: data,
        api.barometers: lambda: dict.fromkeys((3, 6, 12), MODEL),
    }
    yield TestClient(api.app)
    api.app.dependency_overrides = {}


def test_missing_measure_is_null(client: TestClient) -> None:
    row = client.get("/metrics/barometer").json()[0]
    assert row["r2_a"] == 0.1 and row["r2_b"] is None


def test_forecasts_are_filtered(client: TestClient) -> None:
    found = client.get("/forecasts/barometer", params={"horizon": 6, "currency": "ars"}).json()
    assert [row["target"] for row in found] == [20.0]
    assert client.get("/forecasts/barometer", params={"horizon": 3}).status_code == 404
    assert client.get("/forecasts/unknown", params={"horizon": 6}).status_code == 422


def test_barometer_adds_errors_of_the_chosen_group(client: TestClient) -> None:
    query: dict[str, str | float] = {"premium": 20, "momentum_3": 10, "horizon": 6}
    closed = client.get("/barometer", params=query).json()
    assert closed["change"] == pytest.approx(percent(1 + 0.5 * 10 + 0.4 * 20))
    assert closed["low"] == pytest.approx(percent(14 - 6))
    assert not closed["extrapolated"]
    opened = client.get("/barometer", params=query | {"account": "open"}).json()
    assert opened["high"] < closed["high"]
    assert client.get("/barometer", params=query | {"premium": 80}).json()["extrapolated"]
    assert client.get("/barometer", params=query | {"horizon": 5}).status_code == 422


def test_no_data_is_reported_instead_of_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = Inputs(load_settings(), tmp_path, tmp_path, tmp_path)
    monkeypatch.setattr(api, "_loaded", lambda: empty)
    client = TestClient(api.app)
    assert client.get("/health").json()["data"] is False
    assert client.get("/metrics/daily").status_code == 503
    assert client.get("/barometer?premium=1&momentum_3=1").status_code == 503


def test_only_results_of_the_final_test_are_shown(tmp_path: Path) -> None:
    for name in ("2027-05-24", "proba"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "comparison_metrics.csv").write_text("n_thesis\n5\n")
    assert list(replications(tmp_path)) == ["2027-05-24"]
