"""Cały potok na sztucznych danych: od raw do tabel pracy, z odkryciem wbudowanych faktów.

Trwa około 3 minut; `pytest -m "not slow"` go pomija.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from fxstable.cli import app
from fxstable.config import DEFAULT_PARAMS_PATH, PROJECT_ROOT, load_settings
from fxstable.report.inputs import Inputs
from synthetic_raw import write_raw

pytestmark = pytest.mark.slow

THESIS = PROJECT_ROOT / "reports" / "thesis"


def quick_params(path: Path) -> str:
    """Ustawienia pracy z jedną próbą strojenia i rzadką estymacją: test sprawdza drogę danych."""
    raw = load_settings(DEFAULT_PARAMS_PATH).model_dump(mode="json")
    raw["evaluation"]["workers"] = 4
    for experiment in raw["evaluation"]["experiments"].values():
        experiment["ols_refit_every"] = max(experiment["ols_refit_every"], 6)
        if experiment["tuning"]:
            experiment["tuning"] |= {"trials": 1, "tune_every": 500, "refit_every": 250}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("study")
    write_raw(root / "raw")
    params = quick_params(root / "params.yaml")
    folders = {name: str(root / name) for name in ("raw", "silver", "gold", "evaluation", "report")}
    raw_to_silver = ["--raw-dir", folders["raw"], "--out-dir", folders["silver"]]
    silver = ["--processed-dir", folders["silver"]]
    gold = ["--features-dir", folders["gold"]]
    metrics = ["--reports-dir", str(root / "metrics")]
    evaluation = ["--evaluation-dir", folders["evaluation"]]
    for command in (
        ["preprocess", "all", *raw_to_silver, *metrics],
        ["features", *silver, *gold, *metrics],
        ["hypotheses", *silver, *gold, *metrics],
        ["evaluate", *gold, "--output-dir", folders["evaluation"]],
        ["report", *silver, *gold, *evaluation, "--output-dir", folders["report"]],
    ):
        done = CliRunner().invoke(app, [*command, "--params", params])
        assert done.exit_code == 0, f"{command[0]}: {done.exception!r}\n{done.output[-2000:]}"
    return root


@pytest.fixture(scope="module")
def numbers(result: Path) -> dict[str, dict[str, float]]:
    found: dict[str, dict[str, float]] = json.loads(
        (result / "report" / "numbers.json").read_text("utf-8")
    )
    return found


def test_report_has_every_table_and_number_of_the_thesis(
    result: Path, numbers: dict[str, dict[str, float]]
) -> None:
    tables = {path.name for path in (result / "report" / "tables").iterdir()}
    assert tables == {path.name for path in (THESIS / "tables").iterdir()}
    thesis = json.loads((THESIS / "numbers.json").read_text("utf-8"))
    assert {k: set(v) for k, v in numbers.items()} == {k: set(v) for k, v in thesis.items()}


def test_open_market_link_is_only_an_illusion_of_the_clock(
    numbers: dict[str, dict[str, float]],
) -> None:
    timing = numbers["2 godziny"]
    assert timing["MXN po dacie"] > 0.5
    assert abs(timing["MXN ta sama chwila"]) < 0.1
    assert abs(timing["MXN wzór"] - timing["MXN zmierzone"]) < 0.1


def test_usdt_adds_nothing_where_the_ordinary_market_is_open(
    numbers: dict[str, dict[str, float]],
) -> None:
    colombia = numbers["7 Boliwia i P2P"]
    assert colombia["Kolumbia, R² kursu rynkowego względem AR(1)"] > 0.1
    assert abs(colombia["Kolumbia, R² USDT ponad kurs rynkowy"]) < 0.1


def test_all_parts_agree_on_one_scale(result: Path) -> None:
    table = pd.read_csv(
        result / "report" / "tables" / "8_6_przeglad.csv", sep=";", encoding="utf-8-sig"
    )
    gain = table["R² ponad lepszy z prostych modeli"].str.replace("−", "-").str.replace(",", ".")
    by_market = gain.astype(float).groupby(table["Rynek"])
    assert by_market.max()["rynek działa"] < by_market.min()["rynek zamknięty lub ograniczony"]


def test_information_from_closed_markets_is_found(result: Path) -> None:
    metrics = pd.read_csv(result / "evaluation" / "metrics.csv")
    ols = metrics[metrics["model"] == "OLS"]

    def scores(experiment: str, column: str, group: str = "all") -> pd.Series:
        chosen = (ols["experiment"] == experiment) & (ols["group"] == group)
        found = ols.loc[chosen, column].astype(float)
        assert len(found)
        return found

    assert scores("overnight", "r2_b").min() > 0.4 and scores("overnight", "r2_a").max() < 0.1
    assert scores("barometer", "r2_b", "closed").min() > 0.3
    assert scores("barometer", "r2_b", "open").max() < 0.1
    assert scores("daily", "r2_b_vs_a").max() < 0.05


def test_every_page_of_the_app_shows_the_study(
    result: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    streamlit = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    settings = load_settings(result / "params.yaml")
    data = Inputs(settings, *(result / name for name in ("silver", "gold", "evaluation")))
    monkeypatch.setattr("fxstable.app.data.load_inputs", lambda: data)
    streamlit.cache_resource.clear()
    page = AppTest.from_file(
        str(PROJECT_ROOT / "src/fxstable/app/dashboard.py"), default_timeout=60
    )
    page.run()
    for name in page.sidebar.radio[0].options:
        page.sidebar.radio[0].set_value(name).run()
        assert not page.exception and not page.error, name
    streamlit.cache_resource.clear()
