"""Cały potok na sztucznych danych: od raw do tabel pracy, z odkryciem wbudowanych faktów.

Trwa około 1,5 minuty; `pytest -m "not slow"` go pomija.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from fxstable.config import DEFAULT_PARAMS_PATH, PROJECT_ROOT, Settings, load_settings
from fxstable.features.dataset import FeaturePaths, run_features
from fxstable.features.hypotheses.build import run_hypotheses
from fxstable.modeling.experiments import evaluate, save
from fxstable.preprocessing.pipeline import Paths, run_panel, run_select, run_standardize
from fxstable.report.build import build_report
from fxstable.report.inputs import Inputs
from synthetic_raw import write_raw

pytestmark = pytest.mark.slow

THESIS = PROJECT_ROOT / "reports" / "thesis"


def quick_settings() -> Settings:
    """Ustawienia pracy z jedną próbą strojenia i rzadką estymacją: test sprawdza drogę danych."""
    raw = load_settings(DEFAULT_PARAMS_PATH).model_dump()
    raw["evaluation"]["workers"] = 4
    for experiment in raw["evaluation"]["experiments"].values():
        experiment["ols_refit_every"] = max(experiment["ols_refit_every"], 6)
        if experiment["tuning"]:
            experiment["tuning"] |= {"trials": 1, "tune_every": 500, "refit_every": 250}
    return Settings.model_validate(raw)


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("study")
    settings = quick_settings()
    write_raw(root / "raw")
    paths = Paths(root / "raw", root / "silver", root / "reports", settings.sample.raw_asof)
    for stage in (run_select, run_standardize, run_panel):
        stage(settings, paths)
    features = FeaturePaths(root / "silver", root / "gold", root / "reports")
    run_features(settings, features)
    run_hypotheses(settings, features)
    save(evaluate(settings, root / "gold"), root / "evaluation", root / "reports")
    build_report(
        Inputs(settings, root / "silver", root / "gold", root / "evaluation"), root / "report"
    )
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
