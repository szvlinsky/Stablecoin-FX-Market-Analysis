import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from fxstable.cli import app
from fxstable.config import Settings, Split
from fxstable.features.dataset import build_dataset
from fxstable.features.hypotheses.specs import TABLES
from fxstable.features.registry import FeatureError
from fxstable.features.settings import FeaturesConfig
from fxstable.modeling import cli, experiments
from fxstable.modeling.data import FeatureSet, Kind
from fxstable.modeling.experiments import (
    Evaluation,
    Task,
    evaluate,
    forecast_blocks,
    pooled_task,
    save,
)

MakeSettings = Callable[..., Settings]
KINDS: tuple[Kind, ...] = ("return", "classification")


@pytest.fixture
def gold(tmp_path: Path) -> Path:
    """Małe tabele `monthly` i `official`, w których cecha stablecoinowa naprawdę pomaga."""
    rng = np.random.default_rng(3)
    folder = tmp_path / "features" / "hypotheses"
    folder.mkdir(parents=True)
    parts = []
    for currency, account in (("AAA", "closed"), ("BBB", "closed"), ("CCC", "open")):
        months = pd.date_range("2020-01-01", periods=60, freq="MS")
        part = pd.DataFrame({"month": months, "currency": currency, "account": account})
        for name in TABLES["monthly"].columns("B"):
            part[name] = rng.normal(size=60)
        part["target"] = part["premium"] + 0.3 * rng.normal(size=60)
        part["origin"] = months.year * 12 + months.month
        parts.append(part.assign(horizon=3, resolved=part["origin"] + 4))
    pd.concat(parts, ignore_index=True).to_parquet(folder / "monthly.parquet")

    days = pd.bdate_range("2023-11-01", periods=90)
    daily = pd.DataFrame({"date": days, "lag": rng.normal(size=90), "gap": rng.normal(size=90)})
    daily["target"] = daily["gap"] + 0.3 * rng.normal(size=90)
    daily["origin"] = [day.toordinal() for day in days]
    daily["resolved"] = daily["origin"] + 1
    daily.to_parquet(folder / "official.parquet")
    return folder.parent


def test_stablecoin_feature_that_works_is_found(make_settings: MakeSettings, gold: Path) -> None:
    result = evaluate(make_settings(), gold, only=["barometer"])
    metrics = result.metrics.set_index("group")
    assert list(metrics.index) == ["closed", "open"]
    assert (metrics["r2_b"] > 0.7).all() and (metrics["r2_a"] < 0.2).all()
    assert (metrics["p_cw_holm"] >= metrics["p_cw"]).all()
    assert result.parameters.empty  # OLS nie ma parametrów


@pytest.mark.parametrize("optuna", [True, False])
def test_switch_decides_between_search_and_fixed_parameters(
    optuna: bool, make_settings: MakeSettings, gold: Path
) -> None:
    settings = make_settings(evaluation={"optuna": optuna})
    result = evaluate(settings, gold, only=["official"])
    ridge = result.parameters.query("model == 'Ridge'")
    assert set(result.metrics["model"]) == {"OLS", "Ridge", "XGBoost"}
    assert ridge["validation_loss"].notna().all() == optuna
    assert (ridge["alpha"] == 10).all() == (not optuna)
    # porównujemy modele na tych samych wierszach
    assert result.metrics["n"].nunique() == 1


def test_since_changes_measures_but_not_forecasts(make_settings: MakeSettings, gold: Path) -> None:
    whole = evaluate(make_settings(), gold, only=["barometer"])
    late = evaluate(make_settings(), gold, only=["barometer"], since=date(2024, 1, 1))
    pd.testing.assert_frame_equal(whole.forecasts, late.forecasts)
    pd.testing.assert_frame_equal(whole.metrics, late.metrics)
    assert late.recent is not None and whole.recent is None
    assert (late.shown["n"] < whole.shown["n"]).all()


def test_blocks_cover_every_origin_without_gaps() -> None:
    panel = pd.DataFrame({"origin": [2021 * 12 + 1, 2023 * 12 + 2]})
    task = Task("t", 3, panel, {}, {}, monthly=True)
    blocks = forecast_blocks(task, date(2021, 1, 1), 12)
    assert blocks == [(y * 12 + 1, (y + 1) * 12 + 1) for y in (2021, 2022, 2023)]


def test_unknown_experiment_is_an_error(make_settings: MakeSettings, gold: Path) -> None:
    with pytest.raises(FeatureError, match="nieznane eksperymenty"):
        evaluate(make_settings(), gold, only=["weekly"])


def test_switching_optuna_off_requires_fixed_parameters(make_settings: MakeSettings) -> None:
    raw = make_settings().model_dump()
    raw["evaluation"] |= {"optuna": False, "fixed_params": {}}
    with pytest.raises(ValidationError, match="fixed_params"):
        Settings.model_validate(raw)


def test_saved_report_is_valid_json_with_nested_metrics(
    make_settings: MakeSettings, gold: Path, tmp_path: Path
) -> None:
    result = evaluate(make_settings(), gold, only=["barometer"])
    files = save(result, tmp_path / "out", tmp_path / "reports")
    assert all(path.exists() for path in files)
    report = json.loads(files[-1].read_text(encoding="utf-8"))
    assert report["metrics"]["barometer"]["official_rate_h3"]["closed"]["OLS"]["n"] > 0
    assert b"\r\n" not in files[-1].read_bytes()


def test_variant_run_never_overwrites_the_dvc_outputs(
    make_settings: MakeSettings, gold: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[Path] = []

    def fake_save(result: Evaluation, output_dir: Path, reports_dir: Path) -> list[Path]:
        written.append(output_dir)
        return []

    monkeypatch.setattr(cli, "load_settings", lambda path: make_settings())
    monkeypatch.setattr(experiments, "save", fake_save)
    arguments = ["evaluate", "official", "--no-optuna", "--features-dir", str(gold)]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert written == []
    CliRunner().invoke(app, [*arguments, "--output-dir", str(tmp_path / "mine")])
    assert written == [tmp_path / "mine"]


def test_direction_is_a_centred_target_on_the_same_panel(
    make_panel: Callable[..., pd.DataFrame], make_config: Callable[..., FeaturesConfig]
) -> None:
    groups = {"model_a": ["base"], "model_b": ["model_a", "premium"]}
    config = make_config(groups=groups | {"small_a": ["base"], "small_b": ["base", "premium"]})
    data, dictionary, _ = build_dataset(make_panel(), config, pd.Timestamp("2025-11-03"))
    split = Split(initial_train_end=date(2025, 12, 12), oos_start=date(2026, 1, 12))
    store = FeatureSet(data, dictionary, split)
    change, direction = (pooled_task(store, ["ARS", "TRY"], 1, kind).panel for kind in KINDS)
    assert set(direction["target"]) == {-0.5, 0.5}
    up = direction.set_index(["currency", "date"])["target"] > 0
    joined = change.set_index(["currency", "date"])["target"].reindex(up.index)
    assert ((joined > 0) == up).all()


def test_measures_since_a_day_do_not_replace_the_whole_test(
    make_settings: MakeSettings, gold: Path
) -> None:
    result = evaluate(make_settings(), gold, only=["barometer"], since=date(2024, 1, 1))
    assert result.recent is not None
    assert (result.recent["n"] < result.metrics["n"]).all()
    assert result.shown is result.recent
    assert result.whole().shown is result.metrics


def test_forecasts_already_seen_are_left_out(make_settings: MakeSettings, gold: Path) -> None:
    whole = evaluate(make_settings(), gold, only=["barometer"])
    old = whole.forecasts[whole.forecasts["date"] < "2024-06-01"]
    fresh = evaluate(make_settings(), gold, only=["barometer"], seen=old)
    assert fresh.recent is not None
    left = whole.forecasts[whole.forecasts["date"] >= "2024-06-01"]
    assert fresh.recent["n"].sum() == len(left) / 2  # wersje A i B
    everything = evaluate(make_settings(), gold, only=["barometer"], seen=whole.forecasts)
    assert everything.shown.empty


def test_forecasts_without_a_group_are_kept(make_settings: MakeSettings, gold: Path) -> None:
    path = gold / "hypotheses" / "monthly.parquet"
    table = pd.read_parquet(path)
    table.loc[table["currency"] == "CCC", "account"] = None
    table.to_parquet(path)
    result = evaluate(make_settings(), gold, only=["barometer"])
    assert "CCC" in set(result.forecasts["currency"])
    assert set(result.metrics["group"]) == {"closed"}
