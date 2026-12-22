from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from fxstable.audit import data_checks as dc
from fxstable.config import Settings
from fxstable.features import dataset as dataset_module
from fxstable.features.dataset import build_dataset
from fxstable.features.settings import FeaturesConfig

START = pd.Timestamp("2025-06-02")
SETTINGS = {
    "ingest": {"history_start": "2025-01-01"},
    "sample": {"start": "2025-06-02", "end": "2026-01-30"},
}


@pytest.fixture
def panel(make_panel: Callable[..., pd.DataFrame]) -> pd.DataFrame:
    return make_panel(n=120, end="2026-01-30")


@pytest.fixture
def gold(panel: pd.DataFrame, config: FeaturesConfig) -> pd.DataFrame:
    return build_dataset(panel, config, START)[0]


@pytest.mark.parametrize(
    ("column", "expected"),
    [("y1", True), ("end21", True), ("v5", True), ("ret_1", False), ("vol_5", False), ("y", False)],
)
def test_target_predicate(column: str, expected: bool) -> None:
    assert dc._is_target(column) is expected


def test_gold_keys_pass_and_catch_duplicates(gold: pd.DataFrame) -> None:
    assert dc.check_gold_keys(gold).ok
    broken = pd.concat([gold, gold.iloc[:1]], ignore_index=True)
    assert not dc.check_gold_keys(broken).ok


def test_targets_pass_and_catch_a_corrupted_value(gold: pd.DataFrame) -> None:
    assert dc.check_targets(gold, [1, 5], [5]).ok
    broken = gold.copy()
    broken.loc[broken.index[10], "y5"] += 0.01
    assert not dc.check_targets(broken, [1, 5], [5]).ok


def test_truncation_passes_on_clean_features(
    panel: pd.DataFrame, make_settings: Callable[..., Settings]
) -> None:
    settings: Settings = make_settings(**SETTINGS)
    cuts = dc._cut_dates(panel["date"], "2025-09-01")
    assert dc.check_feature_truncation(panel, settings, cuts).ok


def test_truncation_catches_a_lookahead_feature(
    panel: pd.DataFrame, make_settings: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings: Settings = make_settings(**SETTINGS)
    real = dataset_module.build_dataset

    def leaky(p: pd.DataFrame, cfg: FeaturesConfig, start: pd.Timestamp):  # type: ignore[no-untyped-def]
        data, dictionary, info = real(p, cfg, start)
        data["lvl"] = data.groupby("currency")["lvl"].transform("mean")  # używa całej próby
        return data, dictionary, info

    monkeypatch.setattr(dc, "build_dataset", leaky)
    cuts = dc._cut_dates(panel["date"], "2025-09-01")
    assert not dc.check_feature_truncation(panel, settings, cuts).ok


def test_panel_fx_matches_good_ticks_only(panel: pd.DataFrame) -> None:
    fx = panel[["currency", "date", "fx"]].rename(columns={"fx": "close"})
    fx["pair"] = "USD" + fx.pop("currency")
    fx["bad_tick"] = False
    assert dc.check_panel_fx(panel, fx).ok
    fx.loc[fx.index[3], "close"] *= 1.1
    assert not dc.check_panel_fx(panel, fx).ok


def test_quality_info_splits_into_three_periods(
    panel: pd.DataFrame, make_settings: Callable[..., Settings]
) -> None:
    settings: Settings = make_settings(**SETTINGS)
    panel = panel.assign(fx_stale_quote=False, fx_jump=False)
    info = dc.quality_info(panel, settings)
    assert set(info["rows"].columns) <= {"train", "test", "oos"}


def test_prospective_data_must_not_enter_panel_or_gold(
    panel: pd.DataFrame, gold: pd.DataFrame, make_settings: Callable[..., Settings]
) -> None:
    ok = make_settings(**SETTINGS, split={"prospective_start": "2026-02-01"})
    assert dc.check_prospective_untouched(gold, panel, ok).ok
    leaked = gold.assign(date=gold["date"] + pd.Timedelta(days=30))  # dni po prospective_start
    assert not dc.check_prospective_untouched(leaked, panel, ok).ok


def test_snapshot_check_rejects_a_venue_with_a_non_utc_day(
    tmp_path: Path, make_settings: Callable[..., Settings]
) -> None:
    settings: Settings = make_settings()
    pair = {"currency": "TRY", "venue": "alpha", "symbol": "USDT/TRY"}
    pd.DataFrame([{**pair, "role": "primary"}]).to_parquet(tmp_path / "series_selection.parquet")
    pd.DataFrame([{**pair, "stablecoin": "USDT", "qualifies": True}]).to_parquet(
        tmp_path / "series_candidates.parquet"
    )
    for aligned in (True, False):
        pd.DataFrame([{**pair, "utc_aligned": aligned}]).to_parquet(
            tmp_path / "crypto_daily.parquet"
        )
        assert dc.check_snapshot_alignment(tmp_path, settings).ok is aligned
