from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fxstable.audit import data_checks as dc
from fxstable.config import Settings
from fxstable.features import dataset as dataset_module
from fxstable.features.dataset import build_dataset
from fxstable.features.hypotheses.specs import TableSpec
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


def test_gold_rows_pass_and_catch_a_wrong_order(gold: pd.DataFrame) -> None:
    assert dc.check_gold_rows(gold).ok
    broken = pd.concat([gold, gold.iloc[:1]], ignore_index=True)
    assert not dc.check_gold_rows(broken).ok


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


def test_distance_is_zero_between_the_neighbouring_fixings() -> None:
    days = pd.to_datetime(["2025-06-05", "2025-06-06", "2025-06-09"])  # czwartek, piątek, pon.
    fixings = pd.DataFrame({"date": days, "rate": [100.0, 102.0, 104.0]})
    # kurs z 00:00 UTC piątku leży między fixingiem czwartkowym a piątkowym
    rates = pd.DataFrame({"date": days, "rate": [100.0, 101.0, 105.0]})
    away = dc.distance_to_fixings(rates, fixings)
    assert list(away.index) == list(days[1:])  # czwartek nie ma wcześniejszego fixingu
    np.testing.assert_allclose(away.to_numpy(), [0.0, np.log(105 / 104)])


def test_yahoo_rates_are_checked_against_official_fixings(
    panel: pd.DataFrame, make_settings: Callable[..., Settings]
) -> None:
    settings: Settings = make_settings(**SETTINGS, preprocess={"audited_currencies": ["TRY"]})
    rates = panel[["currency", "date", "fx"]].rename(columns={"fx": "rate"})
    fixings = rates.assign(source="ecb")
    good = panel[panel["currency"] == "TRY"]
    assert dc.check_fx_against_fixings(good, fixings, settings).ok
    wrong = good.assign(fx=good["fx"].where(good["date"].dt.day_of_week > 0, good["fx"] * 1.2))
    check = dc.check_fx_against_fixings(wrong, fixings, settings)  # co poniedziałek błędny kurs
    assert not check.ok and "TRY" in check.detail


def test_quality_info_splits_into_three_periods(
    panel: pd.DataFrame, make_settings: Callable[..., Settings]
) -> None:
    settings: Settings = make_settings(**SETTINGS)
    panel = panel.assign(fx_stale_quote=False, fx_jump=False)
    info = dc.quality_info(panel, settings)
    assert set(info["rows"].columns) <= {"train", "test", "oos"}


def test_prospective_data_must_not_enter_any_table(
    panel: pd.DataFrame, gold: pd.DataFrame, make_settings: Callable[..., Settings]
) -> None:
    ok = make_settings(**SETTINGS, split={"prospective_start": "2026-02-01"})
    monthly = pd.DataFrame({"month": pd.to_datetime(["2025-12-01", "2026-01-01"])})
    tables = {"panel_daily": panel, "dataset": gold, "monthly": monthly}
    assert dc.check_prospective_untouched(tables, ok).ok
    leaked = gold.assign(date=gold["date"] + pd.Timedelta(days=30))  # dni po prospective_start
    check = dc.check_prospective_untouched({**tables, "dataset": leaked}, ok)
    assert not check.ok and "dataset" in check.detail and "monthly" not in check.detail


def hypothesis_silver() -> dict[str, pd.DataFrame]:
    days = pd.date_range("2025-06-02", periods=40)
    known = days.tz_localize("UTC") + pd.Timedelta(days=1)
    return {"quotes": pd.DataFrame({"date": days, "value": range(40), "available_at_utc": known})}


def test_hypothesis_tables_must_match_silver_and_ignore_later_data(
    make_settings: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, silver = make_settings(), hypothesis_silver()
    cuts = [pd.Timestamp("2025-06-20")]
    monkeypatch.setattr(dc, "TABLES", {"h": TableSpec(("date",), ("target",), ("lag",), ())})

    def honest(tables: Mapping[str, pd.DataFrame], cfg: object) -> dict[str, pd.DataFrame]:
        frame = tables["quotes"]
        lag, target = frame["value"].shift(1), frame["value"].shift(-1)
        return {"h": pd.DataFrame({"date": frame["date"], "lag": lag, "target": target})}

    monkeypatch.setattr(dc, "build_tables", honest)
    saved = honest(silver, None)
    assert [c.ok for c in dc.check_hypotheses(settings, silver, saved, cuts)] == [True, True]
    stale = {"h": saved["h"].assign(lag=0.0)}
    assert not dc.check_hypotheses(settings, silver, stale, cuts)[0].ok

    def leaky(tables: Mapping[str, pd.DataFrame], cfg: object) -> dict[str, pd.DataFrame]:
        table = honest(tables, cfg)["h"]
        return {"h": table.assign(lag=table["target"])}  # cecha zna następną wartość

    monkeypatch.setattr(dc, "build_tables", leaky)
    checks = dc.check_hypotheses(settings, silver, leaky(silver, None), cuts)
    assert [c.ok for c in checks] == [True, False]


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
