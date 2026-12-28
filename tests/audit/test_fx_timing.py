import numpy as np
import pandas as pd
import pytest

from audit_helpers import make_market
from fxstable.audit import fx_timing as ft
from fxstable.features.timing import best_offset


def test_nominal_snapshots_follow_london_time() -> None:
    winter, summer = ft.nominal_snapshots(pd.DatetimeIndex(["2025-01-15", "2025-07-15"]))
    assert winter == pd.Timestamp("2025-01-15 00:00", tz="UTC")
    assert summer == pd.Timestamp("2025-07-14 23:00", tz="UTC")


def test_price_at_is_nan_when_the_market_is_closed() -> None:
    prices = pd.Series(
        [1.0, 2.0], index=pd.to_datetime(["2025-01-03 21:00", "2025-01-05 22:00"], utc=True)
    )
    saturday = pd.DatetimeIndex([pd.Timestamp("2025-01-04 12:00", tz="UTC")])
    assert ft.price_at(prices, saturday).isna().all()


@pytest.mark.parametrize("shift", [0, 3, -2])
def test_snapshot_curve_finds_the_true_snapshot_in_winter_and_summer(shift: int) -> None:
    m = make_market(close_shift=shift)  # 160 dni obejmuje zmianę czasu (koniec marca)
    curve = ft.snapshot_curve(m.daily["close"], m.fx["open"])
    assert best_offset(curve) == shift
    assert curve["exact_share"].astype(float)[shift] > 0.95
    groups = ft.snapshot_groups(m.daily["close"], m.fx["open"])
    assert {best_offset(c) for c in groups.values()} == {shift}  # gmt, bst, pon., wt.-pt.


def test_range_convention_finds_the_24h_window() -> None:
    m = make_market(range_shift=0)
    rng = ft.range_convention(m.daily["high"], m.daily["low"], m.fx["high"], m.fx["low"])
    assert best_offset(rng, "mean_bp") == 0
    shifted = make_market(range_shift=-12)
    rng = ft.range_convention(
        shifted.daily["high"], shifted.daily["low"], shifted.fx["high"], shifted.fx["low"]
    )
    assert best_offset(rng, "mean_bp") == -12


def test_audit_summary_and_description_are_complete() -> None:
    m = make_market(days=300)
    row = ft.summarize(ft.audit_currency(m.daily, m.fx))
    assert row["snap_best_h"] == 0 and row["range_best_start_h"] == 0
    assert row["verified"] and "zweryfikowane" in " ".join(ft.describe(row))


def test_noisy_hourly_feed_is_flagged_as_ambiguous() -> None:
    m = make_market(days=300)
    noisy = m.fx * (1 + np.random.default_rng(3).normal(0, 0.004, m.fx.shape))
    row = ft.summarize(ft.audit_currency(m.daily, noisy))
    assert not row["verified"]
    assert "NIEJEDNOZNACZNE" in " ".join(ft.describe(row))
