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


def test_closures_report_weekend_and_hours_before_the_monday_snapshot() -> None:
    m = make_market()
    summary = ft.closure_summary(ft.market_closures(pd.DatetimeIndex(m.fx.index)))
    assert summary["last_bar"].startswith("Fri 21")  # ostatni bar rozpoczyna się o 21:00
    assert summary["reopen"].startswith("Sun 22")
    assert summary["n_weekends"] >= 20
    assert 1.0 <= summary["reopen_before_monday_snapshot_h"] <= 2.0  # 2 h zimą, 1 h latem


def test_lead_lag_peaks_at_the_lead_of_the_crypto() -> None:
    m = make_market(crypto_lead=2, snapshot_noise=0.0)
    corr = ft.lead_lag_corr(m.fx["open"], m.crypto["open"], max_lag=5)
    assert int(np.argmax(corr.to_numpy())) - 5 == 2 and float(corr.max()) > 0.5
    assert float(corr.drop(2).max()) < 0.3


def test_ols_slope_recovers_slope_and_is_nan_for_tiny_samples() -> None:
    x = pd.Series(np.random.default_rng(0).normal(size=300))
    y = 2 * x + pd.Series(np.random.default_rng(1).normal(size=300))
    fit = ft.ols_slope(y, x)
    assert fit["slope"] == pytest.approx(2, abs=0.2) and fit["t"] > 10
    assert np.isnan(ft.ols_slope(y.head(5), x.head(5))["slope"])


def test_catch_up_detects_a_slow_reopening_but_not_a_fast_one() -> None:
    def monday(theta: float) -> dict[str, float]:
        m = make_market(days=400, theta=theta, crypto_lead=0)
        stats = ft.catch_up_stats(
            ft.catch_up(m.fx["open"], m.crypto["open"], pd.DatetimeIndex(m.daily.index))
        )
        row = stats[(stats["group"] == "mon") & (stats["regression"] == "after_on_resid")].iloc[0]
        return {"slope": row["slope"], "t": row["t"]}

    slow, fast = monday(0.1), monday(1.0)
    assert (
        slow["t"] > 4 and slow["slope"] > 0.3
    )  # migawka poniedziałkowa jest przed domknięciem luki
    assert abs(fast["t"]) < 3  # luka domknięta przed migawką: brak informacji w premii


def test_noise_check_exposes_snapshot_noise() -> None:
    m = make_market(days=400, snapshot_noise=0.003)
    noise = ft.noise_check(m.daily["close"], m.fx["open"])
    assert noise["ar1"].astype(float)["yahoo_daily"] < -0.25
    assert noise["ar1"].astype(float)["hourly_at_snapshot"] > -0.15


def test_audit_summary_and_description_are_complete() -> None:
    m = make_market(days=300, theta=0.1)
    result = ft.audit_currency(m.daily, m.fx, m.crypto)
    row = ft.summarize(result)
    assert row["snap_best_h"] == 0 and row["range_best_start_h"] == 0
    assert {"lead_lag_peak_k", "catchup_mon_after_on_resid_t", "ar1_yahoo_daily"} <= set(row)
    text = " ".join(ft.describe(row))
    assert row["verified"] and "zweryfikowane" in text and "poniedziałek" in text


def test_noisy_hourly_feed_is_flagged_as_ambiguous() -> None:
    m = make_market(days=300, theta=0.1)
    noisy = m.fx * (1 + np.random.default_rng(3).normal(0, 0.004, m.fx.shape))
    row = ft.summarize(ft.audit_currency(m.daily, noisy, m.crypto))
    assert not row["verified"]
    assert "NIEJEDNOZNACZNE" in " ".join(ft.describe(row))
