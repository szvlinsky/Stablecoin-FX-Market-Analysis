from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from fxstable.config import load_settings
from fxstable.features.registry import registered, resolve
from fxstable.features.settings import FeaturesConfig

GROUP_NAMES = sorted(registered())


def one_currency(panel: pd.DataFrame, currency: str = "ARS") -> pd.DataFrame:
    p = panel[panel["currency"] == currency].reset_index(drop=True)
    return p.assign(lvl=p["fx"])


@pytest.mark.parametrize("group", GROUP_NAMES)
def test_every_group_is_causal(
    group: str, make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    """Cecha w dniu t nie może zależeć od wierszy po t: obcięcie panelu nic nie zmienia."""
    fn = registered()[group].fn
    p = one_currency(make_panel())
    full = fn(p, config)
    for cut in (30, 55, 79):
        truncated = fn(p.iloc[: cut + 1], config)
        pd.testing.assert_frame_equal(
            full.iloc[: cut + 1], truncated, check_exact=False, atol=1e-12
        )


@pytest.mark.parametrize("group", GROUP_NAMES)
def test_group_columns_are_prefixed_unique_and_finite_or_nan(
    group: str, make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    out = registered()[group].fn(one_currency(make_panel()), config)
    assert out.columns.is_unique
    assert not np.isinf(out.to_numpy(dtype=float)).any()
    assert len(out) == 80


def test_base_features_use_only_past_returns(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    p = one_currency(make_panel())
    out = registered()["base"].fn(p, config)
    r1 = np.log(p["lvl"]).diff()
    pd.testing.assert_series_equal(out["base_ret_lag1"], r1, check_names=False)
    pd.testing.assert_series_equal(out["base_ret_lag2"], r1.shift(1), check_names=False)
    assert out["base_vol_long"].iloc[:10].isna().all()  # okno 10 wymaga 10 zwrotów


def test_premium_is_the_log_gap_between_local_and_official_dollar_price(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    p = one_currency(make_panel())
    out = registered()["premium"].fn(p, config)
    expected = np.log(p["cr_lc_close"] / (p["fx"] * p["cr_usd_close"]))
    pd.testing.assert_series_equal(out["prem_level"], expected, check_names=False)
    assert out["prem_dev"].iloc[4:].notna().all()  # okno medium = 5


def test_ars_premium_is_measured_against_the_forecast_parallel_rate(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    p = one_currency(make_panel()).assign(lvl=lambda d: d["bluelytics_blue"])
    for group, price in (("premium", "cr_lc_close"), ("premium_cons", "cr_cons_close")):
        out = registered()[group].fn(p, config)
        expected = np.log(p[price] / (p["bluelytics_blue"] * p["cr_usd_close"]))
        np.testing.assert_allclose(out.filter(like="_level").iloc[:, 0], expected)


def test_parallel_gap_exists_only_for_currencies_with_a_parallel_rate(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    panel = make_panel()
    ars = registered()["parallel"].fn(one_currency(panel, "ARS"), config)
    try_ = registered()["parallel"].fn(one_currency(panel, "TRY"), config)
    assert ars["parallel_gap"].iloc[0] == pytest.approx(np.log(1.3))
    assert try_["parallel_gap"].isna().all()


def test_range_volatility_matches_the_parkinson_formula(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    p = one_currency(make_panel())
    p["cr_lc_high"], p["cr_lc_low"] = np.e, 1.0  # ln(H/L) = 1 w każdym dniu
    p["fx_prev_high"], p["fx_prev_low"] = np.e**2, 1.0
    expected = 1 / np.sqrt(4 * np.log(2))
    rate = registered()["fx_range"].fn(p, config)
    crypto = registered()["crypto_range"].fn(p, config)
    assert crypto["range_cr_short"].iloc[-1] == pytest.approx(expected)
    assert rate["range_fx_short"].iloc[-1] == pytest.approx(2 * expected)
    assert crypto["range_ratio_short"].iloc[-1] == pytest.approx(0.5)


def test_model_b_differs_from_model_a_only_by_crypto_and_stablecoin_groups() -> None:
    """Przewagi B nie może tłumaczyć cecha kalendarza ani kursu, której zabrakło w A."""
    groups = load_settings().features.groups
    added = set(resolve(groups, "model_b")) - set(resolve(groups, "model_a"))
    needs = {name: registered()[name].requires for name in added}
    crypto = ("cr", "usdc", "defillama", "fear_greed")
    assert {name for name, columns in needs.items() if columns} == added - {"cross_venue"}
    assert all(any(c.startswith(crypto) for c in columns) for columns in needs.values() if columns)


def test_weekend_move_is_zero_on_ordinary_days_and_cross_venue_is_nan_without_second_venue(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    p = one_currency(make_panel())
    weekend = registered()["weekend"].fn(p, config)
    after_closed = registered()["calendar"].fn(p, config)["cal_after_closed"]
    mondays = (p["date"].dt.day_of_week == 0).to_numpy()
    assert (weekend.loc[~mondays, "weekend_move"].dropna() == 0).all()
    assert (weekend.loc[mondays, "weekend_move"].iloc[1:] != 0).all()
    assert after_closed[mondays].iloc[1:].eq(1.0).all() and after_closed[~mondays].eq(0.0).all()
    cross = registered()["cross_venue"].fn(p.drop(columns="cr2_close"), config)
    assert cross["xv_spread"].isna().all()


def test_carry_is_local_policy_rate_minus_us_rate_for_the_own_currency(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    panel = make_panel()
    fn = registered()["carry"].fn
    ars = fn(one_currency(panel, "ARS"), config)
    assert (ars["carry_diff"] == 30.0 - 4.33).all()  # ARS: stopa depozytowa
    try_ = one_currency(panel, "TRY")
    try_out = fn(try_, config)
    pd.testing.assert_series_equal(
        try_out["carry_diff"], try_["bis_tr"] - try_["bis_us"], check_names=False
    )


def test_carry_is_nan_when_the_currency_has_no_policy_rate_series(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    p = one_currency(make_panel(), "TRY").drop(columns="bis_tr")
    assert registered()["carry"].fn(p, config)["carry_diff"].isna().all()


def test_global_risk_relative_equity_performance(
    make_panel: Callable[..., pd.DataFrame], config: FeaturesConfig
) -> None:
    p = one_currency(make_panel())
    out = registered()["global_risk"].fn(p, config)
    n = config.windows.short
    expected = (np.log(p["yahoo_market_eem"]) - np.log(p["yahoo_market_spx"])).diff(n)
    pd.testing.assert_series_equal(out["grisk_eem_vs_spx_short"], expected, check_names=False)
