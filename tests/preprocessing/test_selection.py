import numpy as np
import pandas as pd
import pytest

from fxstable.preprocessing.selection import (
    choose_series,
    consensus_series,
    evaluate_candidates,
    picks_for,
)
from fxstable.preprocessing.series_stats import compute_series_stats, daily_premiums, in_window
from fxstable.preprocessing.settings import SelectionConfig
from fxstable.preprocessing.validate import PreprocessingError


def stats_row(
    venue: str,
    symbol: str,
    *,
    vol_median: float = 1_000_000.0,
    history_days: int = 1000,
    missing: float = 0.0,
    zero: float = 0.0,
    active: bool | None = True,
    hour: float = 0.0,
    last: str = "2026-12-04",
) -> dict[str, object]:
    base, quote = symbol.split("/")
    return {
        "venue": venue,
        "symbol": symbol,
        "base": base,
        "quote": quote,
        "active": active,
        "first_day": pd.Timestamp("2023-01-01"),
        "last_day": pd.Timestamp(last),
        "n_obs": history_days,
        "history_days": history_days,
        "missing_share": missing,
        "longest_gap_days": 0,
        "zero_volume_share": zero,
        "open_hour_max": hour,
        "vol_median": vol_median,
    }


STRICT = {
    "min_history_days": 730,
    "max_missing_share": 0.05,
    "max_zero_volume_share": 0.05,
    "require_utc_open": True,
}


def candidates(*rows: dict[str, object], **config: object) -> pd.DataFrame:
    cfg = SelectionConfig.model_validate(config)
    return evaluate_candidates(pd.DataFrame(list(rows)), cfg)


def test_each_rule_adds_a_reason() -> None:
    result = candidates(
        stats_row("a", "USDT/TRY"),
        stats_row("b", "USDT/TRY", history_days=100),
        stats_row("c", "USDT/TRY", missing=0.2),
        stats_row("d", "USDT/TRY", zero=0.3),
        stats_row("e", "USDT/TRY", vol_median=10.0),
        stats_row("h", "USDT/TRY", hour=6.0),
        **STRICT,
    ).set_index("venue")
    assert result.loc["a", "qualifies"]
    assert "historia<730d" in str(result.loc["b", "reasons"])
    assert "braki>5%" in str(result.loc["c", "reasons"])
    assert "dni_bez_obrotu>5%" in str(result.loc["d", "reasons"])
    assert "wolumen<" in str(result.loc["e", "reasons"])
    assert "doba_inna_niz_UTC" in str(result.loc["h", "reasons"])
    assert result["qualifies"].sum() == 1


def test_ended_and_inactive_series_still_qualify() -> None:
    ended = stats_row("binance", "USDT/PLN", last="2026-07-01")
    inactive = stats_row("binance", "USDT/NGN", active=False)
    assert candidates(ended, inactive)["qualifies"].all()  # delisting nie wyklucza serii


def test_non_utc_day_is_allowed_unless_required() -> None:
    bitso = stats_row("bitso", "USDT/MXN", hour=6.0)
    assert candidates(bitso).loc[0, "qualifies"]
    assert "doba_inna_niz_UTC" in str(candidates(bitso, require_utc_open=True).loc[0, "reasons"])


def test_primary_is_largest_volume_and_secondary_is_next_venue() -> None:
    cand = candidates(
        stats_row("binance", "USDT/TRY", vol_median=25e6),
        stats_row("okx", "USDT/TRY", vol_median=7e6),
        stats_row("btcturk", "USDT/TRY", vol_median=5e6),
        stats_row("binance", "USDC/TRY", vol_median=99e6),
        stats_row("bitso", "USDT/TRY", vol_median=50e6, hour=6.0),
        **STRICT,
    )
    chosen = choose_series(cand, ["TRY"], SelectionConfig.model_validate({}))
    assert chosen[["role", "venue", "symbol"]].values.tolist() == [
        ["primary", "binance", "USDT/TRY"],
        ["secondary", "okx", "USDT/TRY"],
    ]


def test_currency_without_qualifying_series_gets_no_rows() -> None:
    cand = candidates(stats_row("binance", "USDT/ARS", vol_median=1.0))
    chosen = choose_series(cand, ["ARS"], SelectionConfig.model_validate({}))
    assert chosen.empty


def test_single_qualifying_venue_has_no_secondary() -> None:
    cand = candidates(
        stats_row("binance", "USDT/ARS"), stats_row("bitso", "USDT/ARS", hour=6.0), **STRICT
    )
    chosen = choose_series(cand, ["ARS"], SelectionConfig.model_validate({}))
    assert chosen["role"].tolist() == ["primary"]


def test_manual_pick_overrides_rules() -> None:
    cand = candidates(
        stats_row("binance", "USDT/TRY", vol_median=25e6),
        stats_row("btcturk", "USDT/TRY", vol_median=5e6),
    )
    cfg = SelectionConfig.model_validate(
        {"manual": {"TRY": {"primary": {"venue": "btcturk", "symbol": "USDT/TRY"}}}}
    )
    chosen = choose_series(cand, ["TRY"], cfg)
    assert chosen[["role", "venue", "source"]].values.tolist() == [["primary", "btcturk", "manual"]]


def test_manual_pick_of_unknown_series_fails_loudly() -> None:
    cand = candidates(stats_row("binance", "USDT/TRY"))
    cfg = SelectionConfig.model_validate(
        {"manual": {"TRY": {"primary": {"venue": "nope", "symbol": "USDT/TRY"}}}}
    )
    with pytest.raises(PreprocessingError, match="nope"):
        choose_series(cand, ["TRY"], cfg)


def test_consensus_series_takes_qualifying_venues_and_picks() -> None:
    result = candidates(
        stats_row("a", "USDT/TRY"),
        stats_row("b", "USDT/TRY", history_days=100),  # odpada
        stats_row("c", "USDT/TRY"),
        stats_row("d", "USDC/TRY"),  # inny stablecoin
    )
    assert consensus_series(result, [("z", "USDT/TRY")], "TRY", "USDT") == [
        ("a", "USDT/TRY"),
        ("c", "USDT/TRY"),
        ("z", "USDT/TRY"),
    ]


def premium(noise: float, days: int = 200, seed: int = 0) -> pd.Series:
    """Wspólny ruch premii plus własny szum giełdy o odchyleniu `noise`."""
    index = pd.date_range("2024-01-01", periods=days)
    common = np.random.default_rng(1).normal(size=days)
    return pd.Series(common + noise * np.random.default_rng(seed).normal(size=days), index=index)


def test_venue_much_noisier_than_the_leader_is_rejected() -> None:
    rows = (
        stats_row("lead", "USDT/PLN", vol_median=9e6),
        stats_row("calm", "USDT/PLN", vol_median=3e6),
        stats_row("noisy", "USDT/PLN", vol_median=5e6),
        stats_row("short", "USDT/PLN", vol_median=2e6),
        stats_row("thin", "USDT/PLN", vol_median=1.0),
    )
    premiums = {
        ("lead", "USDT/PLN"): premium(0.0),
        ("calm", "USDT/PLN"): premium(0.3, seed=2),
        ("noisy", "USDT/PLN"): premium(3.0, seed=3),
        ("short", "USDT/PLN"): premium(3.0, days=30, seed=4),  # za mało dni, żeby oceniać szum
        ("thin", "USDT/PLN"): premium(3.0, seed=5),
    }
    result = evaluate_candidates(
        pd.DataFrame(list(rows)), SelectionConfig.model_validate({}), premiums
    ).set_index("venue")
    assert result["qualifies"].to_dict() == {
        "lead": True, "calm": True, "noisy": False, "short": True, "thin": False,
    }  # fmt: skip
    assert result.loc["noisy", "reasons"] == "szum>1.5x_lidera"
    assert "wolumen<" in str(result.loc["thin", "reasons"])  # odpada wcześniej, bez oceny szumu
    assert result["noise_ratio"].notna().to_dict() == {
        "lead": False, "calm": True, "noisy": True, "short": False, "thin": False,
    }  # fmt: skip


def test_daily_premium_compares_prices_from_the_same_midnight() -> None:
    opened = pd.date_range("2026-01-05", periods=2, tz="UTC")  # poniedziałek i wtorek
    candles = pd.DataFrame(
        {"venue": "a", "symbol": "USDT/TRY", "quote": "TRY", "open_time_utc": opened,
         "close": [30.3, 31.0]}
    )  # fmt: skip
    fx = pd.DataFrame(
        {"pair": "USDTRY", "date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]),
         "close": [29.0, 30.0, 31.0], "bad_tick": [False, False, True]}
    )  # fmt: skip
    (series,) = daily_premiums(candles, fx).values()
    # świeca z 5.01 zamyka się o 00:00 UTC 6.01, czyli w chwili kursu z 6.01; błędny kurs wypada
    assert series.index.tolist() == [pd.Timestamp("2026-01-06")]
    assert series.iloc[0] == pytest.approx(100 * np.log(30.3 / 30.0))


def test_statistics_describe_the_last_continuous_listing() -> None:
    days = [*pd.date_range("2024-01-01", periods=5), *pd.date_range("2024-06-01", periods=10)]
    opened = pd.DatetimeIndex([d for d in days if d.day != 4 or d.month != 6]).tz_localize("UTC")
    candles = pd.DataFrame(
        {"venue": "a", "symbol": "USDT/ZAR", "base": "USDT", "quote": "ZAR",
         "open_time_utc": opened, "volume": [0.0] * 5 + [2.0] * 9}
    )  # fmt: skip
    (row,) = compute_series_stats(candles, pd.DataFrame(), 14).to_dict("records")
    assert row["first_day"] == pd.Timestamp("2024-06-01")
    assert (row["n_obs"], row["history_days"], row["longest_gap_days"]) == (9, 9, 1)
    assert (row["missing_share"], row["zero_volume_share"], row["vol_median"]) == (0.1, 0.0, 2.0)


def test_selection_window_includes_both_end_days() -> None:
    candles = pd.DataFrame({"open_time_utc": pd.date_range("2026-01-01", periods=10, tz="UTC")})
    window = in_window(
        candles, pd.Timestamp("2026-01-03").date(), pd.Timestamp("2026-01-05").date()
    )
    assert window["open_time_utc"].dt.day.tolist() == [3, 4, 5]


def test_picks_combine_the_saved_selection_with_consensus_venues() -> None:
    cand = candidates(
        stats_row("binance", "USDT/TRY", vol_median=25e6),
        stats_row("okx", "USDT/TRY", vol_median=7e6),
        stats_row("btcturk", "USDT/TRY", vol_median=5e6),
    )
    chosen = choose_series(cand, ["TRY"], SelectionConfig.model_validate({}))
    picks = picks_for(chosen, cand, "TRY", "USDT")
    assert picks is not None
    assert (picks.primary, picks.secondary) == (("binance", "USDT/TRY"), ("okx", "USDT/TRY"))
    assert [venue for venue, _ in picks.consensus] == ["binance", "btcturk", "okx"]
    assert picks_for(chosen, cand, "ARS", "USDT") is None
