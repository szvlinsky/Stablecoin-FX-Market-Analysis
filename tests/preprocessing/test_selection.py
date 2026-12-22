import pandas as pd
import pytest

from fxstable.preprocessing.selection import choose_series, consensus_series, evaluate_candidates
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
