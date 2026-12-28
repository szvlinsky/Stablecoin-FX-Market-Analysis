from datetime import date
from typing import Any

import pandas as pd
import pytest

from fxstable.preprocessing.panel import build_currency_panel
from fxstable.preprocessing.settings import PreprocessConfig
from fxstable.preprocessing.standardize import (
    standardize_crypto,
    standardize_fx,
    standardize_reference,
)
from fxstable.preprocessing.validate import panel_violations

AUX = {
    "usd_leg": {"venue": "bitfinex", "symbol": "USDT/USD"},
    "btc": {"venue": "binance", "symbol": "BTC/USDT"},
    "usdc_usdt": {"venue": "binance", "symbol": "USDC/USDT"},
}


def make_settings(**overrides: Any) -> PreprocessConfig:
    base: dict[str, Any] = {
        "currencies": ["TRY"],
        "selection": {},
        "flags": {},
        "aux": AUX,
        "max_age_days": {"ccxt": 3},
    }
    return PreprocessConfig.model_validate({**base, **overrides})


def candles(venue: str, symbol: str, first: int = 1, last: int = 31) -> pd.DataFrame:
    """Świece dzienne w styczniu 2026; close = 100 + dzień miesiąca (widać, która świeca)."""
    base, quote = symbol.split("/")
    opened = [pd.Timestamp(2026, 1, d, tz="UTC") for d in range(first, last + 1)]
    closes = [100.0 + t.day for t in opened]
    return pd.DataFrame(
        {
            "venue": venue, "symbol": symbol, "base": base, "quote": quote,
            "open_time_utc": opened,
            "available_at_utc": [t + pd.Timedelta(days=1) for t in opened],
            "open": closes, "high": closes, "low": closes, "close": closes, "volume": 1.0,
        }
    )  # fmt: skip


def crypto_frame(first: int = 1) -> pd.DataFrame:
    parts = [
        candles("binance", "USDT/TRY", first),
        candles("okx", "USDT/TRY", first),
        candles("bitfinex", "USDT/USD", first),
        candles("binance", "BTC/USDT", first),
        candles("binance", "USDC/USDT", first),
    ]
    markets = pd.DataFrame(columns=["venue", "symbol", "active"])
    flags = make_settings().flags
    return standardize_crypto(
        pd.concat(parts), markets, flags, last_day=date(2026, 1, 31), stale_days=3
    )


def fx_frame(skip: list[str] | None = None) -> pd.DataFrame:
    skipped = skip or []
    days = [d for d in pd.bdate_range("2026-01-02", "2026-01-30") if str(d.date()) not in skipped]
    closes = [30.0 + i * 0.1 for i in range(len(days))]
    raw = pd.DataFrame(
        {
            "pair": "USDTRY",
            "date": days,
            "open": 30.0,
            "high": [c + 1.0 for c in closes],  # zakres dnia d: wyraźnie rozróżnialny po dniach
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "available_at_utc": [pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=1) for d in days],
        }
    )
    return standardize_fx(raw, make_settings().flags)


def reference_frame() -> pd.DataFrame:
    days = list(pd.bdate_range("2026-01-02", "2026-01-30"))
    raw = pd.DataFrame(
        {
            "series_id": "VIXCLS",
            "date": days,
            "value": [float(d.day) for d in days],
            "available_at_utc": [pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=2) for d in days],
        }
    )
    return standardize_reference({"fred": raw}, make_settings().flags)


def build(settings: PreprocessConfig | None = None, **kwargs: Any) -> pd.DataFrame:
    settings = settings or make_settings()
    args: dict[str, Any] = {
        "currency": "TRY",
        "pair": "USDTRY",
        "primary": ("binance", "USDT/TRY"),
        "secondary": ("okx", "USDT/TRY"),
        "fx": fx_frame(),
        "crypto": crypto_frame(),
        "reference": reference_frame(),
        "settings": settings,
        "last_day": date(2026, 1, 30),
    }
    args.update(kwargs)
    return build_currency_panel(**args)


def row(panel: pd.DataFrame, day: str) -> pd.Series:
    return panel[panel["date"] == pd.Timestamp(day)].iloc[0]


def test_decision_at_midnight_uses_previous_days_candle() -> None:
    panel = build()
    # origin 14.01 00:00 UTC: świeca z 13.01 właśnie się zamknęła, a ta z 14.01 trwa
    assert row(panel, "2026-01-14")["cr_lc_close"] == 113.0
    assert row(panel, "2026-01-14")["cr_lc_age_d"] == 0.0
    assert row(panel, "2026-01-14")["cr2_close"] == 113.0


def test_monday_decision_sees_weekend_crypto() -> None:
    assert row(build(), "2026-01-12")["cr_lc_close"] == 111.0  # niedziela 11.01


def test_strict_variant_adds_one_more_day_of_lag() -> None:
    strict = build(make_settings(crypto_extra_lag_days=1))
    assert row(strict, "2026-01-14")["cr_lc_close"] == 112.0
    assert row(strict, "2026-01-14")["cr_lc_age_d"] == 1.0


def test_reference_uses_publication_lag_and_reports_age() -> None:
    day = row(build(), "2026-01-12")  # poniedziałek
    assert day["fred_vixcls"] == 9.0  # piątek 9.01 opublikowany w niedzielę 11.01
    assert day["fred_vixcls_age_d"] == 1.0


def test_weekly_release_gives_the_latest_of_the_days_published_together() -> None:
    days = pd.bdate_range("2026-01-05", "2026-01-30")
    monday_after = days + pd.to_timedelta(8 - days.day_of_week, unit="D")  # wtorek 00:00 UTC
    raw = pd.DataFrame(
        {
            "series_id": "DTWEXEMEGS", "date": days, "value": [float(d.day) for d in days],
            "available_at_utc": monday_after.tz_localize("UTC"),
        }
    ).sample(frac=1, random_state=1)  # fmt: skip
    reference = standardize_reference({"fred": raw}, make_settings().flags)
    shuffled = reference.sample(frac=1, random_state=2)
    panel = build(reference=shuffled)
    assert row(panel, "2026-01-13")["fred_dtwexemegs"] == 9.0  # piątek 9.01, nie poniedziałek 5.01
    assert row(panel, "2026-01-19")["fred_dtwexemegs"] == 9.0
    assert row(panel, "2026-01-20")["fred_dtwexemegs"] == 16.0


def test_fx_is_the_value_of_the_decision_date_and_missing_days_stay_missing() -> None:
    panel = build(fx=fx_frame(skip=["2026-01-14"]))
    assert row(panel, "2026-01-14")["currency"] == "TRY"
    assert pd.isna(row(panel, "2026-01-14")["fx"])
    assert not pd.isna(row(panel, "2026-01-15")["fx"])


def test_invariants_hold_no_observation_is_newer_than_the_decision() -> None:
    violations = panel_violations(build())
    assert sum(violations.values()) == 0
    assert any(key.endswith(">origin") for key in violations)


def test_panel_is_invariant_to_data_after_the_cutoff() -> None:
    full = build()
    cutoff = pd.Timestamp("2026-01-20", tz="UTC")
    early = build(cutoff=cutoff)
    expected = full[full["origin_utc"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, expected)


def test_panel_is_not_trimmed_and_flags_missing_crypto() -> None:
    panel = build(crypto=crypto_frame(first=8))
    assert panel["date"].min() == pd.Timestamp("2026-01-02")  # pierwszy kurs waluty
    early = panel[panel["date"] <= pd.Timestamp("2026-01-08")]
    assert not early["has_crypto"].any()
    assert early["cr_lc_close"].isna().all()
    assert panel.loc[
        panel["date"] == pd.Timestamp("2026-01-09"), "has_crypto"
    ].all()  # świeca z 8.01


def test_bad_ticks_are_dropped_from_the_fx_series() -> None:
    days = pd.bdate_range("2026-01-05", periods=6)
    closes = [30.0, 30.1, 20.0, 30.2, 30.3, 30.4]
    raw = pd.DataFrame(
        {
            "pair": "USDTRY",
            "date": days,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "available_at_utc": [pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=1) for d in days],
        }
    )
    panel = build(fx=standardize_fx(raw, make_settings().flags))
    assert pd.isna(row(panel, "2026-01-07")["fx"])  # błędne notowanie pominięte
    assert row(panel, "2026-01-08")["fx"] == pytest.approx(30.2)


def test_fx_range_is_the_last_completed_bar_not_the_decision_day() -> None:
    audited = make_settings(audited_currencies=["TRY"])
    panel = build(audited, fx=fx_frame(skip=["2026-01-13"]))  # 13.01: święto bez notowania
    wed = row(panel, "2026-01-14")  # poprzedni bar to 12.01 (close 30.0 + 0.1 * 6 = 30.6)
    assert wed["fx"] == pytest.approx(30.7)
    assert wed["fx_prev_high"] == pytest.approx(31.6)  # high z 12.01, nie z 14.01
    assert wed["fx_prev_low"] == pytest.approx(29.6)


def test_unaudited_currency_gets_the_range_of_two_bars_back() -> None:
    panel = build(fx=fx_frame(skip=["2026-01-13"]))  # audited_currencies puste
    wed = row(panel, "2026-01-14")  # dwa bary wstecz: 09.01 (close 30.0 + 0.1 * 5 = 30.5)
    assert wed["fx_prev_high"] == pytest.approx(31.5)
    assert wed["fx_prev_low"] == pytest.approx(29.5)


def test_panel_carries_ranges_for_volatility_features() -> None:
    panel = build()
    for column in ("fx_prev_high", "fx_prev_low", "cr_lc_high", "cr_lc_low"):
        assert column in panel.columns
    assert row(panel, "2026-01-14")["cr_lc_high"] == 113.0
    # zakres z tej samej doby opisuje przyszłość względem decyzji: nie ma go w panelu
    assert "fx_high" not in panel.columns and "fx_low" not in panel.columns


def ended_primary() -> pd.DataFrame:
    """Giełda główna wycofuje parę po 14.01, a dodatkowa notuje dalej, o 1 drożej."""
    crypto = crypto_frame()
    crypto.loc[(crypto["venue"] == "okx") & (crypto["symbol"] == "USDT/TRY"), "close"] += 1.0
    main = (crypto["venue"] == "binance") & (crypto["symbol"] == "USDT/TRY")
    return crypto[~(main & (crypto["date"] > pd.Timestamp("2026-01-14", tz="UTC")))]


def test_values_older_than_max_age_are_masked_but_age_stays_visible() -> None:
    panel = build(crypto=ended_primary(), secondary=None)
    assert row(panel, "2026-01-15")["cr_lc_close"] == 114.0  # świeca z 14.01, wiek 0
    stale = row(panel, "2026-01-26")  # ostatnia świeca z 14.01: wiek ponad 3 dni
    assert pd.isna(stale["cr_lc_close"]) and pd.isna(stale["cr_lc_venue"])
    assert stale["cr_lc_age_d"] > 3 and not stale["has_crypto"]


def test_secondary_venue_takes_over_when_the_primary_one_goes_silent() -> None:
    panel = build(crypto=ended_primary())
    waiting = row(panel, "2026-01-16")  # główna milczy dopiero od doby: jej cena wciąż obowiązuje
    assert (waiting["cr_lc_venue"], waiting["cr_lc_close"]) == ("binance", 114.0)
    replaced = row(panel, "2026-01-26")  # świeca okx z 25.01
    assert (replaced["cr_lc_venue"], replaced["cr_lc_close"]) == ("okx", 126.0)
    assert replaced["cr_lc_high"] == 125.0 and replaced["cr_lc_age_d"] == 0.0
    assert pd.isna(replaced["cr2_close"])  # nie ma już drugiej giełdy do porównania
    assert sum(panel_violations(panel).values()) == 0


def test_switch_to_the_secondary_venue_does_not_depend_on_later_data() -> None:
    cutoff = pd.Timestamp("2026-01-20", tz="UTC")
    full = build(crypto=ended_primary())
    early = build(crypto=ended_primary(), cutoff=cutoff)
    expected = full[full["origin_utc"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, expected)


def test_without_secondary_there_are_no_secondary_columns() -> None:
    panel = build(secondary=None)
    assert not any(column.startswith("cr2_") for column in panel.columns)


VENUES = [("binance", "USDT/TRY"), ("okx", "USDT/TRY")]


def test_consensus_is_median_of_venues_with_dispersion() -> None:
    crypto = crypto_frame()
    crypto.loc[crypto["venue"] == "okx", "close"] += 2.0  # okx drożej o 2
    day = row(build(crypto=crypto, consensus=VENUES), "2026-01-14")
    assert day["cr_cons_n"] == 2.0
    assert day["cr_cons_close"] == pytest.approx(114.0)  # mediana 113 i 115
    assert day["cr_cons_disp"] > 0


def test_consensus_needs_min_venues() -> None:
    day = row(build(consensus=VENUES[:1]), "2026-01-14")
    assert day["cr_cons_n"] == 1.0
    assert pd.isna(day["cr_cons_close"]) and pd.isna(day["cr_cons_disp"])
    alone = build(make_settings(consensus={"min_venues": 1}), consensus=VENUES[:1])
    assert row(alone, "2026-01-14")["cr_cons_close"] == 113.0


def test_consensus_skips_venue_with_stale_candles() -> None:
    crypto = crypto_frame()
    crypto = crypto[~((crypto["venue"] == "okx") & (crypto["open_time_utc"].dt.day > 10))]
    day = row(build(crypto=crypto, consensus=VENUES), "2026-01-20")
    assert day["cr_cons_n"] == 1.0  # świece okx starsze niż max_age_days są maskowane
    assert pd.isna(day["cr_cons_close"])


def test_consensus_ignores_future_data() -> None:
    full = build(consensus=VENUES)
    cut = pd.Timestamp("2026-01-14", tz="UTC")
    early = build(consensus=VENUES, cutoff=cut)
    cols = ["cr_cons_close", "cr_cons_n", "cr_cons_disp"]
    pd.testing.assert_frame_equal(
        early[cols].reset_index(drop=True),
        full[full["origin_utc"] <= cut][cols].reset_index(drop=True),
    )
