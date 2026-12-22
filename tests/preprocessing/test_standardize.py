from datetime import date

import numpy as np
import pandas as pd
import pytest

from fxstable.preprocessing import standardize
from fxstable.preprocessing.settings import FlagsConfig
from fxstable.preprocessing.standardize import (
    standardize_crypto,
    standardize_fx,
    standardize_reference,
)

END = date(2026, 12, 4)
FLAGS = FlagsConfig.model_validate({})
STALE = 3  # max_age_days.ccxt: ostatnia świeca starsza niż tyle dni = seria zakończona


@pytest.fixture(autouse=True)
def venue_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fakty o giełdach (stałe w kodzie) zawężone do skali testu."""
    monkeypatch.setattr(standardize, "HISTORY_CAP_DAYS", {"kraken": 5})
    monkeypatch.setattr(standardize, "UNVERIFIED_VOLUME_VENUES", frozenset({"foxbit"}))


def candles(
    venue: str,
    symbol: str,
    days: list[int],
    *,
    hour: int = 0,
    volume: float = 1.0,
    closes: list[float] | None = None,
    year: int = 2026,
    month: int = 11,
) -> pd.DataFrame:
    base, quote = symbol.split("/")
    opened = [pd.Timestamp(year, month, d, hour, tz="UTC") for d in days]
    closes = closes or [1.0 + 0.001 * i for i in range(len(days))]
    return pd.DataFrame(
        {
            "venue": venue,
            "symbol": symbol,
            "base": base,
            "quote": quote,
            "open_time_utc": opened,
            "available_at_utc": [t + pd.Timedelta(days=1) for t in opened],
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": volume,
        }
    )


NO_MARKETS = pd.DataFrame(columns=["venue", "symbol", "active"])


def test_gap_splits_series_into_segments_and_blanks_return() -> None:
    frame = candles("binance", "USDT/TRY", [1, 2, 3, 20, 21])
    out = standardize_crypto(frame, NO_MARKETS, FLAGS, last_day=END, stale_days=STALE)
    assert out["segment_id"].tolist() == [0, 0, 0, 1, 1]
    assert out["gap_days"].tolist()[3] == 17
    assert np.isnan(out["ret_log"].iloc[3])
    assert out["ret_log"].iloc[1] == np.log(1.001 / 1.0)


def test_zero_volume_and_price_jump_are_flagged_not_corrected() -> None:
    frame = candles("binance", "USDT/ARS", [1, 2, 3], closes=[1.0, 1.3, 1.3])
    frame.loc[2, "volume"] = 0.0
    out = standardize_crypto(frame, NO_MARKETS, FLAGS, last_day=END, stale_days=STALE)
    assert out["price_jump"].tolist() == [False, True, False]
    assert out["zero_volume"].tolist() == [False, False, True]
    assert out["close"].tolist() == [1.0, 1.3, 1.3]


def test_series_with_non_midnight_open_is_not_utc_aligned() -> None:
    out = standardize_crypto(
        pd.concat(
            [candles("bitso", "USDT/MXN", [1, 2], hour=6), candles("binance", "USDT/MXN", [1, 2])]
        ),
        NO_MARKETS,
        FLAGS,
        last_day=END,
        stale_days=STALE,
    )
    by_venue = out.groupby("venue")["utc_aligned"].all()
    assert not by_venue["bitso"]
    assert by_venue["binance"]


def test_history_cap_units_and_delisting_flags() -> None:
    markets = pd.DataFrame({"venue": ["binance"], "symbol": ["USDT/NGN"], "active": [False]})
    frames = pd.concat(
        [
            candles("kraken", "USDT/USD", [1, 2, 3, 4, 5]),
            candles("binance", "USDT/USD", [1, 2, 3, 4, 5, 6]),
            candles("foxbit", "USDT/BRL", [1, 2]),
            candles("binance", "USDT/NGN", [29, 30]),
            candles("okx", "USDT/EUR", [1, 2]),
            candles("okx", "USDT/GBP", [2, 3], month=12),
        ]
    )
    out = (
        standardize_crypto(frames, markets, FLAGS, last_day=END, stale_days=STALE)
        .groupby(["venue", "symbol"])
        .first()
    )
    assert out.loc[("kraken", "USDT/USD"), "history_capped"]
    assert not out.loc[("binance", "USDT/USD"), "history_capped"]
    assert not out.loc[("foxbit", "USDT/BRL"), "volume_units_verified"]
    assert out.loc[("binance", "USDT/NGN"), "delisted"]  # nieaktywna w migawce rynków
    assert out.loc[("okx", "USDT/EUR"), "delisted"]  # seria zakończona przed końcem próby
    assert not out.loc[("okx", "USDT/GBP"), "delisted"]


def fx_raw(pair: str, dates: list[str], closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pair": pair,
            "date": pd.to_datetime(dates),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "available_at_utc": [pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=1) for d in dates],
        }
    )


def test_fx_snapshot_is_utc_midnight_all_year() -> None:
    frame = fx_raw("USDTRY", ["2026-01-15", "2026-07-15"], [30.0, 31.0])
    out = standardize_fx(frame, FLAGS)
    assert out["snapshot_utc"].iloc[0] == pd.Timestamp("2026-01-15 00:00", tz="UTC")
    assert out["snapshot_utc"].iloc[1] == pd.Timestamp("2026-07-15 00:00", tz="UTC")


def test_fx_flags_round_trip_spikes_as_bad_ticks_but_not_level_shifts() -> None:
    dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12"]
    spike = standardize_fx(fx_raw("USDZAR", dates, [18.0, 18.1, 14.9, 18.1, 18.2, 18.2]), FLAGS)
    assert spike["bad_tick"].tolist() == [False, False, True, False, False, False]
    shift = standardize_fx(
        fx_raw("USDARS", dates, [100.0, 100.0, 150.0, 150.0, 151.0, 151.0]), FLAGS
    )
    assert shift["jump"].any()
    assert not shift["bad_tick"].any()  # dewaluacja (zmiana poziomu) nie jest błędem


def test_fx_flags_stale_quotes_and_jumps_and_dedupes() -> None:
    frame = pd.concat(
        [
            fx_raw("USDARS", ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"],
                   [100.0, 100.0, 120.0, 120.5]),
            fx_raw("USDARS", ["2026-01-08"], [121.0]),  # duplikat daty: wygrywa ostatni
        ]
    )  # fmt: skip
    out = standardize_fx(frame, FLAGS)
    assert len(out) == 4
    assert out["stale_quote"].tolist() == [False, True, False, False]
    assert out["jump"].tolist() == [False, False, True, False]
    assert out["close"].iloc[-1] == 121.0


def test_reference_names_flags_and_bluelytics_midpoint() -> None:
    avail = pd.Timestamp("2026-02-01", tz="UTC")
    frames = {
        "yahoo_market": pd.DataFrame(
            {"series": "BRENT", "date": pd.to_datetime(["2026-01-05", "2026-01-06"]),
             "close": [80.0, 100.0], "available_at_utc": avail}
        ),
        "fred": pd.DataFrame(
            {"series_id": "VIXCLS", "date": pd.to_datetime(["2026-01-05", "2026-01-06"]),
             "value": [10.0, 20.0], "available_at_utc": avail}
        ),
        "bluelytics": pd.DataFrame(
            {"rate_type": "blue", "date": pd.to_datetime(["2026-01-05"]),
             "value_buy": [1000.0], "value_sell": [1100.0], "available_at_utc": avail}
        ),
    }  # fmt: skip
    frames["fear_greed"] = pd.DataFrame(
        {"date": pd.to_datetime(["2026-01-05"]), "value": [30.0], "available_at_utc": avail}
    )
    frames["bis_policy_rates"] = pd.DataFrame(
        {"area": "TR", "date": pd.to_datetime(["2026-01-05"]), "value": [38.0],
         "available_at_utc": avail}
    )  # fmt: skip
    out = standardize_reference(frames, FLAGS).set_index(["name", "date"])
    assert out.loc[("bis_tr", pd.Timestamp("2026-01-05")), "value"] == 38.0
    assert out.loc[("fear_greed_index", pd.Timestamp("2026-01-05")), "value"] == 30.0
    assert out.loc[("bluelytics_blue", pd.Timestamp("2026-01-05")), "value"] == 1050.0
    assert out.loc[("yahoo_market_brent", pd.Timestamp("2026-01-06")), "jump"]
    assert not out.loc[("fred_vixcls", pd.Timestamp("2026-01-06")), "jump"]  # tylko kontrakty
    assert set(out.reset_index()["name"]) == {
        "yahoo_market_brent",
        "fred_vixcls",
        "bluelytics_blue",
        "fear_greed_index",
        "bis_tr",
    }


def test_reference_without_inputs_is_empty_with_schema() -> None:
    out = standardize_reference({}, FLAGS)
    assert out.empty
    assert "available_at_utc" in out.columns


def test_reference_missing_values_do_not_hide_the_last_known_rate() -> None:
    days = pd.to_datetime(["2026-01-09", "2026-01-10"])  # piątek i sobota
    raw = pd.DataFrame(
        {
            "area": "TR", "date": days, "value": [38.0, float("nan")],
            "available_at_utc": days.tz_localize("UTC") + pd.Timedelta(days=1),
        }
    )  # fmt: skip
    out = standardize_reference({"bis_policy_rates": raw}, FlagsConfig())
    assert list(out["value"]) == [38.0]
