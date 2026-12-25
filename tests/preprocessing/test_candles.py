import pandas as pd

from fxstable.preprocessing.candles import utc_daily


def rows(venue: str, timeframe: str, opened: pd.DatetimeIndex, closes: list[float]) -> pd.DataFrame:
    step = pd.Timedelta(days=1) if timeframe == "1d" else pd.Timedelta(hours=1)
    return pd.DataFrame(
        {
            "venue": venue, "symbol": "USDT/MXN", "base": "USDT", "quote": "MXN",
            "timeframe": timeframe, "open_time_utc": opened, "available_at_utc": opened + step,
            "open": closes, "high": [c + 1 for c in closes], "low": [c - 1 for c in closes],
            "close": closes, "volume": 1.0,
        }
    )  # fmt: skip


SHIFTED = rows("bitso", "1d", pd.date_range("2026-01-04 06:00", periods=3, tz="UTC"), [1, 2, 3])
PLAIN = rows("binance", "1d", pd.date_range("2026-01-04", periods=3, tz="UTC"), [7, 8, 9])


def test_hours_replace_the_shifted_daily_candles_and_close_at_midnight_utc() -> None:
    opened = pd.date_range("2026-01-05", periods=48, freq="h", tz="UTC")
    hours = rows("bitso", "1h", opened, [float(i) for i in range(48)])
    out = utc_daily(pd.concat([SHIFTED, PLAIN, hours]))
    bitso = out[out["venue"] == "bitso"].reset_index(drop=True)
    assert list(bitso["close"]) == [23.0, 47.0]  # cena z ostatniej godziny doby UTC
    assert list(bitso["open"]) == [0.0, 24.0]
    assert (bitso["high"][0], bitso["low"][0], bitso["volume"][0]) == (24.0, -1.0, 24.0)
    assert bitso["available_at_utc"][0] == pd.Timestamp("2026-01-06", tz="UTC")
    assert list(out.loc[out["venue"] == "binance", "close"]) == [7, 8, 9]
    assert set(out["timeframe"]) == {"1d"}


def test_day_without_a_price_near_midnight_is_dropped() -> None:
    opened = pd.date_range("2026-01-05", periods=15, freq="h", tz="UTC")
    assert utc_daily(rows("bitso", "1h", opened, [1.0] * 15)).empty


def test_hours_never_replace_daily_candles_that_already_close_at_midnight_utc() -> None:
    opened = pd.date_range("2026-01-04", periods=48, freq="h", tz="UTC")
    hours = rows("binance", "1h", opened, [1.0] * 48)  # godziny pobrane do testów pory notowań
    out = utc_daily(pd.concat([PLAIN, hours]))
    assert list(out["close"]) == [7, 8, 9]


def test_series_without_hours_are_unchanged() -> None:
    pd.testing.assert_frame_equal(utc_daily(SHIFTED), SHIFTED)
    assert utc_daily(pd.DataFrame()).empty
