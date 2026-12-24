import numpy as np
import pandas as pd
import pytest

from fxstable.features.ops import excess, known_at, median_known_between, safe_log

HOUR = pd.Timedelta(hours=1)
PRICES = pd.Series(
    [1.0, 2.0, 3.0, 4.0], index=pd.date_range("2024-01-01 01:00", periods=4, freq="h", tz="UTC")
)  # indeks: koniec świecy, czyli chwila, od której cena jest znana


def moments(*texts: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(f"2024-01-01 {t}", tz="UTC") for t in texts])


def test_known_at_never_returns_a_price_from_the_future() -> None:
    found = known_at(PRICES, moments("00:30", "02:00", "02:59", "09:00"))
    assert np.isnan(found.iloc[0])  # przed pierwszą ceną: brak, a nie ostatnia cena serii
    assert found.iloc[1:].tolist() == [2.0, 2.0, 4.0]


def test_known_at_drops_prices_older_than_the_limit() -> None:
    found = known_at(PRICES, moments("05:00", "06:30"), 2 * HOUR)
    assert found.iloc[0] == 4.0 and np.isnan(found.iloc[1])


def test_known_at_uses_the_last_of_duplicated_moments_and_skips_missing() -> None:
    prices = pd.Series([1.0, 5.0, np.nan], index=moments("01:00", "01:00", "02:00"))
    assert known_at(prices, moments("03:00")).tolist() == [5.0]


def test_median_between_covers_the_window_and_falls_back_to_the_last_known_price() -> None:
    start, end = moments("02:00", "03:30", "07:30"), moments("03:30", "03:45", "07:45")
    out = median_known_between(PRICES, start, end, 2 * HOUR)
    assert out.iloc[0] == pytest.approx(2.5)  # ceny znane o 2:00 i 3:00
    assert out.iloc[1] == 3.0  # w oknie nic nowego: ostatnia znana
    assert np.isnan(out.iloc[2])  # ostatnia cena ma już ponad 2 godziny


def test_one_broken_trade_does_not_move_the_price_from_the_window() -> None:
    broken = PRICES.copy()
    broken.iloc[1] = 1e6
    out = median_known_between(broken, moments("01:00"), moments("04:00"), HOUR)
    assert out.iloc[0] == pytest.approx(3.5)  # mediana z 1, 1 000 000, 3 i 4


def test_excess_compares_with_previous_values_only() -> None:
    series = pd.Series([1.0, 3.0, 5.0, 100.0])
    out = excess(series, 2, min_periods=2)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2:].tolist() == [5.0 - 2.0, 100.0 - 4.0]


def test_safe_log_turns_non_positive_values_into_missing() -> None:
    assert safe_log(pd.Series([1.0, 0.0, -2.0])).isna().tolist() == [False, True, True]
