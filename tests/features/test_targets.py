import numpy as np
import pandas as pd
import pytest

from fxstable.features.targets import add_targets, max_calendar_span


def frame(levels: list[float], start: str = "2026-01-05") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(levels))
    return pd.DataFrame({"date": dates, "lvl": levels})


def test_calendar_span_allows_weekends_and_holidays_but_not_gaps() -> None:
    assert max_calendar_span(1) == 6
    assert max_calendar_span(5) == 11
    assert max_calendar_span(21) == 34


def test_return_target_is_the_log_change_over_h_rows_and_ends_with_nans() -> None:
    out = add_targets(frame([100.0, 110.0, 121.0, 133.1, 146.41, 161.05]), [1, 2], [])
    assert out["y1"].iloc[0] == pytest.approx(np.log(1.1))
    assert out["y2"].iloc[0] == pytest.approx(np.log(1.21))
    assert out["y1"].isna().tolist()[-1:] == [True]  # brak przyszłości
    assert out["y2"].isna().tolist()[-2:] == [True, True]
    assert out["end2"].iloc[0] == pd.Timestamp("2026-01-07")


def test_volatility_target_is_the_mean_absolute_return_of_the_next_h_rows() -> None:
    out = add_targets(frame([100.0, 110.0, 99.0, 99.0, 108.9]), [2], [2])
    expected = (abs(np.log(110 / 100)) + abs(np.log(99 / 110))) / 2  # t+1 i t+2
    assert out["v2"].iloc[0] == pytest.approx(expected)
    assert "v1" not in out


def test_target_is_empty_when_the_window_crosses_a_gap_in_the_data() -> None:
    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-02-20", "2026-02-23"])
    out = add_targets(pd.DataFrame({"date": dates, "lvl": [1.0, 1.1, 1.2, 1.3]}), [1], [])
    assert out["y1"].isna().tolist() == [False, True, False, True]  # 6.01 -> 20.02 to dziura
