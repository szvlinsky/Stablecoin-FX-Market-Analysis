import pandas as pd
import pytest

from fxstable.preprocessing.validate import (
    PreprocessingError,
    check_order,
    check_unique,
    check_utc,
    panel_violations,
    raise_on,
)


def test_unique_check_counts_duplicated_keys() -> None:
    frame = pd.DataFrame({"s": ["a", "a", "a"], "t": [1, 3, 2]})
    assert check_unique(frame, ["s", "t"], "x") == []
    duplicated = pd.concat([frame, frame.iloc[:1]])
    assert "1 zduplikowanych" in check_unique(duplicated, ["s", "t"], "x")[0]


def test_utc_check_flags_naive_timestamps() -> None:
    frame = pd.DataFrame(
        {
            "naive": pd.to_datetime(["2026-01-01"]),
            "ok": pd.to_datetime(["2026-01-01"], utc=True),
        }
    )
    assert "naive" in check_utc(frame, ["naive", "ok"], "x")[0]


def test_order_check_counts_values_known_before_they_were_quoted() -> None:
    start = pd.date_range("2026-01-05", periods=3, tz="UTC")
    end = start + pd.Timedelta(hours=1)
    frame = pd.DataFrame({"from": start, "to": end, "known": end})
    assert check_order(frame, ["from", "to", "known"], "x") == []
    frame.loc[1, "known"] = start[0]
    assert "1 wierszy" in check_order(frame, ["from", "to", "known"], "x")[0]


def test_raise_on_collects_violations() -> None:
    raise_on([])
    with pytest.raises(PreprocessingError, match="a; b"):
        raise_on(["a", "b"])


def test_panel_violations_detect_future_observation_and_negative_age() -> None:
    origin = pd.Timestamp("2026-01-05", tz="UTC")
    panel = pd.DataFrame(
        {
            "currency": ["TRY", "TRY"],
            "date": [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")],
            "origin_utc": [origin, origin + pd.Timedelta(days=1)],
            "x_avail": [origin + pd.Timedelta(hours=1), origin],
            "x_age_d": [-0.04, 1.0],
        }
    )
    violations = panel_violations(panel)
    assert violations["x_avail>origin"] == 1
    assert violations["x_age_d<0"] == 1
    assert violations["duplicated_currency_date"] == 0
