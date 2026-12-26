import pandas as pd

from fxstable.preprocessing.validate import panel_violations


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
