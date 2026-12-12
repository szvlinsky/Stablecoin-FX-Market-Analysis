"""Ciagla os czasu UTC, kontrola available_at_utc oraz flagi brakow dla warstwy processed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Any

import pandas as pd

UTC = UTC


@dataclass(frozen=True)
class AlignmentSpec:
    start_date: date
    end_date: date
    max_ffill_days: int
    enforce_available_at_utc: bool = True


def day_end_utc(day: date) -> datetime:
    """Koniec dnia kalendarzowego w UTC."""
    return datetime.combine(day, time.max, tzinfo=UTC)


def build_continuous_grid(start_date: date, end_date: date) -> pd.DatetimeIndex:
    """Ciagla dzienna os dni kalendarzowych w UTC (7 dni w tygodniu)."""
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) < start_date ({start_date})")
    return pd.DatetimeIndex(
        pd.date_range(start=start_date, end=end_date, freq="D", name="date")
    ).as_unit("ns")


def align_series_to_utc_grid(
    records: Sequence[dict[str, Any]],
    *,
    date_col: str,
    value_cols: Sequence[str],
    spec: AlignmentSpec,
    available_col: str = "available_at_utc",
) -> pd.DataFrame:
    """Wyrownuje serie do ciaglej osi UTC z flagami brakow i imputacji."""
    grid = build_continuous_grid(spec.start_date, spec.end_date)
    out = pd.DataFrame(index=grid)

    if not records:
        for col in value_cols:
            out[col] = pd.Series(float("nan"), index=grid, dtype="float64")
        out["is_observed"] = False
        out["is_imputed"] = False
        out["days_since_obs"] = pd.Series(pd.NA, index=grid, dtype="Int64")
        return out

    df = pd.DataFrame.from_records(list(records))
    obs_ts = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    df["_obs_day"] = obs_ts.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    df = df[df["_obs_day"].notna()]

    if spec.enforce_available_at_utc and available_col in df.columns:
        avail_utc = pd.to_datetime(df[available_col], utc=True, errors="coerce")
        # Dopuszczamy publikacje do konca nastepnego dnia UTC (np. po zamknieciu sesji/notowan)
        cutoff_utc = pd.Series(
            [day_end_utc(d) + pd.Timedelta(days=1) for d in df["_obs_day"].dt.date],
            index=df.index,
        )
        valid_avail = avail_utc.isna() | (avail_utc <= cutoff_utc)
        df = df[valid_avail]

    df = df[(df["_obs_day"] >= grid[0]) & (df["_obs_day"] <= grid[-1])]
    df = df.sort_values("_obs_day").drop_duplicates(subset=["_obs_day"], keep="last")
    df = df.set_index("_obs_day")
    df.index = pd.DatetimeIndex(df.index).as_unit("ns")

    for col in value_cols:
        if col in df.columns:
            series_num = pd.to_numeric(df[col], errors="coerce").reindex(grid)
            out[col] = series_num.astype("float64")
        else:
            out[col] = pd.Series(float("nan"), index=grid, dtype="float64")

    value_list = list(value_cols)
    observed_mask = out[value_list].notna().any(axis=1)
    out["is_observed"] = observed_mask

    obs_dates = pd.Series(
        [d if obs else pd.NaT for d, obs in zip(grid, observed_mask, strict=True)],
        index=grid,
    )
    last_obs_date = obs_dates.ffill()
    days_since = (pd.Series(grid, index=grid) - last_obs_date).dt.days
    days_col = pd.Series(pd.NA, index=out.index, dtype="Int64")
    valid_mask = last_obs_date.notna()
    days_col.loc[valid_mask] = days_since.loc[valid_mask].astype("Int64")
    out["days_since_obs"] = days_col

    if spec.max_ffill_days > 0:
        for col in value_list:
            out[col] = out[col].ffill(limit=spec.max_ffill_days)

    imputed_mask = (~out["is_observed"]) & out[value_list].notna().any(axis=1)
    out["is_imputed"] = imputed_mask

    return out
