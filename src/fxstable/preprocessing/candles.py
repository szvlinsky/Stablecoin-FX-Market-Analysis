"""Świece dobowe w dobie UTC: giełdy z inną dobą są składane ze świec godzinowych."""

from __future__ import annotations

import pandas as pd

DAILY, HOURLY = "1d", "1h"
LAST_HOUR_MIN = 20  # doba bez świecy od 20:00 UTC nie ma ceny bliskiej północy: pomijamy ją
SERIES = ["venue", "symbol"]


def utc_daily(candles: pd.DataFrame) -> pd.DataFrame:
    """Zwraca świece 1d; serie, których doba nie zaczyna się o 00:00 UTC, składa z godzin.

    Doba Bitso kończy się o 06:00 UTC, a Bithumb o 15:00, więc o 00:00 UTC ostatnia zamknięta
    świeca dzienna ma tam 18 i 9 godzin. Premia liczona z takiej ceny mierzy ruch kursu z tego
    czasu, a nie rynek stablecoina. Świec obu rodzajów nie mieszamy w jednej serii, a serie
    z dobą UTC zostają bez zmian, nawet gdy w raw są też ich godziny (dane do testów godzin).
    """
    if candles.empty:
        return candles
    daily = candles[candles["timeframe"] == DAILY]
    hourly = candles[candles["timeframe"] == HOURLY].sort_values([*SERIES, "open_time_utc"])
    shifted = daily.assign(hour=daily["open_time_utc"].dt.hour).groupby(SERIES)["hour"].max()
    in_utc = shifted[shifted == 0].index
    hourly = hourly[~pd.MultiIndex.from_frame(hourly[SERIES]).isin(in_utc)]
    if hourly.empty:
        return daily.reset_index(drop=True)
    day = hourly["open_time_utc"].dt.floor("D").rename("day")
    built = (
        hourly.assign(last_hour=hourly["open_time_utc"].dt.hour)
        .groupby([*SERIES, "base", "quote", day])
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            last_hour=("last_hour", "last"),
        )
        .reset_index()
        .rename(columns={"day": "open_time_utc"})
    )
    built = built[built["last_hour"] >= LAST_HOUR_MIN].drop(columns="last_hour")
    built["timeframe"] = DAILY
    built["available_at_utc"] = built["open_time_utc"] + pd.Timedelta(days=1)
    replaced = pd.MultiIndex.from_frame(daily[SERIES]).isin(
        pd.MultiIndex.from_frame(hourly[SERIES].drop_duplicates())
    )
    return pd.concat([daily[~replaced], built], ignore_index=True)
