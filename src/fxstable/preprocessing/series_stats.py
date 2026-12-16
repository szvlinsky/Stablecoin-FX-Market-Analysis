"""Statystyki jakości serii ccxt (jedna linia na giełdę i parę) liczone z raw w oknie próby."""

from __future__ import annotations

from datetime import date

import pandas as pd

STATS_COLUMNS = [
    "venue", "symbol", "base", "quote", "active", "first_day", "last_day", "n_obs",
    "history_days", "missing_share", "longest_gap_days", "zero_volume_share",
    "open_hour_max", "vol_median",
]  # fmt: skip


def compute_series_stats(
    candles: pd.DataFrame, markets: pd.DataFrame, window_start: date, window_end: date
) -> pd.DataFrame:
    """Zakres, luki, udział dni bez obrotu, godzina otwarcia i płynność każdej serii.

    Liczone wyłącznie ze świec z okna [window_start, window_end]: dane po końcu próby nie
    wpływają na wybór serii. vol_median to mediana dziennego wolumenu w oknie (jednostki
    stablecoina, ok. USD). Flaga active pochodzi z migawki rynków (NA, gdy brak informacji).
    """
    days_all = candles["open_time_utc"].dt.floor("D")
    inside = (days_all >= pd.Timestamp(window_start, tz="UTC")) & (
        days_all <= pd.Timestamp(window_end, tz="UTC")
    )
    rows: list[dict[str, object]] = []
    for (venue, symbol), part in candles[inside].groupby(["venue", "symbol"], sort=True):
        part = part.sort_values("open_time_utc")
        days = part["open_time_utc"].dt.floor("D")
        span = (days.iloc[-1] - days.iloc[0]).days + 1
        gaps = days.diff().dt.days.dropna()
        hours = (part["open_time_utc"] - days).dt.total_seconds() / 3600
        rows.append(
            {
                "venue": venue,
                "symbol": symbol,
                "base": part["base"].iloc[0],
                "quote": part["quote"].iloc[0],
                "first_day": days.iloc[0].tz_localize(None),
                "last_day": days.iloc[-1].tz_localize(None),
                "n_obs": len(part),
                "history_days": span - 1,
                "missing_share": round(1 - len(part) / span, 4),
                "longest_gap_days": int(gaps.max() - 1) if len(gaps) else 0,
                "zero_volume_share": round(float((part["volume"] == 0).mean()), 4),
                "open_hour_max": float(hours.max()),
                "vol_median": float(part["volume"].median()),
            }
        )
    stats = pd.DataFrame(rows, columns=[c for c in STATS_COLUMNS if c != "active"])
    if markets.empty:
        stats["active"] = pd.NA
    else:
        active = markets[["venue", "symbol", "active"]].drop_duplicates(["venue", "symbol"])
        stats = stats.merge(active, on=["venue", "symbol"], how="left")
    stats["active"] = stats["active"].astype("boolean")
    return stats[STATS_COLUMNS]
