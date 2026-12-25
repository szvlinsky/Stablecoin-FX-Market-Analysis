"""Statystyki jakości serii ccxt (jedna linia na giełdę i parę) liczone z raw w oknie selekcji."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

STATS_COLUMNS = [
    "venue", "symbol", "base", "quote", "active", "first_day", "last_day", "n_obs",
    "history_days", "missing_share", "longest_gap_days", "zero_volume_share",
    "open_hour_max", "vol_median",
]  # fmt: skip


def in_window(candles: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Świece z dni [start, end]: tylko one wpływają na wybór serii."""
    days = candles["open_time_utc"].dt.floor("D")
    inside: pd.Series = days.between(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))
    return candles[inside]


def daily_premiums(candles: pd.DataFrame, fx: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    """Dzienna premia (w %) każdej serii względem kursu USD/waluta z tej samej chwili.

    Świeca z dnia d zamyka się o 00:00 UTC dnia d+1, czyli w chwili notowania kursu z dnia d+1.
    Służy do porównania szumu giełd, więc pomija drobne odchylenie USDT od dolara.
    """
    good = fx[fx["pair"].str.startswith("USD") & ~fx["bad_tick"]]
    rates = {str(pair)[3:]: g.set_index("date")["close"] for pair, g in good.groupby("pair")}
    out: dict[tuple[str, str], pd.Series] = {}
    for (venue, symbol), part in candles.groupby(["venue", "symbol"]):
        rate = rates.get(str(part["quote"].iloc[0]))
        if rate is None:
            continue
        closed = part["open_time_utc"].dt.floor("D").dt.tz_localize(None) + pd.Timedelta(days=1)
        price = pd.Series(part["close"].to_numpy(), index=pd.DatetimeIndex(closed))
        price = price[price > 0].sort_index()
        ratio = (price / rate.reindex(price.index)).dropna()
        out[str(venue), str(symbol)] = pd.Series(100 * np.log(ratio), index=ratio.index)
    return out


def compute_series_stats(
    candles: pd.DataFrame, markets: pd.DataFrame, max_gap_days: int
) -> pd.DataFrame:
    """Zakres, luki, udział dni bez obrotu, godzina otwarcia i płynność każdej serii.

    `candles` to świece z okna selekcji (`in_window`). Statystyki opisują ostatni ciągły odcinek:
    giełda potrafi zawiesić parę na lata i do niej wrócić (Binance USDT/ZAR w latach 2021-2023),
    a taka przerwa nic nie mówi o obecnej serii. vol_median to mediana dziennego wolumenu
    (jednostki stablecoina, ok. USD). Flaga active pochodzi z migawki rynków (NA, gdy brak
    informacji).
    """
    rows: list[dict[str, object]] = []
    for (venue, symbol), part in candles.groupby(["venue", "symbol"], sort=True):
        part = part.sort_values("open_time_utc")
        breaks = part["open_time_utc"].dt.floor("D").diff().dt.days > max_gap_days
        part = part[breaks.cumsum() == breaks.sum()]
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
