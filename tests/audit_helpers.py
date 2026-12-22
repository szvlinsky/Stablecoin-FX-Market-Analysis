"""Syntetyczny rynek godzinowy do testów audytu: kurs FX z zamknięciem w weekend, krypto 24/7."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fxstable.audit.fx_timing import nominal_snapshots, price_at


@dataclass(frozen=True)
class Market:
    fx: pd.DataFrame  # open/high/low/close godzinowe (bez weekendu)
    crypto: pd.DataFrame  # open godzinowe, 24/7
    daily: pd.DataFrame  # close/high/low "Yahoo" (indeks = dzień roboczy)


def make_market(
    days: int = 160,
    *,
    close_shift: int = 0,
    range_shift: int = 0,
    theta: float = 1.0,
    crypto_lead: int = 0,
    snapshot_noise: float = 0.0,
    seed: int = 3,
) -> Market:
    """close_shift/range_shift: godziny od północy Londynu, o które przesunięto dzienne dane.

    theta: tempo dostosowania kursu do ukrytej ceny na godzinę (1 = natychmiast, 0,1 = wolno).
    crypto_lead: o ile godzin krypto wyprzedza kurs.
    """
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2025-01-06", periods=days * 24, freq="h", tz="UTC")  # poniedziałek
    latent = np.cumsum(rng.normal(0, 5e-4, len(hours)))
    open_mask = ~(
        ((hours.day_of_week == 4) & (hours.hour >= 22))
        | (hours.day_of_week == 5)
        | ((hours.day_of_week == 6) & (hours.hour < 22))
    )
    target = pd.Series(latent, index=hours).shift(crypto_lead, fill_value=latent[0]).to_numpy()
    level = np.empty(len(hours))
    level[0] = target[0]
    for i in range(1, len(hours)):
        level[i] = level[i - 1] + (theta * (target[i] - level[i - 1]) if open_mask[i] else 0.0)
    base = 1000.0
    fx_open = pd.Series(base * np.exp(level), index=hours)[open_mask]
    fx_close = fx_open.shift(-1).fillna(fx_open.iloc[-1])
    fx = pd.DataFrame(
        {
            "open": fx_open,
            "close": fx_close,
            "high": np.maximum(fx_open, fx_close) * 1.0002,
            "low": np.minimum(fx_open, fx_close) * 0.9998,
            "volume": 0.0,
        }
    )
    crypto = pd.DataFrame({"open": base * np.exp(latent) * 1.01}, index=hours)
    days_idx = pd.bdate_range("2025-01-07", periods=days - 10)
    snaps = nominal_snapshots(days_idx)
    close = price_at(fx["open"], snaps + pd.Timedelta(hours=close_shift)).set_axis(days_idx)
    close = close * np.exp(rng.normal(0, snapshot_noise, len(close))) if snapshot_noise else close
    idx = pd.DatetimeIndex(fx.index)
    a = idx.searchsorted(snaps + pd.Timedelta(hours=range_shift))
    b = idx.searchsorted(snaps + pd.Timedelta(hours=range_shift + 24))
    high = [
        fx["high"].to_numpy()[i:j].max() if j > i else np.nan for i, j in zip(a, b, strict=True)
    ]
    low = [fx["low"].to_numpy()[i:j].min() if j > i else np.nan for i, j in zip(a, b, strict=True)]
    daily = pd.DataFrame({"close": close, "high": high, "low": low}, index=days_idx).dropna()
    return Market(fx, crypto, daily)
