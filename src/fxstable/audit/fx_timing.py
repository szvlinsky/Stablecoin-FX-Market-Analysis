"""Audyt czasu migawki FX: funkcje czyste na danych godzinowych (indeks UTC, open/high/low/close).

Panel zakłada, że dzienny `close` Yahoo to cena z początku doby londyńskiej, a `high`/`low` obejmują
dobę PO tej chwili. Audyt sprawdza to na świecach godzinowych z tabeli silver `fx_hourly`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from fxstable.features.timing import abs_diff_bp, best_offset

TOL = pd.Timedelta(minutes=30)  # cena godzinowa "w chwili t": bar rozpoczęty w t (z tolerancją)


def nominal_snapshots(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Północ czasu londyńskiego podanych dni w UTC (czas letni uwzględniony)."""
    return pd.DatetimeIndex(dates).normalize().tz_localize("Europe/London").tz_convert("UTC")


def price_at(prices: pd.Series, times: pd.DatetimeIndex, tol: pd.Timedelta = TOL) -> pd.Series:
    """Cena z baru rozpoczętego nie wcześniej niż `tol` przed t; NaN, gdy rynek wtedy stał."""
    return prices.reindex(times, method="ffill", tolerance=tol)


def snapshot_curve(
    daily_close: pd.Series, hourly_open: pd.Series, offsets: Iterable[int] = range(-12, 13)
) -> pd.DataFrame:
    """Dla przesunięcia k (godziny od nominalnej migawki): mediana |ln(close / cena godzinowa)|.

    `daily_close` ma indeks = dzień. Minimum przy k = 0 potwierdza konwencję panelu (close = północ
    Londynu); inne k pokazuje faktyczny moment notowania.
    """
    snaps = nominal_snapshots(pd.DatetimeIndex(daily_close.index))
    rows = []
    for k in offsets:
        ref = price_at(hourly_open, snaps + pd.Timedelta(hours=k))
        diff = abs_diff_bp(daily_close.to_numpy(float), ref.to_numpy(float))
        rows.append(
            {
                "offset_h": k,
                "median_bp": diff.median(),
                "exact_share": float((diff < 1.0).mean()) if len(diff) else np.nan,
                "n": len(diff),
            }
        )
    return pd.DataFrame(rows).set_index("offset_h")


def snapshot_groups(
    daily_close: pd.Series, hourly_open: pd.Series, offsets: Iterable[int] = range(-12, 13)
) -> dict[str, pd.DataFrame]:
    """Krzywe migawki osobno: czas zimowy (GMT) i letni (BST), poniedziałki i wtorek-piątek."""
    index = pd.DatetimeIndex(daily_close.index)
    bst = nominal_snapshots(index).hour == 23
    monday = index.day_of_week == 0
    masks = {"gmt": ~bst, "bst": bst, "mon": monday, "tue_fri": ~monday}
    return {
        name: snapshot_curve(daily_close[mask], hourly_open, offsets)
        for name, mask in masks.items()
        if mask.sum() >= 10
    }


def range_convention(
    daily_high: pd.Series,
    daily_low: pd.Series,
    hourly_high: pd.Series,
    hourly_low: pd.Series,
    starts: Iterable[int] = range(-12, 13),
) -> pd.DataFrame:
    """Które 24 h pokrywają dzienne `high`/`low`: okno [migawka + s, migawka + s + 24 h)."""
    snaps = nominal_snapshots(pd.DatetimeIndex(daily_high.index))
    idx = pd.DatetimeIndex(hourly_high.index)
    hi, lo = hourly_high.to_numpy(float), hourly_low.to_numpy(float)
    rows = []
    for s in starts:
        a = idx.searchsorted(snaps + pd.Timedelta(hours=s))
        b = idx.searchsorted(snaps + pd.Timedelta(hours=s + 24))
        h = np.array([hi[i:j].max() if j > i else np.nan for i, j in zip(a, b, strict=True)])
        low = np.array([lo[i:j].min() if j > i else np.nan for i, j in zip(a, b, strict=True)])
        d_high = abs_diff_bp(daily_high.to_numpy(float), h)
        d_low = abs_diff_bp(daily_low.to_numpy(float), low)
        rows.append(
            {
                "start_h": s,
                "mean_bp_high": d_high.mean(),
                "mean_bp_low": d_low.mean(),
                "exact_share": float(pd.concat([d_high, d_low]).lt(1.0).mean()),
            }
        )
    out = pd.DataFrame(rows).set_index("start_h")
    out["mean_bp"] = out[["mean_bp_high", "mean_bp_low"]].mean(axis=1)
    return out


def audit_currency(daily: pd.DataFrame, fx_hourly: pd.DataFrame) -> dict[str, Any]:
    """Audyt jednej waluty. `daily`: indeks = dzień, kolumny close/high/low (Yahoo, silver)."""
    close = daily["close"]
    return {
        "snapshot": snapshot_curve(close, fx_hourly["open"]),
        "groups": snapshot_groups(close, fx_hourly["open"]),
        "range": range_convention(daily["high"], daily["low"], fx_hourly["high"], fx_hourly["low"]),
    }


MAX_SNAPSHOT_BP = 10.0  # powyżej: notowania godzinowe nie pasują do dziennych (nieustalone)


def is_verified(row: dict[str, Any]) -> bool:
    """Pora migawki i okna high/low jest ustalona: close dzienny zgadza się (<= 10 bp mediany)
    z ceną godzinową o 00:00 UTC, a okno high/low zaczyna się najpóźniej o północy.

    Przy niezgodności (iliquidne pary Yahoo, np. UAH, KZT) offsety z krzywych są przypadkowe
    i nie wolno ich interpretować.
    """
    return bool(row["snap_median_bp_at0"] <= MAX_SNAPSHOT_BP and row["range_best_start_h"] <= 0)


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    """Jeden wiersz podsumowania (do summary.csv)."""
    snap = result["snapshot"]
    row: dict[str, Any] = {
        "snap_best_h": best_offset(snap),
        "snap_median_bp_best": float(snap["median_bp"].min()),
        "snap_median_bp_at0": float(snap.loc[0, "median_bp"]),
        "snap_exact_share_at0": float(snap.loc[0, "exact_share"]),
        "n_days": int(snap.loc[0, "n"]),
    }
    for name, curve in result["groups"].items():
        row[f"snap_best_h_{name}"] = best_offset(curve)
    rng = result["range"]
    row |= {
        "range_best_start_h": best_offset(rng, "mean_bp"),
        "range_mean_bp_best": float(rng["mean_bp"].min()),
        "range_mean_bp_at0": float(rng.loc[0, "mean_bp"]),
        "range_exact_share_at0": float(rng.loc[0, "exact_share"]),
    }
    row["verified"] = is_verified(row)
    return row


def describe(row: dict[str, Any]) -> list[str]:
    """Wnioski słowami (do konsoli i raportu); progi są orientacyjne."""
    if row["verified"]:
        out = [
            f"zweryfikowane: close dzienny = cena godzinowa o 00:00 UTC "
            f"(mediana różnicy {row['snap_median_bp_at0']:.1f} bp; "
            f"najlepszy offset {row['snap_best_h']:+d} h od północy Londynu)",
            f"high/low dzienne = okno 24 h od {row['range_best_start_h']:+d} h od północy Londynu",
        ]
    else:
        out = [
            f"NIEJEDNOZNACZNE: mediana różnicy close dzienny vs godzinowy przy 0 h to "
            f"{row['snap_median_bp_at0']:.1f} bp (> {MAX_SNAPSHOT_BP:.0f}); pory migawki "
            f"ani okna high/low nie da się ustalić, offsety z krzywych są przypadkowe"
        ]
    return out
