"""Audyt czasu migawki FX: funkcje czyste na danych godzinowych (indeks UTC, open/high/low/close).

Panel zakłada, że dzienny `close` Yahoo to cena z początku doby londyńskiej, a `high`/`low` obejmują
dobę PO tej chwili. Audyt sprawdza to na świecach godzinowych i mierzy, czy krypto wyprzedza kurs.
Świece pochodzą z tabel silver `fx_hourly` i `crypto_hourly`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from fxstable.features.ops import median_known_between

TOL = pd.Timedelta(minutes=30)  # cena godzinowa "w chwili t": bar rozpoczęty w t (z tolerancją)
DAY = pd.Timedelta(hours=24)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def nominal_snapshots(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Północ czasu londyńskiego podanych dni w UTC (czas letni uwzględniony)."""
    return pd.DatetimeIndex(dates).normalize().tz_localize("Europe/London").tz_convert("UTC")


def price_at(prices: pd.Series, times: pd.DatetimeIndex, tol: pd.Timedelta = TOL) -> pd.Series:
    """Cena z baru rozpoczętego nie wcześniej niż `tol` przed t; NaN, gdy rynek wtedy stał."""
    return prices.reindex(times, method="ffill", tolerance=tol)


def _bp(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> pd.Series:
    return pd.Series(np.abs(np.log(a) - np.log(b)) * 1e4).dropna()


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
        diff = _bp(daily_close.to_numpy(float), ref.to_numpy(float))
        rows.append(
            {
                "offset_h": k,
                "median_bp": diff.median(),
                "exact_share": float((diff < 1.0).mean()) if len(diff) else np.nan,
                "n": len(diff),
            }
        )
    return pd.DataFrame(rows).set_index("offset_h")


def best_offset(curve: pd.DataFrame, column: str = "median_bp") -> int:
    return int(curve.index[int(np.nanargmin(curve[column].to_numpy(float)))])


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


def fixing_curve(
    fixings: pd.DataFrame, rate: pd.Series, shifts: Iterable[int] = range(-6, 7)
) -> pd.DataFrame:
    """Kurs oficjalny wobec mediany kursu rynkowego z okna kwotowania przesuniętego o k godzin.

    `fixings` ma kolumny rate, quoted_from_utc i quoted_to_utc, a `rate` to kurs godzinowy z
    indeksem = chwila, w której był znany. Minimum przy k = 0 potwierdza godziny kwotowania
    przyjęte w `ingestion/sources/fixings.py`.
    """
    start, end = (pd.DatetimeIndex(fixings[c]) for c in ("quoted_from_utc", "quoted_to_utc"))
    rows = []
    for k in shifts:
        move = pd.Timedelta(hours=k)
        market = median_known_between(rate, start + move, end + move, pd.Timedelta(hours=2))
        diff = _bp(fixings["rate"].to_numpy(float), market.to_numpy(float))
        rows.append({"shift_h": k, "median_bp": diff.median(), "n": len(diff)})
    return pd.DataFrame(rows).set_index("shift_h")


def audit_fixings(fixings: pd.DataFrame, fx_hourly: pd.DataFrame) -> pd.DataFrame:
    """Dla każdego kursu oficjalnego: przesunięcie okna, przy którym najlepiej pasuje do rynku."""
    rows = []
    for (currency, source), part in fixings.groupby(["currency", "source"]):
        bars = fx_hourly[fx_hourly["pair"] == f"USD{currency}"]
        if bars.empty:
            continue
        curve = fixing_curve(part, bars.set_index("available_at_utc")["close"])
        median = curve["median_bp"]
        rows.append(
            {
                "currency": currency,
                "source": source,
                "best_shift_h": best_offset(curve),
                "median_bp_at0": float(median[0]),
                "median_bp_next": float(median.drop(0).min()),
                "n_days": int(curve["n"][0]),
            }
        )
    return pd.DataFrame(rows)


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
        d_high = _bp(daily_high.to_numpy(float), h)
        d_low = _bp(daily_low.to_numpy(float), low)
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


def market_closures(index: pd.DatetimeIndex, min_gap: pd.Timedelta = DAY) -> pd.DataFrame:
    """Przerwy w notowaniach dłuższe niż `min_gap`: ostatni bar przed i pierwszy po (UTC)."""
    idx = pd.DatetimeIndex(index).sort_values().unique()
    gap = np.diff(idx.to_numpy()) > min_gap.to_timedelta64()
    pos = np.flatnonzero(gap)
    return pd.DataFrame({"last_bar_utc": idx[pos], "reopen_utc": idx[pos + 1]})


def closure_summary(closures: pd.DataFrame) -> dict[str, Any]:
    """Mediana zamknięcia i otwarcia rynku oraz ile godzin przed poniedziałkową migawką ruszył."""
    weekend = closures[closures["reopen_utc"].dt.day_of_week.isin([6, 0])]
    if weekend.empty:
        return {"n_weekends": 0}
    reopen = weekend["reopen_utc"]
    monday = reopen.dt.normalize() + pd.to_timedelta(
        np.where(reopen.dt.day_of_week == 6, 1, 0), "D"
    )
    snap = nominal_snapshots(pd.DatetimeIndex(monday.dt.tz_localize(None)))
    ahead = (snap - pd.DatetimeIndex(reopen)).total_seconds() / 3600
    how = weekend["last_bar_utc"]

    def label(t: pd.Series) -> str:
        hour = (t.dt.hour + t.dt.minute / 60).median()
        day = WEEKDAYS[int(t.dt.day_of_week.mode().iloc[0])]
        return f"{day} {int(hour):02d}:{int(hour % 1 * 60):02d}"

    return {
        "n_weekends": len(weekend),
        "last_bar": label(how),
        "reopen": label(reopen),
        "reopen_before_monday_snapshot_h": float(np.median(ahead)),
    }


def lead_lag_corr(fx: pd.Series, crypto: pd.Series, max_lag: int = 6) -> pd.Series:
    """Korelacja godzinowego zwrotu krypto w t ze zwrotem FX w t+k (k > 0: krypto wyprzedza FX)."""
    both = pd.concat({"fx": fx, "cr": crypto}, axis=1, sort=True).dropna()
    grid = pd.date_range(both.index.min(), both.index.max(), freq="h")
    ret = both.apply(np.log).reindex(grid).diff()
    return pd.Series(
        {k: ret["cr"].corr(ret["fx"].shift(-k)) for k in range(-max_lag, max_lag + 1)}, name="corr"
    )


def ols_slope(y: pd.Series, x: pd.Series) -> dict[str, float]:
    """Regresja y ~ a + b x: nachylenie, statystyka t (odporna HC1), R^2, liczba obserwacji."""
    d = pd.concat([y, x], axis=1).dropna()
    n = len(d)
    if n < 10:
        return {"slope": np.nan, "t": np.nan, "r2": np.nan, "n": float(n)}
    design = np.column_stack([np.ones(n), d.iloc[:, 1].to_numpy(float)])
    yy = d.iloc[:, 0].to_numpy(float)
    xtx_inv = np.linalg.inv(design.T @ design)
    beta = xtx_inv @ design.T @ yy
    e = yy - design @ beta
    meat = (design * e[:, None] ** 2).T @ design
    se = np.sqrt((xtx_inv @ meat @ xtx_inv)[1, 1] * n / (n - 2))
    r2 = 1 - e @ e / ((yy - yy.mean()) @ (yy - yy.mean()))
    return {"slope": float(beta[1]), "t": float(beta[1] / se), "r2": float(r2), "n": float(n)}


def catch_up(fx_open: pd.Series, crypto_open: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Rozkład ruchu na dni decyzji d (jak w modelu: migawka d, wiersz = dzień roboczy z kursem).

    crypto_move = ruch krypto od migawki poprzedniego dnia do migawki d (znany w chwili decyzji),
    fx_before   = ruch kursu w tym samym oknie (znany),
    resid       = crypto_move - fx_before (to, co mierzy zmiana premii, czyli cecha modelu B),
    fx_after    = ruch kursu od migawki d do migawki następnego dnia (cel y1).
    """
    snaps = nominal_snapshots(pd.DatetimeIndex(days))
    fx = np.log(price_at(fx_open, snaps)).to_numpy(float)
    cr = np.log(price_at(crypto_open, snaps)).to_numpy(float)
    out = pd.DataFrame(
        {
            "crypto_move": cr - np.roll(cr, 1),
            "fx_before": fx - np.roll(fx, 1),
            "fx_after": np.roll(fx, -1) - fx,
        },
        index=pd.DatetimeIndex(days),
    ).iloc[1:-1]
    out["resid"] = out["crypto_move"] - out["fx_before"]
    out["weekday"] = pd.DatetimeIndex(out.index).day_of_week
    return out


def catch_up_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Nachylenia (pon. i wt.-pt. osobno): fx_before ~ crypto_move (czy kurs nadąża w oknie)
    oraz fx_after ~ resid (czy to, czego kurs jeszcze nie odzwierciedla, przewiduje ruch)."""
    rows = []
    for name, part in {
        "mon": frame[frame["weekday"] == 0],
        "tue_fri": frame[frame["weekday"] > 0],
    }.items():
        for label, (y, x) in {
            "before_on_crypto": ("fx_before", "crypto_move"),
            "after_on_resid": ("fx_after", "resid"),
        }.items():
            rows.append({"group": name, "regression": label, **ols_slope(part[y], part[x])})
    return pd.DataFrame(rows)


def _winsorize(s: pd.Series) -> pd.Series:
    return s.clip(lower=float(s.quantile(0.01)), upper=float(s.quantile(0.99)))


def noise_stats(price: pd.Series) -> dict[str, float]:
    """AR(1) dziennych zwrotów (winsoryzowanych 1%) i VR(5); AR(1) < 0 i VR < 1 oznaczają szum."""
    r1 = _winsorize(np.log(price).diff().dropna())
    r5 = _winsorize(np.log(price).diff(5).dropna())
    return {"ar1": float(r1.autocorr(1)), "vr5": float(r5.var() / (5 * r1.var()))}


def noise_check(daily_close: pd.Series, hourly_open: pd.Series) -> pd.DataFrame:
    """Szum migawki: ta sama waluta, trzy sposoby wyznaczenia dziennej ceny (wspólne dni)."""
    snaps = nominal_snapshots(pd.DatetimeIndex(daily_close.index))
    point = price_at(hourly_open, snaps).set_axis(daily_close.index)
    around = pd.concat(
        [
            price_at(hourly_open, snaps + pd.Timedelta(hours=k)).set_axis(daily_close.index)
            for k in (-1, 0, 1)
        ],
        axis=1,
    ).mean(axis=1)
    frame = pd.DataFrame(
        {"yahoo_daily": daily_close, "hourly_at_snapshot": point, "hourly_mean_3h": around}
    )
    common = frame.dropna()
    return pd.DataFrame({name: noise_stats(common[name]) for name in common}).T


def audit_currency(
    daily: pd.DataFrame, fx_hourly: pd.DataFrame, crypto_hourly: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Audyt jednej waluty. `daily`: indeks = dzień, kolumny close/high/low (Yahoo, silver)."""
    close = daily["close"]
    result: dict[str, Any] = {
        "snapshot": snapshot_curve(close, fx_hourly["open"]),
        "groups": snapshot_groups(close, fx_hourly["open"]),
        "range": range_convention(daily["high"], daily["low"], fx_hourly["high"], fx_hourly["low"]),
        "closures": closure_summary(market_closures(pd.DatetimeIndex(fx_hourly.index))),
        "noise": noise_check(close, fx_hourly["open"]),
    }
    if crypto_hourly is not None and not crypto_hourly.empty:
        result["lead_lag"] = lead_lag_corr(fx_hourly["open"], crypto_hourly["open"])
        result["catch_up"] = catch_up_stats(
            catch_up(fx_hourly["open"], crypto_hourly["open"], pd.DatetimeIndex(close.index))
        )
    return result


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
    row |= {f"closure_{k}": v for k, v in result["closures"].items()}
    for name, stats in result["noise"].iterrows():
        row[f"ar1_{name}"], row[f"vr5_{name}"] = stats["ar1"], stats["vr5"]
    if "lead_lag" in result:
        ll = result["lead_lag"]
        row |= {
            "lead_lag_peak_k": int(ll.drop(0).abs().idxmax()),
            "lead_lag_corr_k0": float(ll[0]),
            "lead_lag_corr_plus1": float(ll[1]),
            "lead_lag_corr_minus1": float(ll[-1]),
        }
        for _, r in result["catch_up"].iterrows():
            key = f"catchup_{r['group']}_{r['regression']}"
            row |= {f"{key}_slope": r["slope"], f"{key}_t": r["t"], f"{key}_n": r["n"]}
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
    if "closure_reopen" in row:
        out.append(
            f"rynek zamyka się {row['closure_last_bar']}, otwiera {row['closure_reopen']}; "
            f"migawka poniedziałkowa przypada "
            f"{row['closure_reopen_before_monday_snapshot_h']:.1f} h po otwarciu"
        )
    if row.get("ar1_yahoo_daily", 0) + 0.1 < row.get("ar1_hourly_mean_3h", 0):
        out.append(
            "szum: AR(1) dziennego close wyraźnie niższa niż z cen godzinowych (szum migawki)"
        )
    key = "catchup_mon_after_on_resid_t"
    if key in row and abs(row[key]) > 2:
        out.append(
            f"poniedziałek: to, czego kurs jeszcze nie odzwierciedla, przewiduje następny ruch "
            f"(nachylenie {row['catchup_mon_after_on_resid_slope']:.2f}, t={row[key]:.1f}): "
            "migawka poniedziałkowa jest wcześniejsza niż domknięcie luki"
        )
    return out
