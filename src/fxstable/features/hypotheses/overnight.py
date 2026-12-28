"""H3: ruch USDT/ARS przy zamkniętym rynku a kurs na następnej sesji."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fxstable.features.hypotheses.inputs import (
    HOUR,
    LEVEL_WINDOW,
    Tables,
    ordinals,
    usdt_prices,
)
from fxstable.features.ops import excess, known_at, pct_log
from fxstable.features.settings import OvernightTest


def session_days(quotes: pd.Series) -> pd.DatetimeIndex:
    """Dni sesyjne: dzień roboczy z nowym notowaniem (źródła powtarzają kurs w dni wolne)."""
    known = quotes.dropna().sort_index()
    days = pd.DatetimeIndex(known.index)
    return days[(days.day_of_week < 5) & (known.diff().abs() > 0).to_numpy()]


def overnight_panel(
    quotes: pd.Series,
    prices: pd.Series,
    sessions: pd.DatetimeIndex,
    *,
    close_hour_utc: int = 20,
    origin_hour_utc: int = 13,
) -> pd.DataFrame:
    """Prognoza dziennej zmiany kursu robiona rano, przed otwarciem rynku lokalnego.

    Buenos Aires to UTC-3: 20:00 UTC = zamknięcie o 17:00, 13:00 UTC = 10:00. `night` to ruch USDT,
    gdy rynek lokalny był zamknięty, `gap` to odchylenie USDT od kursu na poprzednim zamknięciu
    względem średniej z 20 poprzednich sesji, `nights` to liczba nocy od poprzedniej sesji (3 po
    zwykłym weekendzie). `prices` to cena USDT z indeksem = chwila dostępności.
    """
    days = sessions.sort_values()
    level = pct_log(quotes.reindex(days))
    previous = days[:-1].tz_localize("UTC") + close_hour_utc * HOUR
    morning = days[1:].tz_localize("UTC") + origin_hour_utc * HOUR
    at_close = pct_log(known_at(prices, previous)).to_numpy()
    at_origin = pct_log(known_at(prices, morning)).to_numpy()
    panel = pd.DataFrame({"target": level.diff()}, index=days)
    panel["lag"] = panel["target"].shift(1)
    panel["night"] = np.r_[np.nan, at_origin - at_close]
    gap = pd.Series(np.r_[np.nan, at_close], index=days) - level.shift(1)
    panel["gap"] = excess(gap, LEVEL_WINDOW)
    panel["nights"] = days.to_series().diff().dt.days
    panel["origin"] = ordinals(days)
    panel["resolved"] = panel["origin"] + 1
    return panel.rename_axis("date").reset_index()


def local_context(levels: pd.DataFrame, rate: str) -> pd.DataFrame:
    """Cechy bez stablecoina dla kursu `rate`, znane na POPRZEDNIM zamknięciu.

    `levels` to 100 * ln kursów w dniach sesyjnych; kolumna `official` opisuje tempo dewaluacji.
    `spread_*` to odchylenie innego kursu lokalnego od `rate` względem średniej z 20 sesji.
    """
    known = levels.shift(1)
    out = pd.DataFrame(index=levels.index)
    out["momentum_5"] = known[rate].diff(5)
    out["volatility_10"] = known[rate].diff().rolling(10).std()
    out["official_5"] = known["official"].diff(5)
    for other in levels.columns.drop(rate):
        out[f"spread_{other}"] = excess(known[other] - known[rate], LEVEL_WINDOW)
    return out


def overnight_table(silver: Tables, cfg: OvernightTest) -> pd.DataFrame:
    """Tabela `overnight`: wiersz na kurs (`rate`) i sesję."""
    names = {series: name for name, series in cfg.rates.items()}
    reference = silver["reference_daily"]
    quotes = reference[reference["name"].isin(names)].pivot(
        index="date", columns="name", values="value"
    )
    quotes = quotes.rename(columns=names)[pd.Timestamp(cfg.start) :]
    sessions = session_days(quotes[cfg.calendar])
    levels = quotes.reindex(sessions).apply(pct_log)
    prices = usdt_prices(silver, cfg.currency, "crypto_hourly")
    parts = []
    for rate in [name for name in cfg.rates if name != "official"]:
        panel = overnight_panel(
            quotes[rate],
            prices,
            sessions,
            close_hour_utc=cfg.close_hour_utc,
            origin_hour_utc=cfg.origin_hour_utc,
        )
        panel.insert(0, "rate", rate)
        parts.append(panel.merge(local_context(levels, rate), left_on="date", right_index=True))
    return pd.concat(parts, ignore_index=True)
