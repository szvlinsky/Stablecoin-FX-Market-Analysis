"""H1: ta sama premia liczona po dacie i w chwili kwotowania."""

from __future__ import annotations

import pandas as pd

from fxstable.features.hypotheses.inputs import DAY, Tables, ordinals, usdt_prices
from fxstable.features.ops import excess, known_at, median_known_between, pct_log
from fxstable.features.settings import ClockTest

MAX_PRICE_AGE = pd.Timedelta(hours=3)  # w oknie kwotowania bez handlu: najstarsza dozwolona cena


def clock_panel(
    quotes: pd.DataFrame, daily: pd.Series, prices: pd.Series, cfg: ClockTest
) -> pd.DataFrame:
    """Ta sama premia USDT policzona dwa razy dla jednego źródła kursu.

    `by_date`: cena z końca doby UTC o tej samej dacie, czyli zwykłe złączenie po dacie. Powstaje
    PO kwotowaniu kursu, więc zawiera część zmiany, którą ma prognozować. `in_window`: mediana cen
    z okna kwotowania. `target` to zmiana kursu do następnego notowania tego samego źródła.
    `quotes` ma kolumny date, rate, quoted_from_utc i quoted_to_utc; `daily` i `prices` to ceny USDT
    z indeksem = chwila dostępności.
    """
    columns = ["date", "rate", "quoted_from_utc", "quoted_to_utc"]
    out = quotes[columns].sort_values("date").reset_index(drop=True)
    days = pd.DatetimeIndex(out["date"])
    start, end = (pd.DatetimeIndex(out[name]) for name in columns[2:])
    at_midnight = known_at(daily, days.tz_localize("UTC") + DAY, pd.Timedelta(0))
    out["usdt_by_date"] = at_midnight.to_numpy()
    out["usdt_in_window"] = median_known_between(prices, start, end, MAX_PRICE_AGE).to_numpy()
    rate = pct_log(out["rate"])
    for name in ("by_date", "in_window"):
        out[f"premium_{name}"] = pct_log(out[f"usdt_{name}"]) - rate
        out[f"excess_{name}"] = excess(out[f"premium_{name}"], cfg.window)
    change = rate.diff()
    out["target"] = change.shift(-1)
    out["origin"] = ordinals(days)
    out["resolved"] = out["origin"].shift(-1).astype("Int64")
    suspect = (change.abs() > cfg.max_change_pct) | (change == 0)
    out["usable"] = ~(suspect | suspect.shift(-1, fill_value=False))
    return out


def rate_quotes(silver: Tables, currency: str) -> dict[str, pd.DataFrame]:
    """Źródło -> notowania kursu waluty za dolara: Yahoo (00:00 UTC) i kursy oficjalne."""
    fx, fixings = silver["fx_daily"], silver["official_fixings"]
    yahoo = fx[(fx["pair"] == f"USD{currency}") & ~fx["bad_tick"] & ~fx["nonpositive"]]
    yahoo = yahoo.assign(
        rate=yahoo["close"],
        quoted_from_utc=yahoo["snapshot_utc"],
        quoted_to_utc=yahoo["snapshot_utc"],
    )
    official = fixings[fixings["currency"] == currency]
    return {"yahoo": yahoo} | {str(name): part for name, part in official.groupby("source")}


def clock_table(silver: Tables, cfg: ClockTest) -> pd.DataFrame:
    """Tabela `clock`: wiersz na walutę, źródło kursu i dzień notowania."""
    parts = []
    for currency in cfg.currencies:
        daily = usdt_prices(silver, currency, "crypto_daily")
        for source, quotes in rate_quotes(silver, currency).items():
            # Yahoo notuje o 00:00 UTC, czyli dokładnie na zamknięciu świecy dziennej
            prices = (
                daily
                if source == "yahoo"
                else usdt_prices(silver, currency, "crypto_hourly", str(daily.name))
            )
            panel = clock_panel(quotes, daily, prices, cfg)
            for position, (name, value) in enumerate(
                {"currency": currency, "source": source, "venue": str(daily.name)}.items()
            ):
                panel.insert(position, name, value)
            parts.append(panel[panel["usdt_by_date"].notna() | panel["usdt_in_window"].notna()])
    return pd.concat(parts, ignore_index=True)
