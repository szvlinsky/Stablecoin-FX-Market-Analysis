"""Tabele silver do testów hipotez: ceny godzinowe, kursy oficjalne z godziną kwotowania, dane
miesięczne MFW i ceny P2P. Wartości nie są poprawiane, a każda tabela ma `available_at_utc`."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fxstable.contracts import Table
from fxstable.preprocessing.candles import HOURLY
from fxstable.preprocessing.schemas import (
    CRYPTO_HOURLY,
    FX_HOURLY,
    MONTHLY_RATES,
    OFFICIAL_FIXINGS,
    P2P_PRICES,
)

P2P_TOLERANCE = pd.Timedelta(minutes=20)  # oferty kupna i sprzedaży z tego samego zrzutu


def crypto_hourly(candles: pd.DataFrame) -> pd.DataFrame:
    """Świece godzinowe giełd (tylko dodatnie ceny)."""
    if candles.empty:
        return CRYPTO_HOURLY.empty()
    hours = candles[(candles["timeframe"] == HOURLY) & (candles["close"] > 0)]
    hours = hours.sort_values(["venue", "symbol", "open_time_utc"])
    return CRYPTO_HOURLY.conform(hours)


def fx_hourly(bars: pd.DataFrame) -> pd.DataFrame:
    """Świece godzinowe kursów z Yahoo (tylko dodatnie ceny)."""
    if bars.empty:
        return FX_HOURLY.empty()
    return FX_HOURLY.conform(bars[bars["close"] > 0].sort_values(["pair", "open_time_utc"]))


def official_fixings(fixings: pd.DataFrame) -> pd.DataFrame:
    """Kursy oficjalne jako jednostki waluty za 1 USD, z oknem kwotowania.

    EBC podaje kursy względem euro. Wszystkie pochodzą z jednego uzgodnienia, więc iloraz dwóch
    z tego samego dnia jest kursem do dolara z tej samej chwili.
    """
    if fixings.empty:
        return OFFICIAL_FIXINGS.empty()
    euro = fixings[fixings["base_ccy"] == "EUR"]
    dollar = euro[euro["quote_ccy"] == "USD"].set_index("date")["value"]
    cross = euro[euro["quote_ccy"] != "USD"]
    cross = cross.assign(value=cross["value"] / cross["date"].map(dollar))
    direct = fixings[fixings["base_ccy"] == "USD"]
    out = pd.concat([direct, cross], ignore_index=True).dropna(subset=["value"])
    out = out.rename(columns={"quote_ccy": "currency", "value": "rate"})
    return OFFICIAL_FIXINGS.conform(out.sort_values(["source", "currency", "date"]))


def monthly_rates(cper: pd.DataFrame, openness: pd.DataFrame) -> pd.DataFrame:
    """Premia krypto i kurs oficjalny MFW (średnie miesięczne) z indeksem otwartości rachunku.

    Otwartość z poprzedniego roku (po końcu indeksu: ostatnia znana) służy do podziału wyników na
    grupy krajów, nie jest cechą modelu.
    """
    if cper.empty:
        return MONTHLY_RATES.empty()
    out = cper.sort_values(["currency", "month"]).copy()
    out["openness"] = np.nan
    if not openness.empty:
        years = openness["year"].dt.year
        table = openness.set_index(["country", years])["openness"]
        year = (out["month"].dt.year - 1).clip(upper=int(years.max()))
        keys = pd.MultiIndex.from_arrays([out["country"], year])
        out["openness"] = table.reindex(keys).to_numpy()
    return MONTHLY_RATES.conform(out)


def snapshot(rows: pd.DataFrame, table: Table) -> pd.DataFrame:
    """Zrzuty z chwili pobrania (ogłoszenia i ceny platform P2P): tylko kontrakt kolumn."""
    if rows.empty:
        return table.empty()
    return table.conform(rows.sort_values("time_utc", kind="stable"))


def p2p_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Mediana ofert kupna i sprzedaży z jednego zrzutu oraz ich średnia (`mid`)."""
    if prices.empty:
        return P2P_PRICES.empty()
    parts = []
    for (platform, fiat), group in prices.groupby(["platform", "fiat"]):
        sides = {str(name): g.sort_values("time_utc") for name, g in group.groupby("side")}
        if "mid" in sides:
            part = sides["mid"].rename(columns={"median": "mid"}).assign(buy=np.nan, sell=np.nan)
        else:
            columns = ["time_utc", "median", "available_at_utc"]
            part = pd.merge_asof(
                sides["buy"][columns].rename(columns={"median": "buy"}),
                sides["sell"][columns].rename(
                    columns={"median": "sell", "available_at_utc": "sell_known_utc"}
                ),
                on="time_utc",
                tolerance=P2P_TOLERANCE,
                direction="nearest",
            ).dropna(subset=["buy", "sell"])
            part["mid"] = (part["buy"] + part["sell"]) / 2
            part["available_at_utc"] = part[["available_at_utc", "sell_known_utc"]].max(axis=1)
        parts.append(part.assign(platform=str(platform), fiat=str(fiat)))
    return P2P_PRICES.conform(pd.concat(parts, ignore_index=True))
