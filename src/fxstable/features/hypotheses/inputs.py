"""Tabele silver potrzebne hipotezom oraz stałe czasu wspólne dla modułów."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from fxstable.features.registry import FeatureError

DAY, HOUR = pd.Timedelta(days=1), pd.Timedelta(hours=1)
LEVEL_WINDOW = 20  # luka i odchylenia kursów: względem średniej z tylu poprzednich notowań

INPUTS = (
    "crypto_daily", "crypto_hourly", "fx_daily", "official_fixings", "monthly_rates", "p2p_prices",
    "reference_daily", "series_selection",
)  # fmt: skip

Tables = Mapping[str, pd.DataFrame]


def ordinals(days: pd.DatetimeIndex) -> list[int]:
    """Dni jako liczby: jednostka czasu kolumn `origin` i `resolved`."""
    return [day.toordinal() for day in days]


def read_silver(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Tabele silver, z których powstają tabele hipotez."""
    files = {name: processed_dir / f"{name}.parquet" for name in INPUTS}
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        raise FeatureError(f"brak tabel silver {missing}: uruchom fxstable preprocess all")
    return {name: pd.read_parquet(path) for name, path in files.items()}


def official_rate(silver: Tables, source: str, currency: str) -> pd.Series:
    """Kurs oficjalny z jednego źródła według daty, na którą go ogłoszono."""
    fixings = silver["official_fixings"]
    chosen = fixings[(fixings["source"] == source) & (fixings["currency"] == currency)]
    return chosen.set_index("date")["rate"].sort_index()


def p2p_prices(silver: Tables, platform: str, currency: str) -> pd.Series:
    """Środek ofert P2P (indeks = chwila, od której cena jest znana)."""
    offers = silver["p2p_prices"]
    chosen = offers[(offers["platform"] == platform) & (offers["fiat"] == currency)]
    return chosen.set_index("available_at_utc")["mid"].sort_index(kind="stable")


def usdt_prices(
    silver: Tables, currency: str, table: str, venue: str | None = None, base: str = "USDT"
) -> pd.Series:
    """Zamknięcia świec USDT/waluta (indeks = koniec świecy) z giełdy głównej albo wskazanej."""
    if venue is None:
        chosen = silver["series_selection"]
        chosen = chosen[(chosen["currency"] == currency) & (chosen["role"] == "primary")]
        if chosen.empty:
            raise FeatureError(f"{currency}: brak giełdy głównej w series_selection")
        venue = str(chosen["venue"].iloc[0])
    candles = silver[table]
    mask = (candles["venue"] == venue) & (candles["symbol"] == f"{base}/{currency}")
    if not mask.any():
        raise FeatureError(f"{table}: brak świec {venue} {base}/{currency}")
    return candles[mask].set_index("available_at_utc")["close"].sort_index().rename(venue)
