"""Pobieranie świec godzinowych do audytu: Yahoo (FX, limit ok. 730 dni) i giełdy przez CCXT."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import ccxt
import pandas as pd
import yfinance as yf

COLUMNS = ["open", "high", "low", "close", "volume"]
HOUR_MS = 3_600_000
MAX_YAHOO_DAYS = 729


def _retry[T](call: Callable[[], T], attempts: int = 4, pause: float = 2.0) -> T:
    for attempt in range(attempts):
        try:
            return call()
        except (ccxt.NetworkError, ccxt.RateLimitExceeded, OSError):
            if attempt == attempts - 1:
                raise
            time.sleep(pause * 2**attempt)
    raise RuntimeError("unreachable")


def normalize_yahoo(raw: pd.DataFrame) -> pd.DataFrame:
    """Świece Yahoo (kolumny Open/High/..., indeks z strefą) -> open/high/low/close/volume w UTC."""
    frame = raw.rename(columns=str.lower)[COLUMNS].copy()
    frame.index = pd.DatetimeIndex(raw.index).tz_convert("UTC").rename("time_utc")
    frame = frame.dropna(subset=["open", "close"])
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def normalize_ohlcv(rows: list[list[float]]) -> pd.DataFrame:
    """Wiersze CCXT [ms, o, h, l, c, v] -> ramka UTC bez duplikatów."""
    frame = pd.DataFrame(rows, columns=["ms", *COLUMNS])
    frame.index = pd.to_datetime(frame.pop("ms"), unit="ms", utc=True).rename("time_utc")
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame[(frame["open"] > 0) & (frame["close"] > 0)]


def yahoo_hourly(ticker: str, days: int = MAX_YAHOO_DAYS) -> pd.DataFrame:
    """Świece godzinowe kursu z Yahoo (starsze niż ok. 730 dni nie są dostępne)."""
    days = min(days, MAX_YAHOO_DAYS)
    raw = _retry(
        lambda: yf.Ticker(ticker).history(
            period=f"{days}d", interval="1h", auto_adjust=False, actions=False
        )
    )
    if raw.empty:
        raise RuntimeError(f"Yahoo nie zwróciło świec godzinowych dla {ticker}")
    return normalize_yahoo(raw)


def ccxt_hourly(
    venue: str, symbol: str, days: int = MAX_YAHOO_DAYS, page_limit: int = 1000
) -> pd.DataFrame:
    """Świece godzinowe z giełdy (stronicowanie od `days` dni wstecz do teraz)."""
    exchange: Any = getattr(ccxt, venue)({"enableRateLimit": True})
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    since = int((datetime.now(UTC) - timedelta(days=days)).timestamp() * 1000)
    rows: list[list[float]] = []

    def page(start: int) -> list[list[float]]:
        return _retry(lambda: exchange.fetch_ohlcv(symbol, "1h", since=start, limit=page_limit))

    for _ in range(days * 24 // 10 + 10):  # zabezpieczenie przed pętlą (małe limity strony)
        batch = page(since)
        if not batch:
            break
        rows += batch
        following = int(batch[-1][0]) + HOUR_MS
        if following <= since or following >= now_ms:
            break
        since = following
    if not rows:
        raise RuntimeError(f"{venue} {symbol}: brak świec godzinowych")
    return normalize_ohlcv(rows)


def cached(path: Path, load: Callable[[], pd.DataFrame], *, refresh: bool = False) -> pd.DataFrame:
    """Pobiera raz i zapisuje (Parquet); `refresh` wymusza ponowne pobranie."""
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    frame = load()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame
