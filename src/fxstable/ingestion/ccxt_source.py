"""Ogólne narzędzia do dziennych świec z giełd obsługiwanych przez CCXT."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

import ccxt

from fxstable.ingestion.retry import with_retry

DAY_MS = 86_400_000


class OhlcvExchange(Protocol):
    """Minimalny interfejs giełdy: spełnia go obiekt CCXT oraz atrapa w testach."""

    @property
    def markets(self) -> Mapping[str, Mapping[str, Any]]: ...

    @property
    def has(self) -> Mapping[str, Any]: ...

    def load_markets(self) -> Any: ...

    def fetch_ohlcv(
        self, symbol: str, timeframe: str, since: int | None, limit: int | None
    ) -> Sequence[Sequence[float]]: ...


@dataclass(frozen=True)
class MarketInfo:
    symbol: str
    base: str
    quote: str
    active: bool


@dataclass(frozen=True)
class Coverage:
    first: date | None
    last: date | None
    n_obs: int
    missing_share: float  # udział brakujących dni wewnątrz [first, last]
    longest_gap_days: int
    stale_days: int | None  # ile dni przed końcem próby urywa się seria
    median_volume_90d: float | None  # mediana z ostatnich 90 dni życia serii (~USD)


def make_exchange(exchange_id: str) -> OhlcvExchange:
    """Tworzy klienta giełdy CCXT o podanym id (np. "binance")."""
    if exchange_id not in ccxt.exchanges:
        raise ValueError(f"Nieznane id giełdy w CCXT: {exchange_id!r}")
    exchange_class = getattr(ccxt, exchange_id)
    exchange: OhlcvExchange = exchange_class({"enableRateLimit": True})
    return exchange


def to_ms(day: date) -> int:
    """Północ UTC danego dnia w milisekundach."""
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def _to_date(ts_ms: float) -> date:
    return datetime.fromtimestamp(ts_ms / 1000, tz=UTC).date()


def select_fiat_markets(
    markets: Mapping[str, Mapping[str, Any]],
    bases: Collection[str],
    quotes: Collection[str],
) -> list[MarketInfo]:
    """Rynki spot typu stablecoin/fiat (także nieaktywne), posortowane po walucie."""
    base_set, quote_set = set(bases), set(quotes)
    found = [
        MarketInfo(
            symbol=m["symbol"],
            base=m["base"],
            quote=m["quote"],
            active=m.get("active") is not False,
        )
        for m in markets.values()
        if m.get("spot") and m.get("base") in base_set and m.get("quote") in quote_set
    ]
    return sorted(found, key=lambda m: (m.quote, m.base))


def unrecognized_quotes(
    markets: Mapping[str, Mapping[str, Any]],
    bases: Collection[str],
    known_quotes: Collection[str],
) -> list[str]:
    """Waluty notowań par ze stablecoinem, których nie ma na liście znanych walut.

    Chroni przed pominięciem waluty tylko dlatego, że zabrakło jej w konfiguracji.
    """
    base_set, known = set(bases), set(known_quotes)
    return sorted(
        {
            m["quote"]
            for m in markets.values()
            if m.get("spot") and m.get("base") in base_set and m.get("quote") not in known
        }
    )


def fetch_daily_history(
    fetch_page: Callable[[int], Sequence[Sequence[float]]],
    start_ms: int,
    end_ms: int,
) -> list[list[float]]:
    """Pobiera świece dzienne stronami z przedziału [start_ms, end_ms).

    fetch_page(since_ms) zwraca świece od since_ms wzwyż. Duplikaty (giełdy, które
    ignorują since) są usuwane, a pętla kończy się, gdy giełda przestaje iść naprzód.
    """
    by_ts: dict[int, list[float]] = {}
    since = start_ms
    while since < end_ms:
        page = fetch_page(since)
        if not page:
            break
        for row in page:
            ts = int(row[0])
            if start_ms <= ts < end_ms:
                by_ts[ts] = list(row)
        next_since = int(page[-1][0]) + DAY_MS
        if next_since <= since:
            break
        since = next_since
    return [by_ts[ts] for ts in sorted(by_ts)]


def make_page_fetcher(
    exchange: OhlcvExchange,
    symbol: str,
    *,
    page_limit: int | None,
    retry_on: tuple[type[BaseException], ...] = (),
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[int], Sequence[Sequence[float]]]:
    """Zamienia exchange.fetch_ohlcv na funkcję strony z ponawianiem przy błędach sieci."""

    def fetch_page(since_ms: int) -> Sequence[Sequence[float]]:
        return with_retry(
            lambda: exchange.fetch_ohlcv(symbol, "1d", since_ms, page_limit),
            retry_on=retry_on,
            sleep=sleep,
        )

    return fetch_page


def summarize_coverage(candles: Sequence[Sequence[float]], end_date: date) -> Coverage:
    """Statystyki pokrycia serii: zakres, luki, urwanie serii i płynność.

    Wolumen liczony jest z ostatnich 90 dni życia serii (a nie z końca próby),
    dzięki czemu wycofane pary mają porównywalną miarę płynności.
    """
    days = sorted({_to_date(c[0]) for c in candles})
    if not days:
        return Coverage(None, None, 0, 1.0, 0, None, None)

    first, last = days[0], days[-1]
    span = (last - first).days + 1
    gaps = [(b - a).days - 1 for a, b in zip(days, days[1:], strict=False)]

    window_start = last - timedelta(days=89)
    volumes = [c[5] for c in candles if window_start <= _to_date(c[0]) <= last]

    return Coverage(
        first=first,
        last=last,
        n_obs=len(days),
        missing_share=1 - len(days) / span,
        longest_gap_days=max(gaps, default=0),
        stale_days=(end_date - last).days,
        median_volume_90d=statistics.median(volumes),
    )
