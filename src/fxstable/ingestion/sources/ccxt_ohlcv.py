"""Dzienne świece i metadane rynków z giełd obsługiwanych przez CCXT."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol

import ccxt

from fxstable.ingestion.datasets import CCXT_MARKETS, CCXT_OHLCV
from fxstable.ingestion.errors import MissingCredentialsError, classify_error, short_message
from fxstable.ingestion.retry import with_retry
from fxstable.ingestion.sources.base import (
    FetchOutput,
    Job,
    PlanResult,
    day_start,
    known_output,
)

if TYPE_CHECKING:
    from fxstable.config import Settings

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
SKIP_MS = 30 * DAY_MS  # krok przy pustej stronie (mniejszy niż okno zwracane przez giełdę)
SKIP_HOURLY_MS = 7 * DAY_MS  # strona godzinowa bywa krótka (Bithumb: 200 świec, ok. 8 dni)
TIMEFRAME = "1d"
HOURLY = "1h"
STEP_MS = {TIMEFRAME: DAY_MS, HOURLY: HOUR_MS}


class OhlcvExchange(Protocol):
    """Minimalny interfejs giełdy: spełnia go obiekt CCXT oraz atrapa w testach."""

    @property
    def markets(self) -> Mapping[str, Mapping[str, Any]]: ...

    @property
    def has(self) -> Mapping[str, Any]: ...

    def load_markets(self) -> Any: ...

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None,
        limit: int | None,
        params: Mapping[str, Any],
    ) -> Sequence[Sequence[float]]: ...


ExchangeFactory = Callable[[str, Mapping[str, str]], OhlcvExchange]


@dataclass(frozen=True)
class MarketInfo:
    symbol: str
    base: str
    quote: str
    active: bool
    maker: float | None
    taker: float | None


def make_exchange(venue: str, credentials_env: Mapping[str, str]) -> OhlcvExchange:
    """Klient CCXT. Klucze API ze zmiennych środowiskowych (w configu tylko ich nazwy)."""
    if venue not in ccxt.exchanges:
        raise ValueError(f"Nieznane id giełdy w CCXT: {venue!r}")
    options: dict[str, Any] = {"enableRateLimit": True}
    missing: list[str] = []
    for option, env_name in credentials_env.items():
        value = os.environ.get(env_name)
        if value:
            options[option] = value
        else:
            missing.append(env_name)
    if missing:
        raise MissingCredentialsError(f"{venue}: brak zmiennych środowiskowych {missing}")
    exchange: OhlcvExchange = getattr(ccxt, venue)(options)
    return exchange


def to_ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def pairs_for_venue(
    markets: Mapping[str, Mapping[str, Any]],
    bases: Collection[str],
    currencies: Collection[str],
    extra_symbols: Sequence[str] = (),
) -> tuple[list[MarketInfo], list[str]]:
    """Rynki spot stablecoin/fiat (także nieaktywne) plus jawnie wskazane pary dodatkowe.

    Zwraca pary posortowane po walucie oraz symbole dodatkowe, których nie ma na giełdzie.
    """
    base_set, currency_set = set(bases), set(currencies)
    chosen = {
        symbol: m
        for symbol, m in markets.items()
        if m.get("spot") and m.get("base") in base_set and m.get("quote") in currency_set
    }
    missing: list[str] = []
    for symbol in extra_symbols:
        market = markets.get(symbol)
        if market is None:
            missing.append(symbol)
        else:
            chosen[symbol] = market
    pairs = [
        MarketInfo(
            symbol=m["symbol"],
            base=m["base"],
            quote=m["quote"],
            active=m.get("active") is not False,
            maker=_float(m.get("maker")),
            taker=_float(m.get("taker")),
        )
        for m in chosen.values()
    ]
    return sorted(pairs, key=lambda p: (p.quote, p.base)), missing


def _float(value: Any) -> float | None:
    return float(value) if value is not None else None


def fetch_daily_history(
    fetch_page: Callable[[int], Sequence[Sequence[float]]],
    start_ms: int,
    end_ms: int,
    skip_ms: int = SKIP_MS,
    step_ms: int = DAY_MS,
) -> list[list[float]]:
    """Pobiera świece (odstęp step_ms, domyślnie doba) stronami z przedziału [start_ms, end_ms).

    Część giełd oddaje tylko okno od `since` i dla `since` sprzed debiutu pary zwraca pustą
    listę, więc przy pustej stronie przeskakujemy o skip_ms zamiast kończyć. Duplikaty
    (giełdy ignorujące since) są usuwane, a pętla kończy się, gdy giełda nie idzie naprzód.
    """
    by_ts: dict[int, list[float]] = {}
    since = start_ms
    while since < end_ms:
        page = fetch_page(since)
        if not page:
            since += skip_ms
            continue
        for row in page:
            ts = int(row[0])
            if start_ms <= ts < end_ms:
                by_ts[ts] = list(row)
        next_since = max(int(r[0]) for r in page) + step_ms
        if next_since <= since:
            break
        since = next_since
    return [by_ts[ts] for ts in sorted(by_ts)]


def coverage_notes(candles: Sequence[Sequence[float]], end_ms: int, step_ms: int) -> dict[str, int]:
    """Braki do manifestu: puste miejsca w środku serii i odległość ostatniej świecy od końca."""
    if not candles:
        return {}
    first, last = int(candles[0][0]), int(candles[-1][0])
    missing = (last - first) // step_ms + 1 - len(candles)
    behind = (end_ms - step_ms - last) // step_ms
    return {name: n for name, n in (("missing", missing), ("behind_end", behind)) if n > 0}


def candles_to_rows(
    venue: str,
    market: MarketInfo,
    candles: Sequence[Sequence[float]],
    timeframe: str = TIMEFRAME,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in candles:
        if c[4] is None:  # świeca bez ceny zamknięcia nie niesie informacji
            continue
        opened = datetime.fromtimestamp(c[0] / 1000, UTC)
        rows.append(
            {
                "venue": venue,
                "symbol": market.symbol,
                "base": market.base,
                "quote": market.quote,
                "timeframe": timeframe,
                "open_time_utc": opened,
                "open": _float(c[1]),
                "high": _float(c[2]),
                "low": _float(c[3]),
                "close": _float(c[4]),
                "volume": _float(c[5]),
                "available_at_utc": opened + timedelta(milliseconds=STEP_MS[timeframe]),
            }
        )
    return rows


def _ohlcv_job(
    venue: str,
    exchange: OhlcvExchange,
    market: MarketInfo,
    *,
    history_start: datetime,
    now: datetime,
    page_limit: int | None,
    page_window: int | None,
    retry_on: tuple[type[BaseException], ...],
    sleep: Callable[[float], None],
    timeframe: str = TIMEFRAME,
) -> Job:
    step_ms = STEP_MS[timeframe]
    window_ms = page_window * step_ms if page_window else None
    skip_ms = window_ms or (SKIP_MS if timeframe == TIMEFRAME else SKIP_HOURLY_MS)

    def fetch_page(since_ms: int) -> Sequence[Sequence[float]]:
        # ccxt przekazuje Indodax parametr `until` bez przeliczania, dlatego w sekundach
        params = {"until": (since_ms + window_ms) // 1000} if window_ms else {}
        return with_retry(
            lambda: exchange.fetch_ohlcv(market.symbol, timeframe, since_ms, page_limit, params),
            retry_on=retry_on,
            sleep=sleep,
        )

    def fetch(since: datetime | None) -> FetchOutput:
        end_ms = to_ms(day_start(now.date()))
        candles = fetch_daily_history(
            fetch_page, to_ms(since or history_start), end_ms, skip_ms=skip_ms, step_ms=step_ms
        )
        rows = candles_to_rows(venue, market, candles, timeframe)
        return known_output(rows, now, coverage_notes(candles, end_ms, step_ms))

    partition = {"timeframe": timeframe, "venue": venue, "symbol": market.symbol}
    label = f"{venue} {market.symbol}" + ("" if timeframe == TIMEFRAME else f" {timeframe}")
    return Job("ccxt", venue, label, CCXT_OHLCV, partition, fetch)


def _markets_job(venue: str, pairs: Sequence[MarketInfo]) -> Job:
    rows = [
        {
            "venue": venue,
            "symbol": p.symbol,
            "base": p.base,
            "quote": p.quote,
            "active": p.active,
            "maker": p.maker,
            "taker": p.taker,
        }
        for p in pairs
    ]

    def fetch(since: datetime | None) -> FetchOutput:
        return FetchOutput(rows)

    return Job("ccxt", venue, f"{venue} markets", CCXT_MARKETS, {"venue": venue}, fetch)


def plan(
    settings: Settings,
    *,
    now: datetime,
    exchange_factory: ExchangeFactory = make_exchange,
    retry_on: tuple[type[BaseException], ...] = (),
    sleep: Callable[[float], None] = time.sleep,
    venues: Sequence[str] | None = None,
) -> PlanResult:
    """Dla każdej giełdy wczytuje rynki i buduje zadania (migawka rynków + świece par).

    Awaria jednej giełdy trafia do errors i nie zatrzymuje pozostałych.
    """
    cfg = settings.ccxt
    now_utc = now.astimezone(UTC)
    history_start = day_start(settings.ingest.history_start)
    jobs: list[Job] = []
    errors: dict[str, str] = {}

    for name in settings.resolve_venues(venues):
        venue_cfg = cfg.venues[name]
        try:
            exchange = exchange_factory(name, venue_cfg.credentials_env)
            with_retry(exchange.load_markets, retry_on=retry_on, sleep=sleep)
            if not exchange.has.get("fetchOHLCV"):
                raise ValueError("giełda nie udostępnia świec OHLCV (fetchOHLCV)")
            pairs, missing = pairs_for_venue(
                exchange.markets, cfg.stable_bases, cfg.currencies, cfg.extra_pairs.get(name, ())
            )
        except Exception as exc:
            errors[f"ccxt:{name}"] = f"[{classify_error(exc)}] {short_message(exc)}"
            continue
        listed = {pair.symbol for pair in pairs}
        for symbol in [*missing, *(s for s in venue_cfg.hourly_pairs if s not in listed)]:
            errors[f"ccxt:{name} {symbol}"] = "para nie jest notowana na giełdzie"
        jobs.append(_markets_job(name, pairs))
        jobs.extend(
            _ohlcv_job(
                name,
                exchange,
                pair,
                history_start=history_start,
                now=now_utc,
                page_limit=venue_cfg.page_limit,
                page_window=venue_cfg.page_window,
                retry_on=retry_on,
                sleep=sleep,
                timeframe=timeframe,
            )
            for timeframe in (TIMEFRAME, HOURLY)
            for pair in pairs
            if timeframe == TIMEFRAME or venue_cfg.hourly or pair.symbol in venue_cfg.hourly_pairs
        )
    return PlanResult(jobs, errors)
