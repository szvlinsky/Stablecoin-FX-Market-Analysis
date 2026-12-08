"""Dzienne kursy walutowe z Yahoo (przez yfinance). Zmiana biblioteki dotyka tylko tego pliku."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import YAHOO_FX
from fxstable.ingestion.errors import classify_error, short_message
from fxstable.ingestion.retry import with_retry
from fxstable.ingestion.sources.base import FetchOutput, Job, PlanResult, day_start, keep_available

if TYPE_CHECKING:
    from fxstable.config import Settings

Bar = tuple[date, float, float, float, float]  # data, open, high, low, close
Downloader = Callable[[str, date, date], list[Bar]]


def yfinance_download(ticker: str, start: date, end: date) -> list[Bar]:
    """Dzienne świece [start, end) z Yahoo. Import leniwy: yfinance jest ciężki i opcjonalny."""
    import warnings

    warnings.filterwarnings("ignore", message=r"The inplace keyword in DataFrame\.sort_index")
    import yfinance as yf

    def call() -> list[Bar]:
        frame = yf.Ticker(ticker).history(
            start=start.isoformat(),
            end=end.isoformat(),
            interval="1d",
            auto_adjust=False,
            actions=False,
        )
        bars: list[Bar] = []
        for stamp, row in frame.iterrows():
            close = float(row["Close"])
            if close != close:  # NaN
                continue
            bars.append(
                (stamp.date(), float(row["Open"]), float(row["High"]), float(row["Low"]), close)
            )
        return bars

    return with_retry(call, retry_on=(Exception,), tries=3, base_delay=2.0)


def parse_ticker(ticker: str) -> tuple[str, str, str]:
    """'USDTRY=X' -> ('USDTRY', 'USD', 'TRY')."""
    core = ticker.removesuffix("=X")
    if len(core) != 6 or not core.isalpha():
        raise ValueError(f"nieoczekiwany format tickera FX: {ticker!r}")
    return core.upper(), core[:3].upper(), core[3:].upper()


def bars_to_rows(ticker: str, bars: list[Bar]) -> list[dict[str, Any]]:
    pair, base, quote = parse_ticker(ticker)
    return [
        {
            "pair": pair,
            "ticker": ticker,
            "base_ccy": base,
            "quote_ccy": quote,
            "date": day,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "available_at_utc": day_start(day) + timedelta(days=1),
        }
        for day, o, h, lo, c in bars
        if day.weekday()
        < 5  # Yahoo bywa oddaje świece weekendowe (artefakt); historia ich nie zawiera
    ]


def _job(ticker: str, history_start: date, now: datetime, download: Downloader) -> Job:
    pair, _, _ = parse_ticker(ticker)

    def fetch(since: datetime | None) -> FetchOutput:
        start = since.date() if since else history_start
        rows = bars_to_rows(ticker, download(ticker, start, now.date() + timedelta(days=1)))
        kept, dropped = keep_available(rows, now)
        return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

    return Job("yahoo_fx", "yahoo", ticker, YAHOO_FX, {"pair": pair}, fetch)


def plan(settings: Settings, *, now: datetime, download: Downloader) -> PlanResult:
    jobs: list[Job] = []
    errors: dict[str, str] = {}
    for currency, ticker in settings.yahoo_fx.tickers.items():
        try:
            jobs.append(_job(ticker, settings.ingest.history_start, now.astimezone(UTC), download))
        except Exception as exc:
            errors[f"yahoo_fx:{currency}"] = f"[{classify_error(exc)}] {short_message(exc)}"
    return PlanResult(jobs, errors)
