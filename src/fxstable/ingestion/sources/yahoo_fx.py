"""Kursy walutowe z Yahoo: dzienne i godzinowe. Zmiana biblioteki (yfinance) dotyka tylko tego
pliku."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import YAHOO_FX, YAHOO_FX_HOURLY
from fxstable.ingestion.errors import classify_error, short_message
from fxstable.ingestion.retry import with_retry
from fxstable.ingestion.sources.base import FetchOutput, Job, PlanResult, day_start, known_output

if TYPE_CHECKING:
    from fxstable.config import Settings

Bar = tuple[date, float, float, float, float]  # data, open, high, low, close
HourBar = tuple[datetime, float, float, float, float]  # początek godziny, open, high, low, close
Downloader = Callable[[str, date, date], list[Bar]]
HourlyDownloader = Callable[[str, date | None], list[HourBar]]

HOURLY_HISTORY = "729d"  # Yahoo odrzuca świece godzinowe starsze niż 730 dni


def _history(ticker: str, **window: str) -> list[HourBar]:
    """Świece z Yahoo. Import leniwy: yfinance jest ciężki."""
    import warnings

    warnings.filterwarnings("ignore", message=r"The inplace keyword in DataFrame\.sort_index")
    import yfinance as yf
    from yfinance.exceptions import YFException

    def call() -> list[HourBar]:
        frame = yf.Ticker(ticker).history(auto_adjust=False, actions=False, **window)
        frame = frame.dropna(subset=["Close"])
        prices = frame[["Open", "High", "Low", "Close"]].astype(float)
        return [
            (stamp.to_pydatetime(), *values)
            for stamp, values in zip(frame.index, prices.itertuples(index=False), strict=True)
        ]

    return with_retry(call, retry_on=(OSError, YFException), tries=3, base_delay=2.0)


def yfinance_download(ticker: str, start: date, end: date) -> list[Bar]:
    """Dzienne świece [start, end)."""
    bars = _history(ticker, start=start.isoformat(), end=end.isoformat(), interval="1d")
    return [(stamp.date(), o, h, lo, c) for stamp, o, h, lo, c in bars]


def yfinance_download_hourly(ticker: str, start: date | None) -> list[HourBar]:
    """Świece godzinowe od `start` albo cała dostępna historia (`None`)."""
    window = {"start": start.isoformat()} if start else {"period": HOURLY_HISTORY}
    return _history(ticker, interval="1h", **window)


def parse_ticker(ticker: str) -> tuple[str, str, str]:
    """'USDTRY=X' -> ('USDTRY', 'USD', 'TRY')."""
    core = ticker.removesuffix("=X")
    if len(core) != 6 or not core.isalpha():
        raise ValueError(f"nieoczekiwany format tickera FX: {ticker!r}")
    return core.upper(), core[:3].upper(), core[3:].upper()


def bar_rows(bars: list[Bar], **labels: str) -> list[dict[str, Any]]:
    """Dzienne świece z dni roboczych; Yahoo bywa, że oddaje też weekendowe (artefakt)."""
    return [
        {
            **labels,
            "date": day,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "available_at_utc": day_start(day) + timedelta(days=1),
        }
        for day, o, h, lo, c in bars
        if day.weekday() < 5
    ]


def bars_to_rows(ticker: str, bars: list[Bar]) -> list[dict[str, Any]]:
    pair, base, quote = parse_ticker(ticker)
    return bar_rows(bars, pair=pair, ticker=ticker, base_ccy=base, quote_ccy=quote)


def _job(ticker: str, history_start: date, now: datetime, download: Downloader) -> Job:
    pair, _, _ = parse_ticker(ticker)

    def fetch(since: datetime | None) -> FetchOutput:
        start = since.date() if since else history_start
        rows = bars_to_rows(ticker, download(ticker, start, now.date() + timedelta(days=1)))
        return known_output(rows, now)

    return Job("yahoo_fx", "yahoo", ticker, YAHOO_FX, {"pair": pair}, fetch)


def _hourly_job(ticker: str, now: datetime, download: HourlyDownloader) -> Job:
    pair, _, _ = parse_ticker(ticker)

    def fetch(since: datetime | None) -> FetchOutput:
        rows = []
        for stamp, o, h, lo, c in download(ticker, since.date() if since else None):
            opened = stamp.astimezone(UTC)
            rows.append(
                {
                    "pair": pair,
                    "ticker": ticker,
                    "open_time_utc": opened,
                    "open": o,
                    "high": h,
                    "low": lo,
                    "close": c,
                    "available_at_utc": opened + timedelta(hours=1),
                }
            )
        return known_output(rows, now)

    return Job("yahoo_fx", "yahoo", f"{ticker} 1h", YAHOO_FX_HOURLY, {"pair": pair}, fetch)


def plan(
    settings: Settings,
    *,
    now: datetime,
    download: Downloader,
    download_hourly: HourlyDownloader = yfinance_download_hourly,
) -> PlanResult:
    jobs: list[Job] = []
    errors: dict[str, str] = {}
    now_utc = now.astimezone(UTC)
    for currency, ticker in settings.yahoo_fx.tickers.items():
        try:
            jobs.append(_job(ticker, settings.ingest.history_start, now_utc, download))
            if currency in settings.yahoo_fx.hourly:
                jobs.append(_hourly_job(ticker, now_utc, download_hourly))
        except Exception as exc:
            errors[f"yahoo_fx:{currency}"] = f"[{classify_error(exc)}] {short_message(exc)}"
    return PlanResult(jobs, errors)
