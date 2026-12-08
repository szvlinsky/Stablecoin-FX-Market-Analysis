from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import YAHOO_MARKET
from fxstable.ingestion.errors import classify_error, short_message
from fxstable.ingestion.sources.base import FetchOutput, Job, PlanResult, day_start, keep_available
from fxstable.ingestion.sources.yahoo_fx import Bar, Downloader
from fxstable.ingestion.sources.yahoo_fx import yfinance_download as yfinance_download

if TYPE_CHECKING:
    from fxstable.config import Settings


def _bars_to_rows(series_name: str, ticker: str, bars: list[Bar]) -> list[dict[str, Any]]:
    return [
        {
            "series": series_name,
            "ticker": ticker,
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


def _job(
    series_name: str,
    ticker: str,
    history_start: date,
    now: datetime,
    download: Downloader,
) -> Job:
    def fetch(since: datetime | None) -> FetchOutput:
        start = since.date() if since else history_start
        rows = _bars_to_rows(
            series_name,
            ticker,
            download(ticker, start, now.date() + timedelta(days=1)),
        )
        kept, dropped = keep_available(rows, now)
        return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

    return Job(
        "yahoo_market",
        "yahoo",
        f"{series_name}:{ticker}",
        YAHOO_MARKET,
        {"series": series_name},
        fetch,
    )


def plan(
    settings: Settings,
    *,
    now: datetime,
    download: Downloader = yfinance_download,
) -> PlanResult:
    jobs: list[Job] = []
    errors: dict[str, str] = {}
    for series_name, ticker in settings.yahoo_market.series.items():
        try:
            jobs.append(
                _job(
                    series_name,
                    ticker,
                    settings.ingest.history_start,
                    now.astimezone(UTC),
                    download,
                )
            )
        except Exception as exc:
            errors[f"yahoo_market:{series_name}"] = f"[{classify_error(exc)}] {short_message(exc)}"
    return PlanResult(jobs, errors)
