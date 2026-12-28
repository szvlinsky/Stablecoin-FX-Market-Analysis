"""Rejestr źródeł: nazwa -> plan pobierania z prawdziwymi zależnościami (sieć, klucze API)."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from datetime import datetime

import ccxt

from fxstable.config import Settings
from fxstable.ingestion.http import get_bytes, get_json, get_text, post_json
from fxstable.ingestion.sources import (
    argentina,
    bis,
    bluelytics,
    bolivia,
    ccxt_ohlcv,
    defillama,
    fear_greed,
    fixings,
    fred,
    imf,
    p2p,
    yahoo_fx,
    yahoo_market,
)
from fxstable.ingestion.sources.base import Job, PlanResult

Planner = Callable[[Settings, datetime], PlanResult]

# Giełdy (ccxt) mają dodatkowy wybór `venues`, dlatego buduje je `collect_plans`.
SOURCES: dict[str, Planner] = {
    "yahoo_fx": lambda s, now: yahoo_fx.plan(s, now=now, download=yahoo_fx.yfinance_download),
    "yahoo_market": lambda s, now: yahoo_market.plan(s, now=now),
    "bluelytics": lambda s, now: bluelytics.plan(s, now=now, fetch_json=get_json),
    "defillama": lambda s, now: defillama.plan(s, now=now, fetch_json=get_json),
    "fred": lambda s, now: fred.plan(
        s, now=now, fetch_json=get_json, api_key=os.environ.get(s.fred.api_key_env)
    ),
    "fear_greed": lambda s, now: fear_greed.plan(s, now=now, fetch_json=get_json),
    "bis": lambda s, now: bis.plan(s, now=now, fetch_text=get_text),
    "argentina": lambda s, now: argentina.plan(s, now=now, fetch_json=get_json),
    "fixings": lambda s, now: fixings.plan(s, now=now, fetch_json=get_json, fetch_bytes=get_bytes),
    "imf": lambda s, now: imf.plan(s, now=now, fetch_text=get_text, fetch_bytes=get_bytes),
    "bolivia": lambda s, now: bolivia.plan(s, now=now, fetch_text=get_text),
    "p2p": lambda s, now: p2p.plan(s, now=now, fetch_json=get_json, post_json=post_json),
}
SOURCE_NAMES = ("ccxt", *SOURCES)


def collect_plans(
    settings: Settings,
    sources: Sequence[str],
    *,
    now: datetime,
    venues: Sequence[str] | None = None,
    log: Callable[[str], None] = lambda message: None,
) -> PlanResult:
    unknown = sorted(set(sources) - set(SOURCE_NAMES))
    if unknown:
        raise ValueError(f"Nieznane źródła: {unknown}; dostępne: {list(SOURCE_NAMES)}")

    jobs: list[Job] = []
    errors: dict[str, str] = {}
    for name in sources:
        log(f"Planowanie: {name}")
        if name == "ccxt":
            result = ccxt_ohlcv.plan(
                settings, now=now, retry_on=(ccxt.NetworkError,), venues=venues
            )
        else:
            result = SOURCES[name](settings, now)
        jobs.extend(result.jobs)
        errors.update(result.errors)
    return PlanResult(jobs, errors)
