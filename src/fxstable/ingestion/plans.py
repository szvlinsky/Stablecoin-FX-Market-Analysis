"""Klej: buduje plan pobierania dla wybranych źródeł z prawdziwymi zależnościami (sieć)."""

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

SOURCE_NAMES = (
    "ccxt",
    "yahoo_fx",
    "yahoo_market",
    "bluelytics",
    "defillama",
    "fred",
    "fear_greed",
    "bis",
    "argentina",
    "fixings",
    "imf",
    "bolivia",
    "p2p",
)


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
        elif name == "yahoo_fx":
            result = yahoo_fx.plan(settings, now=now, download=yahoo_fx.yfinance_download)
        elif name == "yahoo_market":
            result = yahoo_market.plan(settings, now=now, download=yahoo_market.yfinance_download)
        elif name == "bluelytics":
            result = bluelytics.plan(settings, now=now, fetch_json=get_json)
        elif name == "defillama":
            result = defillama.plan(settings, now=now, fetch_json=get_json)
        elif name == "fear_greed":
            result = fear_greed.plan(settings, now=now, fetch_json=get_json)
        elif name == "bis":
            result = bis.plan(settings, now=now, fetch_text=get_text)
        elif name == "argentina":
            result = argentina.plan(settings, now=now, fetch_json=get_json)
        elif name == "fixings":
            result = fixings.plan(settings, now=now, fetch_json=get_json, fetch_bytes=get_bytes)
        elif name == "imf":
            result = imf.plan(settings, now=now, fetch_text=get_text, fetch_bytes=get_bytes)
        elif name == "bolivia":
            result = bolivia.plan(settings, now=now, fetch_text=get_text)
        elif name == "p2p":
            result = p2p.plan(settings, now=now, fetch_json=get_json, post_json=post_json)
        else:
            api_key = os.environ.get(settings.fred.api_key_env)
            result = fred.plan(settings, now=now, fetch_json=get_json, api_key=api_key)
        jobs.extend(result.jobs)
        errors.update(result.errors)
    return PlanResult(jobs, errors)
