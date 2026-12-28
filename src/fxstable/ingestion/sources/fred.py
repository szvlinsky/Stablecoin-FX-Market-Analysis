"""Serie z FRED (VIX, stopy USA, indeksy dolara). Wymaga klucza API w zmiennej środowiskowej.

FRED podaje datę obserwacji, a nie publikacji, więc chwilę dostępności wyznacza kalendarz wydań:
serie dzienne (H.15, VIX) ukazują się następnego dnia roboczego USA, indeksy dolara (H.10)
w poniedziałek po tygodniu obserwacji, a ceny ropy EIA w środę. Święto przesuwa wydanie na kolejny
dzień roboczy. Przyjmujemy początek doby UTC PO dniu wydania, bo godzina bywa późna (16:15 w Nowym
Jorku).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from fxstable.ingestion.datasets import FRED
from fxstable.ingestion.sources.base import (
    FetchOutput,
    Job,
    JsonGetter,
    PlanResult,
    day_start,
    known_output,
)

if TYPE_CHECKING:
    from fxstable.config import Settings


US_BUSINESS_DAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())
RELEASE_WEEKDAY = {"monday": 0, "wednesday": 2}


def available_at(day: date, release: str) -> datetime:
    """Chwila, od której obserwacja z dnia `day` jest znana (reguły w opisie modułu)."""
    observed = pd.Timestamp(day)
    if release == "daily":
        published = observed + US_BUSINESS_DAY
    else:
        next_monday = observed + pd.Timedelta(days=7 - observed.weekday())
        planned = next_monday + pd.Timedelta(days=RELEASE_WEEKDAY[release])
        published = US_BUSINESS_DAY.rollforward(planned)
    return day_start(published.date()) + timedelta(days=1)


def parse_observations(series_id: str, payload: Any, release: str) -> list[dict[str, Any]]:
    """Mapuje odpowiedź series/observations. Wartość '.' (brak) jest pomijana."""
    try:
        observations = payload["observations"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"FRED {series_id}: brak pola 'observations' w odpowiedzi") from exc
    rows: list[dict[str, Any]] = []
    for item in observations:
        try:
            raw_value = item["value"]
            if raw_value == ".":
                continue
            day = date.fromisoformat(item["date"])
            rows.append(
                {
                    "series_id": series_id,
                    "date": day,
                    "value": float(raw_value),
                    "available_at_utc": available_at(day, release),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"FRED {series_id}: nieoczekiwany format rekordu {item!r}") from exc
    return rows


def plan(
    settings: Settings, *, now: datetime, fetch_json: JsonGetter, api_key: str | None
) -> PlanResult:
    cfg = settings.fred
    if not api_key:
        return PlanResult([], {"fred": f"brak zmiennej środowiskowej {cfg.api_key_env}"})
    now_utc = now.astimezone(UTC)
    url = f"{cfg.base_url.rstrip('/')}/series/observations"

    def job(series_id: str, release: str) -> Job:
        def fetch(since: datetime | None) -> FetchOutput:
            start = since.date() if since else settings.ingest.history_start
            params = {
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start.isoformat(),
            }
            rows = parse_observations(series_id, fetch_json(url, params), release)
            return known_output(rows, now_utc)

        return Job("fred", "fred", series_id, FRED, {"series_id": series_id}, fetch)

    return PlanResult([job(sid, c.release) for sid, c in cfg.series.items()], {})
