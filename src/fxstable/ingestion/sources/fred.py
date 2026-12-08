"""Serie z FRED (VIX, szeroki indeks dolara). Wymaga klucza API w zmiennej środowiskowej."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import FRED
from fxstable.ingestion.sources.base import (
    FetchOutput,
    Job,
    JsonGetter,
    PlanResult,
    day_start,
    keep_available,
)

if TYPE_CHECKING:
    from fxstable.config import Settings


def parse_observations(series_id: str, payload: Any, lag_days: int) -> list[dict[str, Any]]:
    """Mapuje odpowiedź series/observations. Wartość '.' (brak) jest pomijana.

    available_at = data obserwacji + lag_days: reguła konserwatywna z konfiguracji,
    a nie zaobserwowany moment publikacji.
    """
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
                    "available_at_utc": day_start(day) + timedelta(days=lag_days),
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

    def job(series_id: str, lag_days: int) -> Job:
        def fetch(since: datetime | None) -> FetchOutput:
            start = since.date() if since else settings.ingest.history_start
            params = {
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start.isoformat(),
            }
            rows = parse_observations(series_id, fetch_json(url, params), lag_days)
            kept, dropped = keep_available(rows, now_utc)
            return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

        return Job("fred", "fred", series_id, FRED, {"series_id": series_id}, fetch)

    return PlanResult([job(sid, c.lag_days) for sid, c in cfg.series.items()], {})
