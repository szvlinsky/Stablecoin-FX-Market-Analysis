"""Crypto Fear & Greed Index z alternative.me (historia dzienna, jedna seria)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import FEAR_GREED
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


def parse_index(payload: Any) -> list[dict[str, Any]]:
    """Mapuje odpowiedź /fng/?limit=0 (obiekt z listą `data`: value, timestamp w sekundach UTC).

    Wartość z dnia d uznajemy za dostępną od północy dnia d+1 (jak w pozostałych źródłach
    dziennych): nie zakładamy, o której godzinie dnia d indeks został opublikowany.
    """
    try:
        items = payload["data"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Fear & Greed: oczekiwano obiektu z kluczem 'data'") from exc
    if not isinstance(items, list) or not items:
        raise ValueError("Fear & Greed: oczekiwano niepustej listy 'data'")
    rows: list[dict[str, Any]] = []
    for item in items:
        try:
            day = datetime.fromtimestamp(int(item["timestamp"]), UTC).date()
            rows.append(
                {
                    "date": day,
                    "value": float(item["value"]),
                    "available_at_utc": day_start(day) + timedelta(days=1),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Fear & Greed: nieoczekiwany format rekordu {item!r}") from exc
    return rows


def plan(settings: Settings, *, now: datetime, fetch_json: JsonGetter) -> PlanResult:
    url = settings.fear_greed.url
    now_utc = now.astimezone(UTC)

    def fetch(since: datetime | None) -> FetchOutput:  # historia jest mała: zawsze pełna
        payload = fetch_json(url, {"limit": "0", "format": "json"})
        kept, dropped = keep_available(parse_index(payload), now_utc)
        return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

    job = Job("fear_greed", "fear_greed", "Fear & Greed", FEAR_GREED, {}, fetch)
    return PlanResult([job], {})
