"""Kurs oficjalny i blue dla ARS z Bluelytics (historia dzienna)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import BLUELYTICS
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

RATE_TYPES = {"oficial": "oficial", "blue": "blue"}


def parse_evolution(payload: Any) -> list[dict[str, Any]]:
    """Mapuje odpowiedź /v2/evolution.json (lista rekordów: date, source, value_buy/sell)."""
    if not isinstance(payload, list) or not payload:
        raise ValueError("Bluelytics: oczekiwano niepustej listy rekordów")
    rows: list[dict[str, Any]] = []
    for item in payload:
        try:
            rate_type = RATE_TYPES.get(str(item["source"]).strip().lower())
            if rate_type is None:
                continue
            day = date.fromisoformat(str(item["date"])[:10])
            rows.append(
                {
                    "rate_type": rate_type,
                    "date": day,
                    "value_buy": float(item["value_buy"]),
                    "value_sell": float(item["value_sell"]),
                    "available_at_utc": day_start(day) + timedelta(days=1),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Bluelytics: nieoczekiwany format rekordu {item!r}") from exc
    return rows


def plan(settings: Settings, *, now: datetime, fetch_json: JsonGetter) -> PlanResult:
    url = settings.bluelytics.url
    now_utc = now.astimezone(UTC)

    def fetch(since: datetime | None) -> FetchOutput:  # historia jest mała: zawsze pełna
        kept, dropped = keep_available(parse_evolution(fetch_json(url, None)), now_utc)
        return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

    job = Job("bluelytics", "bluelytics", "ARS oficial+blue", BLUELYTICS, {}, fetch)
    return PlanResult([job], {})
