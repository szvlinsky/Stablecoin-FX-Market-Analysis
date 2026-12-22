"""Argentyna z ArgentinaDatos: stopa depozytów 30-dniowych (carry) oraz kursy MEP i CCL."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import ARGENTINA_RATES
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


def parse_series(series: str, payload: Any, lag_days: int) -> list[dict[str, Any]]:
    """Stopa (`valor`, ułamek) w procentach jak w BIS; kurs jako średnia `compra` i `venta`.

    available_at = data obserwacji + lag_days: reguła z konfiguracji, nie zaobserwowany moment
    publikacji.
    """
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"ArgentinaDatos {series}: oczekiwano niepustej listy")
    rows: list[dict[str, Any]] = []
    for item in payload:
        try:
            day = date.fromisoformat(item["fecha"])
            if "valor" in item:
                value = 100 * float(item["valor"])
            else:
                value = (float(item["compra"]) + float(item["venta"])) / 2
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"ArgentinaDatos {series}: nieoczekiwany format rekordu {item!r}"
            ) from exc
        available = day_start(day) + timedelta(days=lag_days)
        rows.append({"series": series, "date": day, "value": value, "available_at_utc": available})
    return rows


def plan(settings: Settings, *, now: datetime, fetch_json: JsonGetter) -> PlanResult:
    cfg = settings.argentina
    now_utc = now.astimezone(UTC)

    def job(series: str, path: str, lag_days: int) -> Job:
        def fetch(since: datetime | None) -> FetchOutput:  # API zwraca zawsze pełną historię
            payload = fetch_json(f"{cfg.base_url.rstrip('/')}/{path}", None)
            rows = parse_series(series, payload, lag_days)
            start = settings.ingest.history_start
            kept, dropped = keep_available([r for r in rows if r["date"] >= start], now_utc)
            return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

        return Job("argentina", "argentina", series, ARGENTINA_RATES, {"series": series}, fetch)

    return PlanResult([job(name, c.path, c.lag_days) for name, c in cfg.series.items()], {})
