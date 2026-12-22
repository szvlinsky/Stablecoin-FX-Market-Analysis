"""Stopy polityki banków centralnych z BIS (SDMX-CSV): kontrola carry w modelach kursów."""

from __future__ import annotations

import csv
import io
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

from fxstable.ingestion.datasets import BIS_POLICY_RATES
from fxstable.ingestion.sources.base import (
    FetchOutput,
    Job,
    PlanResult,
    TextGetter,
    day_start,
    keep_available,
)

if TYPE_CHECKING:
    from typing import Any

    from fxstable.config import Settings


def parse_csv(text: str) -> list[dict[str, Any]]:
    """Mapuje SDMX-CSV na wiersze (area, date, value). Nagłówki mogą mieć etykiety po dwukropku
    (`REF_AREA:Reference area`); brakująca wartość obserwacji jest pomijana."""
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict[str, Any]] = []
    for record in reader:
        fields = {str(k).split(":")[0].strip().upper(): v for k, v in record.items() if k}
        try:
            area, period, raw = fields["REF_AREA"], fields["TIME_PERIOD"], fields["OBS_VALUE"]
        except KeyError as exc:
            raise ValueError(
                f"BIS: brak kolumny {exc} w odpowiedzi (są: {sorted(fields)})"
            ) from exc
        if raw is None or raw.strip().lower() in ("", "nan"):  # BIS: "NaN" w weekendy i święta
            continue
        try:
            day = date.fromisoformat(period)
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"BIS {area}: nieoczekiwany rekord {period!r}={raw!r}") from exc
        rows.append(
            {
                "area": area,
                "date": day,
                "value": value,
                # decyzja banku jest publiczna w dniu obowiązywania; dzień zapasu na publikację
                "available_at_utc": day_start(day) + timedelta(days=1),
            }
        )
    return rows


def plan(settings: Settings, *, now: datetime, fetch_text: TextGetter) -> PlanResult:
    cfg = settings.bis
    now_utc = now.astimezone(UTC)
    base = f"{cfg.base_url.rstrip('/')}/data/dataflow/{cfg.dataflow}"

    def job(area: str) -> Job:
        def fetch(since: datetime | None) -> FetchOutput:
            start = since.date() if since else settings.ingest.history_start
            params = {"format": "csv", "startPeriod": start.isoformat()}
            rows = parse_csv(fetch_text(f"{base}/D.{area}", params))
            kept, dropped = keep_available([r for r in rows if r["area"] == area], now_utc)
            return FetchOutput(kept, {"dropped_unavailable": dropped} if dropped else {})

        return Job("bis", "bis", area, BIS_POLICY_RATES, {"area": area}, fetch)

    return PlanResult([job(area) for area in cfg.areas], {})
