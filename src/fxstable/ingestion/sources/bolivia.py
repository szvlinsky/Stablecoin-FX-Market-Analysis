"""Boliwia: archiwum ofert Binance P2P i kurs banku centralnego (Mauricio Foronda, CC BY 4.0).

To jedyny znaleziony publiczny zapis historii P2P: zrzuty co kilkanaście minut od 08.2024.
Kurs referencyjny banku centralnego istnieje od 1.12.2025, a od 29.06.2026 kurs oficjalny powstaje
z zakupów dolarów przez banki. Do 23.09.2026 była to średnia ważona transakcji z godzin 0:00-17:00
ogłaszana o 20:00 (uchwała BCB 88/2026), od 24.09.2026 jest to mediana ważona transakcji od 17:01
poprzedniego dnia do 17:00, ogłaszana o 23:30 (uchwała BCB 142/2026).
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fxstable.ingestion.datasets import OFFICIAL_FIXINGS, P2P_PRICES
from fxstable.ingestion.sources.base import (
    FetchOutput,
    Job,
    PlanResult,
    TextGetter,
    day_start,
    known_output,
)

if TYPE_CHECKING:
    from fxstable.config import Settings

SIDES = {"buy": "compra", "sell": "venta"}
RATE_FILES = ("referencial_bcb", "oficial")  # późniejszy plik ma pierwszeństwo
RATE_START = date(2025, 12, 1)
LA_PAZ = timedelta(hours=4)  # UTC-4 przez cały rok


def _number(text: str | None) -> float | None:
    return float(text) if text else None


def parse_side(text: str, side: str) -> list[dict[str, Any]]:
    """Zrzuty jednej strony rynku: `timestamp,low,high,median,vwap,naive`."""
    rows = []
    try:
        for record in csv.DictReader(io.StringIO(text)):
            moment = datetime.fromisoformat(record["timestamp"]).astimezone(UTC)
            rows.append(
                {
                    "platform": "binance_p2p",
                    "fiat": "BOB",
                    "side": side,
                    "time_utc": moment,
                    **{name: _number(record[name]) for name in ("low", "high", "median", "vwap")},
                    "available_at_utc": moment,
                }
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Boliwia P2P: nieoczekiwany format pliku ({exc})") from exc
    return rows


def parse_rate(text: str) -> list[dict[str, Any]]:
    """Kurs na dzień d powstaje z transakcji do 17:00 dnia d-1; znany najpóźniej o północy."""
    rows = []
    try:
        for record in csv.DictReader(io.StringIO(text)):
            day = date.fromisoformat(record["timestamp"])
            if day < RATE_START:
                continue
            start = day_start(day) + LA_PAZ
            rows.append(
                {
                    "source": "bolivia",
                    "base_ccy": "USD",
                    "quote_ccy": "BOB",
                    "date": day,
                    "value": float(record["value"]),
                    "quoted_from_utc": start - timedelta(days=1),
                    "quoted_to_utc": start,
                    "available_at_utc": start,
                }
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Boliwia, kurs oficjalny: nieoczekiwany format pliku ({exc})") from exc
    return rows


def plan(settings: Settings, *, now: datetime, fetch_text: TextGetter) -> PlanResult:
    base = settings.bolivia.base_url.rstrip("/")
    now_utc = now.astimezone(UTC)

    def side_job(side: str) -> Job:
        def fetch(since: datetime | None) -> FetchOutput:  # plik zawiera całą historię
            text = fetch_text(f"{base}/binance/{SIDES[side]}.csv", None)
            rows = parse_side(text, side)
            fresh = [r for r in rows if since is None or r["time_utc"] >= since]
            return known_output(fresh, now_utc)

        partition = {"platform": "binance_p2p", "fiat": "BOB", "side": side}
        return Job("bolivia", "bolivia", f"P2P BOB {side}", P2P_PRICES, partition, fetch)

    def rate(since: datetime | None) -> FetchOutput:
        texts = [fetch_text(f"{base}/{name}/compra.csv", None) for name in RATE_FILES]
        return known_output([row for text in texts for row in parse_rate(text)], now_utc)

    partition = {"source": "bolivia"}
    jobs = [side_job(side) for side in SIDES]
    jobs.append(Job("bolivia", "bolivia", "kurs BCB", OFFICIAL_FIXINGS, partition, rate))
    return PlanResult(jobs, {})
