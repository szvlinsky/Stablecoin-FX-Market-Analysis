"""Dane miesięczne MFW: premia krypto (WP-CPER) i otwartość rachunku kapitałowego (Chinn, Ito).

WP-CPER opisują Graf von Luckner, Koepke i Sgherri (IMF WP/24/133). Wartości to ŚREDNIE MIESIĘCZNE,
więc miesiąc t jest znany dopiero po zakończeniu. Zbiór nie podaje dat publikacji, dlatego
przyjmujemy ostrożnie miesiąc opóźnienia (dostępność od początku miesiąca t+2).
"""

from __future__ import annotations

import io
import re
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from fxstable.ingestion.datasets import IMF_CPER, KAOPEN
from fxstable.ingestion.sources.base import (
    BytesGetter,
    FetchOutput,
    Job,
    PlanResult,
    TextGetter,
    day_start,
    known_output,
)

if TYPE_CHECKING:
    from fxstable.config import Settings

INDICATORS = {
    "BIT_SHD_PT": "premium_pct",
    "BIT_SHD_RT": "parallel_rate",
    "XDC_USD_RT": "official_rate",
    "TVBIT_DEC": "volume_decile",
}
_ATTRIBUTE = re.compile(r'(\w+)="([^"]*)"')


def _months_later(month: date, count: int) -> date:
    index = month.year * 12 + month.month - 1 + count
    return date(index // 12, index % 12 + 1, 1)


def parse_cper(xml: str) -> list[dict[str, Any]]:
    """SDMX 2.1 -> wiersz na walutę i miesiąc z czterema wskaźnikami (brak = None)."""
    rows: dict[tuple[str, str, date], dict[str, Any]] = {}
    for head, body in re.findall(r"<Series ([^>]*)>(.*?)</Series>", xml, flags=re.S):
        series = dict(_ATTRIBUTE.findall(head))
        name = INDICATORS.get(series.get("INDICATOR", ""))
        if name is None:
            raise ValueError(f"MFW WP-CPER: nieznany wskaźnik {series.get('INDICATOR')!r}")
        for item in re.findall(r"<Obs ([^>]*?)/?>", body):
            observation = dict(_ATTRIBUTE.findall(item))
            value = observation.get("OBS_VALUE")
            if value in (None, "", "NaN"):
                continue
            year, month = observation["TIME_PERIOD"].split("-M")
            start = date(int(year), int(month), 1)
            key = (series["CURRENCY"], series.get("COUNTRY", ""), start)
            row = rows.setdefault(
                key,
                {
                    "currency": key[0],
                    "country": key[1],
                    "month": start,
                    **dict.fromkeys(INDICATORS.values()),
                    "available_at_utc": day_start(_months_later(start, 2)),
                },
            )
            row[name] = float(str(value))
    if not rows:
        raise ValueError("MFW WP-CPER: odpowiedź bez obserwacji")
    return list(rows.values())


def parse_kaopen(payload: bytes) -> list[dict[str, Any]]:
    """Indeks Chinna-Ito w skali 0-1. Rok Y publikowany jest po ok. półtora roku."""
    frame = pd.read_stata(io.BytesIO(payload))[["ccode", "year", "ka_open"]].dropna()
    return [
        {
            "country": str(country),
            "year": date(int(year), 1, 1),
            "openness": float(openness),
            "available_at_utc": day_start(date(int(year) + 2, 7, 1)),
        }
        for country, year, openness in frame.itertuples(index=False)
    ]


def plan(
    settings: Settings, *, now: datetime, fetch_text: TextGetter, fetch_bytes: BytesGetter
) -> PlanResult:
    cfg = settings.imf
    now_utc = now.astimezone(UTC)

    # Oba źródła oddają zawsze pełną historię (rewizje wykrywa porównanie z zapisaną wersją).
    def cper(since: datetime | None) -> FetchOutput:
        return known_output(parse_cper(fetch_text(cfg.cper_url, None)), now_utc)

    def kaopen(since: datetime | None) -> FetchOutput:
        return known_output(parse_kaopen(fetch_bytes(cfg.kaopen_url, None)), now_utc)

    return PlanResult(
        [
            Job("imf", "imf", "WP-CPER", IMF_CPER, {}, cper),
            Job("imf", "kaopen", "KAOPEN", KAOPEN, {}, kaopen),
        ],
        {},
    )
