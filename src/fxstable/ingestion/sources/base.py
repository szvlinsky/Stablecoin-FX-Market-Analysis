"""Wspólny kontrakt źródeł: źródło zwraca plan (listę zadań), runner je wykonuje."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from fxstable.ingestion.datasets import Dataset

JsonGetter = Callable[[str, Mapping[str, str] | None], Any]
"""get(url, params) -> zdekodowany JSON. Wstrzykiwany, więc testy nie dotykają sieci."""

TextGetter = Callable[[str, Mapping[str, str] | None], str]
"""get(url, params) -> treść odpowiedzi jako tekst (np. CSV)."""

BytesGetter = Callable[[str, Mapping[str, str] | None], bytes]
"""get(url, params) -> surowe bajty odpowiedzi (np. ZIP, plik Stata)."""

JsonPoster = Callable[[str, Mapping[str, Any]], Any]
"""post(url, treść JSON) -> zdekodowany JSON."""


@dataclass(frozen=True)
class FetchOutput:
    rows: list[dict[str, Any]]
    notes: dict[str, int | str] = field(default_factory=dict)


@dataclass(frozen=True)
class Job:
    """Jedno pobranie jednej serii. fetch(since) dostaje początek zakresu (UTC) albo None."""

    source: str
    group: str  # zadania jednej grupy (np. giełdy) wykonują się kolejno, grupy równolegle
    label: str
    dataset: Dataset
    partition: dict[str, str]
    fetch: Callable[[datetime | None], FetchOutput]


@dataclass(frozen=True)
class PlanResult:
    jobs: list[Job]
    errors: dict[str, str]  # element planu, którego nie udało się zbudować -> opis błędu


def day_start(day: date) -> datetime:
    """Północ UTC danego dnia."""
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def known_output(
    rows: Sequence[dict[str, Any]], now: datetime, notes: Mapping[str, int | str] | None = None
) -> FetchOutput:
    """Wynik pobrania bez rekordów, które w chwili `now` nie mogły być znane (available_at_utc).

    Jedna zasada dla wszystkich źródeł: nie zapisujemy świec niedomkniętych, dzisiejszych
    kursów dziennych ani obserwacji z przyszłości.
    """
    kept = [r for r in rows if r["available_at_utc"] <= now]
    dropped = len(rows) - len(kept)
    return FetchOutput(
        kept, {**(notes or {}), **({"dropped_unavailable": dropped} if dropped else {})}
    )
