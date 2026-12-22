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


def keep_available(
    rows: Sequence[dict[str, Any]], now: datetime
) -> tuple[list[dict[str, Any]], int]:
    """Odrzuca rekordy, które w chwili now nie mogły być jeszcze znane (available_at_utc > now).

    Jedna zasada dla wszystkich źródeł: nie zapisujemy świec niedomkniętych, dzisiejszych
    kursów dziennych ani obserwacji z przyszłości.
    """
    kept = [r for r in rows if r["available_at_utc"] <= now]
    return kept, len(rows) - len(kept)
