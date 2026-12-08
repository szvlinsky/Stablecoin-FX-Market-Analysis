"""Wykrywanie nowych i zmienionych rekordów względem ostatniej zapisanej wersji."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AppendStats:
    n_new: int
    n_changed: int
    n_unchanged: int

    @property
    def n_written(self) -> int:
        return self.n_new + self.n_changed


def _same(a: object, b: object) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def diff_records(
    existing: Mapping[tuple[Any, ...], tuple[Any, ...]],
    rows: Sequence[Mapping[str, Any]],
    key: Sequence[str],
    values: Sequence[str],
) -> tuple[list[Mapping[str, Any]], AppendStats]:
    """Zwraca rekordy do zapisania (nowe lub ze zmienionymi wartościami) i statystyki.

    Duplikaty klucza w jednej partii: wygrywa ostatni. Rekordy niezmienione nie są zapisywane,
    dzięki czemu ponowne pobranie zakładki dni nie powiela danych.
    """
    latest_in_batch: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in rows:
        latest_in_batch[tuple(row[k] for k in key)] = row

    to_write: list[Mapping[str, Any]] = []
    n_new = n_changed = n_unchanged = 0
    for record_key, row in latest_in_batch.items():
        stored = existing.get(record_key)
        incoming = tuple(row[v] for v in values)
        if stored is None:
            n_new += 1
        elif all(_same(a, b) for a, b in zip(stored, incoming, strict=True)):
            n_unchanged += 1
            continue
        else:
            n_changed += 1
        to_write.append(row)
    return to_write, AppendStats(n_new, n_changed, n_unchanged)
