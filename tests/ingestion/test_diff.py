from datetime import date
from typing import Any

from fxstable.ingestion.diff import AppendStats, diff_records

KEY = ("series", "date")
VALUES = ("value",)


def row(day: int, value: float) -> dict[str, Any]:
    return {"series": "S", "date": date(2026, 1, day), "value": value}


def stored(day: int, value: float) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    return ((("S"), date(2026, 1, day)), (value,))


def test_new_rows_are_written() -> None:
    to_write, stats = diff_records({}, [row(1, 1.0), row(2, 2.0)], KEY, VALUES)
    assert len(to_write) == 2
    assert stats == AppendStats(n_new=2, n_changed=0, n_unchanged=0)


def test_unchanged_rows_are_skipped() -> None:
    existing = dict([stored(1, 1.0)])
    to_write, stats = diff_records(existing, [row(1, 1.0)], KEY, VALUES)
    assert to_write == []
    assert stats == AppendStats(0, 0, 1)


def test_changed_values_are_written_as_new_versions() -> None:
    existing = dict([stored(1, 1.0)])
    to_write, stats = diff_records(existing, [row(1, 1.5)], KEY, VALUES)
    assert [r["value"] for r in to_write] == [1.5]
    assert stats == AppendStats(0, 1, 0)
    assert stats.n_written == 1


def test_nan_equals_nan() -> None:
    existing = dict([stored(1, float("nan"))])
    to_write, stats = diff_records(existing, [row(1, float("nan"))], KEY, VALUES)
    assert to_write == []
    assert stats.n_unchanged == 1


def test_duplicate_keys_in_one_batch_keep_the_last() -> None:
    to_write, stats = diff_records({}, [row(1, 1.0), row(1, 2.0)], KEY, VALUES)
    assert [r["value"] for r in to_write] == [2.0]
    assert stats.n_new == 1
