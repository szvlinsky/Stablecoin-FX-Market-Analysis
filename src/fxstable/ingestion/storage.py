"""Zapis raw: Parquet append-only, przyrostowo. Nic nie jest nadpisywane ani usuwane.

Układ: <root>/<zbiór>/<kolumna=wartość>/.../part-<run_id>.parquet. Każde uruchomienie dopisuje
tylko rekordy nowe lub ze zmienionymi wartościami; ostatnia wersja rekordu to ta z najnowszym
fetched_at_utc.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from fxstable.ingestion.datasets import Dataset
from fxstable.ingestion.diff import AppendStats, diff_records

_ARROW_TYPES = {
    "string": pa.string(),
    "float64": pa.float64(),
    "bool": pa.bool_(),
    "timestamp": pa.timestamp("us", tz="UTC"),
    "date": pa.date32(),
}
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def safe_part(value: str) -> str:
    """Bezpieczna nazwa katalogu partycji ('USDT/TRY' -> 'USDT-TRY')."""
    return _UNSAFE.sub("_", value.replace("/", "-"))


def arrow_schema(dataset: Dataset) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW_TYPES[c.dtype]) for c in dataset.all_columns])


class RawStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def partition_dir(self, dataset: Dataset, partition: Mapping[str, str]) -> Path:
        path = self.root / dataset.name
        for column in dataset.partition:
            path = path / f"{column}={safe_part(partition[column])}"
        return path

    def _files(self, dataset: Dataset, partition: Mapping[str, str]) -> list[Path]:
        return sorted(self.partition_dir(dataset, partition).glob("part-*.parquet"))

    def _read(
        self, dataset: Dataset, partition: Mapping[str, str], columns: list[str] | None = None
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in self._files(dataset, partition):
            rows.extend(pq.read_table(path, columns=columns).to_pylist())
        return rows

    def latest(
        self, dataset: Dataset, partition: Mapping[str, str]
    ) -> dict[tuple[Any, ...], tuple[Any, ...]]:
        """Ostatnia zapisana wersja każdego rekordu partycji: klucz -> wartości."""
        rows = self._read(dataset, partition)
        rows.sort(key=lambda r: r["fetched_at_utc"])
        return {tuple(r[k] for k in dataset.key): tuple(r[v] for v in dataset.values) for r in rows}

    def max_time(self, dataset: Dataset, partition: Mapping[str, str]) -> datetime | None:
        """Najpóźniejszy zapisany czas (UTC) albo None, gdy partycja jest pusta."""
        if dataset.time_col is None:
            return None
        values = [r[dataset.time_col] for r in self._read(dataset, partition, [dataset.time_col])]
        if not values:
            return None
        newest = max(values)
        if isinstance(newest, datetime):
            return newest.astimezone(UTC)
        return datetime(newest.year, newest.month, newest.day, tzinfo=UTC)

    def append(
        self,
        dataset: Dataset,
        partition: Mapping[str, str],
        rows: Sequence[Mapping[str, Any]],
        *,
        run_id: str,
        fetched_at: datetime,
    ) -> AppendStats:
        """Dopisuje rekordy nowe lub zmienione; niezmienione pomija. Zwraca statystyki."""
        to_write, stats = diff_records(
            self.latest(dataset, partition), rows, dataset.key, dataset.values
        )
        if not to_write:
            return stats
        records = [{**row, "fetched_at_utc": fetched_at, "run_id": run_id} for row in to_write]
        table = pa.Table.from_pylist(records, schema=arrow_schema(dataset))
        directory = self.partition_dir(dataset, partition)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"part-{run_id}.parquet"
        temporary = directory / f"part-{run_id}.parquet.tmp"
        pq.write_table(table, temporary, compression="zstd")
        temporary.replace(target)  # zapis atomowy: bez połowicznych plików
        return stats
