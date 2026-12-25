import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from fxstable.ingestion.datasets import FRED, Dataset
from fxstable.ingestion.diff import AppendStats, diff_records
from fxstable.ingestion.runner import JobResult, run_job, run_jobs, write_manifest
from fxstable.ingestion.sources.base import FetchOutput, Job

NOW = datetime(2026, 1, 12, 15, 0, tzinfo=UTC)


class MemoryStore:
    """Atrapa magazynu w pamięci o tym samym interfejsie co RawStore."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, tuple[tuple[str, str], ...]], list[dict[str, Any]]] = {}

    def _bucket(self, dataset: Dataset, partition: Mapping[str, str]) -> list[dict[str, Any]]:
        return self.rows.setdefault((dataset.name, tuple(sorted(partition.items()))), [])

    def max_time(self, dataset: Dataset, partition: Mapping[str, str]) -> datetime | None:
        assert dataset.time_col is not None
        times = [r[dataset.time_col] for r in self._bucket(dataset, partition)]
        if not times:
            return None
        newest = max(times)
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
        bucket = self._bucket(dataset, partition)
        existing = {
            tuple(r[k] for k in dataset.key): tuple(r[v] for v in dataset.values) for r in bucket
        }
        to_write, stats = diff_records(existing, rows, dataset.key, dataset.values)
        bucket.extend({**r, "run_id": run_id} for r in to_write)
        return stats


def fred_row(day: int, value: float) -> dict[str, Any]:
    return {
        "series_id": "VIXCLS",
        "date": date(2026, 1, day),
        "value": value,
        "available_at_utc": datetime(2026, 1, day, tzinfo=UTC),
    }


def job(
    label: str, rows: list[dict[str, Any]], seen: list[datetime | None], group: str = "g"
) -> Job:
    def fetch(since: datetime | None) -> FetchOutput:
        seen.append(since)
        return FetchOutput(rows)

    return Job("fred", group, label, FRED, {"series_id": label}, fetch)


def test_first_run_writes_everything_and_second_run_is_incremental() -> None:
    store = MemoryStore()
    seen: list[datetime | None] = []
    first = run_job(
        job("S", [fred_row(5, 1.0), fred_row(6, 2.0)], seen),
        store,
        run_id="r1",
        fetched_at=NOW,
        overlap_days=3,
    )
    assert (first.status, first.n_new) == ("ok", 2)

    second = run_job(
        job("S", [fred_row(5, 1.0), fred_row(6, 2.5), fred_row(7, 3.0)], seen),
        store,
        run_id="r2",
        fetched_at=NOW + timedelta(days=1),
        overlap_days=3,
    )
    assert (second.n_new, second.n_changed, second.n_unchanged) == (1, 1, 1)
    assert seen == [None, datetime(2026, 1, 3, tzinfo=UTC)]  # ostatnia data 6.01 minus 3 dni


def test_no_data_is_empty_at_first_and_stale_once_there_is_history() -> None:
    store = MemoryStore()

    def fetch(rows: list[dict[str, Any]]) -> str:
        return run_job(job("S", rows, []), store, run_id="r", fetched_at=NOW, overlap_days=3).status

    assert [fetch([]), fetch([fred_row(5, 1.0)]), fetch([])] == ["empty", "ok", "stale"]


def test_full_run_ignores_the_history_and_stores_changed_availability() -> None:
    store = MemoryStore()
    seen: list[datetime | None] = []
    run_job(job("S", [fred_row(5, 1.0)], seen), store, run_id="r1", fetched_at=NOW, overlap_days=3)
    later = {**fred_row(5, 1.0), "available_at_utc": NOW}  # ta sama wartość, inna reguła
    result = run_job(job("S", [later], seen), store, run_id="r2", fetched_at=NOW, overlap_days=None)
    assert seen == [None, None]
    assert (result.n_new, result.n_changed) == (0, 1)


def test_errors_are_isolated_per_job() -> None:
    def boom(since: datetime | None) -> FetchOutput:
        raise RuntimeError("padło")

    bad = Job("fred", "g", "BAD", FRED, {"series_id": "BAD"}, boom)
    good = job("GOOD", [fred_row(5, 1.0)], [])
    results = run_jobs(
        [bad, good], MemoryStore(), run_id="r", fetched_at=NOW, overlap_days=3, workers=2
    )
    by_label = {r.label: r for r in results}
    assert by_label["BAD"].status == "error"
    assert by_label["BAD"].error == "RuntimeError: padło"
    assert by_label["GOOD"].status == "ok"


def test_jobs_of_one_group_run_in_order() -> None:
    order: list[str] = []

    def make(label: str) -> Job:
        def fetch(since: datetime | None) -> FetchOutput:
            order.append(label)
            return FetchOutput([])

        return Job("fred", "same", label, FRED, {"series_id": label}, fetch)

    run_jobs(
        [make("a"), make("b"), make("c")],
        MemoryStore(),
        run_id="r",
        fetched_at=NOW,
        overlap_days=1,
        workers=4,
    )
    assert order == ["a", "b", "c"]


def test_on_result_callback_receives_every_result() -> None:
    received: list[JobResult] = []
    run_jobs(
        [job("A", [], [], group="x"), job("B", [], [], group="y")],
        MemoryStore(),
        run_id="r",
        fetched_at=NOW,
        overlap_days=1,
        workers=2,
        on_result=received.append,
    )
    assert sorted(r.label for r in received) == ["A", "B"]


def test_manifest_summarizes_run(tmp_path: Path) -> None:
    results = [
        JobResult("fred", "A", "fred", "ok", n_fetched=2, n_new=2),
        JobResult("fred", "B", "fred", "error", error_kind="network", error="x"),
    ]
    path = tmp_path / "_runs" / "r.json"
    write_manifest(
        path,
        run_id="r",
        fetched_at=NOW,
        config_fingerprint="abc",
        versions={"ccxt": "1"},
        sources=["fred"],
        plan_errors={"ccxt:luno": "[auth] brak kluczy"},
        results=results,
    )
    manifest = json.loads(path.read_text("utf-8"))
    assert manifest["summary"] == {"fred:ok": 1, "fred:error": 1}
    assert manifest["rows_written"] == 2
    assert manifest["plan_errors"] == {"ccxt:luno": "[auth] brak kluczy"}
    assert manifest["config_fingerprint"] == "abc"
