"""Wykonywanie zadań pobierania: przyrostowo, z izolacją błędów i manifestem uruchomienia."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from fxstable.ingestion.datasets import Dataset
from fxstable.ingestion.diff import AppendStats
from fxstable.ingestion.errors import classify_error, short_message
from fxstable.ingestion.sources.base import Job


class Store(Protocol):
    def max_time(self, dataset: Dataset, partition: Mapping[str, str]) -> datetime | None: ...

    def append(
        self,
        dataset: Dataset,
        partition: Mapping[str, str],
        rows: Sequence[Mapping[str, Any]],
        *,
        run_id: str,
        fetched_at: datetime,
    ) -> AppendStats: ...


@dataclass(frozen=True)
class JobResult:
    source: str
    label: str
    dataset: str
    status: str  # ok | empty (brak historii) | stale (jest historia, brak odpowiedzi) | error
    n_fetched: int = 0
    n_new: int = 0
    n_changed: int = 0
    n_unchanged: int = 0
    notes: dict[str, int | str] = field(default_factory=dict)
    error_kind: str | None = None
    error: str | None = None


def new_run_id(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def run_job(
    job: Job, store: Store, *, run_id: str, fetched_at: datetime, overlap_days: int | None
) -> JobResult:
    """`overlap_days=None` pobiera całą historię od nowa (np. po zmianie reguły dostępności)."""
    try:
        last = store.max_time(job.dataset, job.partition)
        since = None if last is None or overlap_days is None else last - timedelta(overlap_days)
        output = job.fetch(since)
        stats = store.append(
            job.dataset, job.partition, output.rows, run_id=run_id, fetched_at=fetched_at
        )
    except Exception as exc:
        return JobResult(
            job.source,
            job.label,
            job.dataset.name,
            "error",
            error_kind=classify_error(exc),
            error=short_message(exc),
        )
    status = "ok" if output.rows else ("empty" if last is None else "stale")
    return JobResult(
        job.source,
        job.label,
        job.dataset.name,
        status,
        n_fetched=len(output.rows),
        n_new=stats.n_new,
        n_changed=stats.n_changed,
        n_unchanged=stats.n_unchanged,
        notes=output.notes,
    )


def run_jobs(
    jobs: Sequence[Job],
    store: Store,
    *,
    run_id: str,
    fetched_at: datetime,
    overlap_days: int | None,
    workers: int,
    on_result: Callable[[JobResult], None] | None = None,
) -> list[JobResult]:
    """Zadania jednej grupy (np. giełdy) idą kolejno (limity API); grupy równolegle."""
    groups: dict[str, list[Job]] = defaultdict(list)
    for job in jobs:
        groups[job.group].append(job)
    lock = threading.Lock()

    def run_group(group_jobs: list[Job]) -> list[JobResult]:
        results: list[JobResult] = []
        for job in group_jobs:
            result = run_job(
                job, store, run_id=run_id, fetched_at=fetched_at, overlap_days=overlap_days
            )
            results.append(result)
            if on_result is not None:
                with lock:
                    on_result(result)
        return results

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run_group, group_jobs) for group_jobs in groups.values()]
        return [result for future in futures for result in future.result()]


def write_manifest(
    path: Path,
    *,
    run_id: str,
    fetched_at: datetime,
    config_fingerprint: str,
    versions: Mapping[str, str],
    sources: Sequence[str],
    plan_errors: Mapping[str, str],
    results: Sequence[JobResult],
) -> None:
    """Zapisuje manifest uruchomienia: co, kiedy, jakimi wersjami i z jakim wynikiem."""
    counts: dict[str, int] = defaultdict(int)
    for result in results:
        counts[f"{result.source}:{result.status}"] += 1
    manifest = {
        "run_id": run_id,
        "fetched_at_utc": fetched_at.astimezone(UTC).isoformat(),
        "config_fingerprint": config_fingerprint,
        "versions": dict(versions),
        "sources": list(sources),
        "plan_errors": dict(plan_errors),
        "summary": dict(counts),
        "rows_written": sum(r.n_new + r.n_changed for r in results),
        "results": [asdict(r) for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8", newline="\n")
