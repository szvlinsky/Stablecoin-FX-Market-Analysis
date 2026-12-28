from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from typing import Any

import pytest

from fxstable.config import Settings
from fxstable.ingestion.sources import fear_greed

NOW = datetime(2026, 1, 12, 15, 0, tzinfo=UTC)


def stamp(day: date) -> str:
    return str(int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()))


def payload(*days: date) -> dict[str, Any]:
    data = [{"value": str(40 + i), "timestamp": stamp(d)} for i, d in enumerate(days)]
    return {"name": "Fear and Greed Index", "data": data}


def test_parse_index_maps_value_date_and_availability() -> None:
    (row,) = fear_greed.parse_index(payload(date(2026, 1, 9)))
    assert row["date"] == date(2026, 1, 9)
    assert row["value"] == 40.0
    assert row["available_at_utc"] == datetime(2026, 1, 10, tzinfo=UTC)


@pytest.mark.parametrize(
    "bad", [[], {"oops": 1}, {"data": []}, {"data": [{"value": "x", "timestamp": "1"}]}]
)
def test_parse_index_rejects_unexpected_format(bad: Any) -> None:
    with pytest.raises(ValueError, match="Fear & Greed"):
        fear_greed.parse_index(bad)


def test_job_requests_full_history_and_drops_unavailable(
    make_settings: Callable[..., Settings],
) -> None:
    calls: list[tuple[str, Mapping[str, str] | None]] = []

    def fetch_json(url: str, params: Mapping[str, str] | None = None) -> Any:
        calls.append((url, params))
        return payload(date(2026, 1, 9), date(2026, 1, 12))  # dzisiejszy jeszcze nieznany

    (job,) = fear_greed.plan(make_settings(), now=NOW, fetch_json=fetch_json).jobs
    output = job.fetch(None)
    assert [r["date"] for r in output.rows] == [date(2026, 1, 9)]
    assert output.notes == {"dropped_unavailable": 1}
    assert calls == [("https://example.test/fng/", {"limit": "0", "format": "json"})]
