from collections.abc import Callable

import pytest

from fxstable.ingestion.retry import with_retry


class FlakyError(Exception):
    pass


def failing_n_times(n: int) -> tuple[list[int], Callable[[], str]]:
    calls: list[int] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) <= n:
            raise FlakyError("tymczasowy bĹ‚Ä…d")
        return "ok"

    return calls, fn


def test_returns_result_after_transient_failures() -> None:
    calls, fn = failing_n_times(2)
    sleeps: list[float] = []
    result = with_retry(fn, retry_on=(FlakyError,), sleep=sleeps.append)
    assert result == "ok"
    assert len(calls) == 3
    assert sleeps == [1.5, 3.0]


def test_raises_after_last_attempt() -> None:
    calls, fn = failing_n_times(10)
    with pytest.raises(FlakyError):
        with_retry(fn, retry_on=(FlakyError,), tries=3, sleep=lambda _: None)
    assert len(calls) == 3


def test_does_not_retry_other_exceptions() -> None:
    calls: list[int] = []

    def fn() -> None:
        calls.append(1)
        raise KeyError("bĹ‚Ä…d logiczny")

    with pytest.raises(KeyError):
        with_retry(fn, retry_on=(FlakyError,), sleep=lambda _: None)
    assert len(calls) == 1
