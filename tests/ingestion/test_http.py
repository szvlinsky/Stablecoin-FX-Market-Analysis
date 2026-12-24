from typing import Any

import httpx
import pytest

from fxstable.ingestion import http, retry

URL = "https://example.test/data"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Response]:
    """Kolejka odpowiedzi serwera; ponowienia nie czekają."""
    queue: list[httpx.Response] = []

    def request(method: str, url: str, **options: Any) -> httpx.Response:
        response = queue.pop(0)
        response.request = httpx.Request(
            method, url, params=options["params"], json=options["json"]
        )
        return response

    monkeypatch.setattr(httpx, "request", request)
    defaults = retry.with_retry.__kwdefaults__ or {}
    monkeypatch.setitem(defaults, "sleep", lambda seconds: None)
    return queue


def test_temporary_errors_are_retried(server: list[httpx.Response]) -> None:
    server += [httpx.Response(503), httpx.Response(429), httpx.Response(200, json={"ok": 1})]
    assert http.get_json(URL) == {"ok": 1}
    server += [httpx.Response(503) for _ in range(4)]
    with pytest.raises(http.RetryableHttpError, match="HTTP 503 dla example.test"):
        http.get_text(URL)


def test_missing_page_is_a_separate_error_without_retries(server: list[httpx.Response]) -> None:
    server += [httpx.Response(404), httpx.Response(200, content=b"x")]
    with pytest.raises(http.NotFoundError):
        http.get_bytes(URL)
    assert http.get_bytes(URL) == b"x"  # druga odpowiedź została w kolejce


def test_other_client_errors_are_raised(server: list[httpx.Response]) -> None:
    server.append(httpx.Response(403))
    with pytest.raises(httpx.HTTPStatusError):
        http.post_json(URL, {"a": 1})
