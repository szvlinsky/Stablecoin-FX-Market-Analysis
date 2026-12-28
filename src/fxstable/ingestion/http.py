"""Klient HTTP z ponawianiem: jedyne miejsce, które zna bibliotekę httpx."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from fxstable.ingestion.retry import with_retry

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class RetryableHttpError(Exception):
    """Odpowiedź z kodem, przy którym warto spróbować ponownie."""


class NotFoundError(Exception):
    """HTTP 404: część źródeł odpowiada tak na zakres bez danych (np. NBP w weekend)."""


def _request(
    url: str,
    params: Mapping[str, str] | None,
    timeout: float,
    body: Mapping[str, Any] | None = None,
) -> httpx.Response:
    """GET albo POST (gdy podano `body`)."""

    def call() -> httpx.Response:
        response = httpx.request(
            "GET" if body is None else "POST",
            url,
            params=params,
            json=body,
            timeout=timeout,
            follow_redirects=True,
        )
        if response.status_code in RETRYABLE_STATUS:
            raise RetryableHttpError(f"HTTP {response.status_code} dla {response.url.host}")
        if response.status_code == httpx.codes.NOT_FOUND:
            raise NotFoundError(f"HTTP 404 dla {response.url.host}")
        response.raise_for_status()
        return response

    return with_retry(call, retry_on=(httpx.TransportError, RetryableHttpError))


def get_json(url: str, params: Mapping[str, str] | None = None, *, timeout: float = 30.0) -> Any:
    return _request(url, params, timeout).json()


def get_text(url: str, params: Mapping[str, str] | None = None, *, timeout: float = 60.0) -> str:
    return _request(url, params, timeout).text


def get_bytes(url: str, params: Mapping[str, str] | None = None, *, timeout: float = 60.0) -> bytes:
    return _request(url, params, timeout).content


def post_json(url: str, body: Mapping[str, Any], *, timeout: float = 20.0) -> Any:
    return _request(url, None, timeout, body).json()
