"""Klient HTTP z ponawianiem: jedyne miejsce, które zna bibliotekę httpx."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from fxstable.ingestion.retry import with_retry

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class RetryableHttpError(Exception):
    """Odpowiedź z kodem, przy którym warto spróbować ponownie."""


def _get(url: str, params: Mapping[str, str] | None, timeout: float) -> httpx.Response:
    def call() -> httpx.Response:
        response = httpx.get(url, params=params, timeout=timeout, follow_redirects=True)
        if response.status_code in RETRYABLE_STATUS:
            raise RetryableHttpError(f"HTTP {response.status_code} dla {response.url.host}")
        response.raise_for_status()
        return response

    return with_retry(call, retry_on=(httpx.TransportError, RetryableHttpError))


def get_json(url: str, params: Mapping[str, str] | None = None, *, timeout: float = 30.0) -> Any:
    return _get(url, params, timeout).json()


def get_text(url: str, params: Mapping[str, str] | None = None, *, timeout: float = 60.0) -> str:
    return _get(url, params, timeout).text
