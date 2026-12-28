"""Klasyfikacja i skracanie błędów źródeł (bez zależności od bibliotek klientów)."""

from __future__ import annotations

import re

_TAGS = re.compile(r"<[^>]*>")
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_QUERY = re.compile(r"(https?://[^\s?'\"]+)\?[^\s'\"]*")  # parametry adresu, w tym klucz API
_SPACES = re.compile(r"\s+")
_NETWORK_NAMES = {"NetworkError", "ExchangeNotAvailable", "TransportError", "RetryableHttpError"}


class MissingCredentialsError(ValueError):
    """Brak wymaganych zmiennych środowiskowych z kluczami API (nazwy, nigdy wartości)."""


def classify_error(exc: BaseException) -> str:
    """Zwraca rodzaj błędu: auth, blocked, bad_symbol, network albo other.

    Rozpoznaje po nazwach klas w hierarchii wyjątku (tak nazywają się wyjątki CCXT i httpx),
    dzięki czemu nie wymaga importu bibliotek klientów i da się testować offline.
    """
    names = {cls.__name__ for cls in type(exc).__mro__}
    text = str(exc).lower()
    if "restricted location" in text:
        return "blocked"
    if names & {"AuthenticationError", "PermissionDenied", "MissingCredentialsError"}:
        return "auth"
    if "BadSymbol" in names:
        return "bad_symbol"
    if names & _NETWORK_NAMES:
        if any(marker in text for marker in ("403", "451", "cloudflare")):
            return "blocked"
        return "network"
    return "other"


def short_message(exc: BaseException, limit: int = 160) -> str:
    """Krótki, jednoliniowy opis błędu: bez HTML, adresów IP i parametrów URL (kluczy API)."""
    text = f"{type(exc).__name__}: {exc}"
    text = _IPV4.sub("<ip>", _QUERY.sub(r"\1", _TAGS.sub(" ", text)))
    text = _SPACES.sub(" ", text).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"
