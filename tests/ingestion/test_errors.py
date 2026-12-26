import httpx
import pytest

from fxstable.ingestion.errors import MissingCredentialsError, classify_error, short_message


class NetworkError(Exception):
    pass


class ExchangeNotAvailable(NetworkError):  # noqa: N818
    pass


class AuthenticationError(Exception):
    pass


class PermissionDenied(AuthenticationError):  # noqa: N818
    pass


class BadSymbol(Exception):  # noqa: N818
    pass


class TransportError(Exception):  # noqa: N818
    pass


def test_classifies_auth_errors() -> None:
    assert classify_error(AuthenticationError('luno requires "apiKey" credential')) == "auth"
    assert classify_error(PermissionDenied("denied")) == "auth"
    assert classify_error(MissingCredentialsError("luno: brak zmiennych")) == "auth"


def test_classifies_bad_symbol() -> None:
    assert classify_error(BadSymbol("htx invalid symbol")) == "bad_symbol"


def test_classifies_cloudflare_block_as_blocked_not_network() -> None:
    exc = ExchangeNotAvailable("mercado GET https://x.net/api 403 Forbidden Cloudflare")
    assert classify_error(exc) == "blocked"


def test_geo_restriction_is_blocked_even_when_reported_as_permission_error() -> None:
    assert classify_error(PermissionDenied("Service unavailable from a restricted location")) == (
        "blocked"
    )


def test_plain_network_errors_are_network() -> None:
    assert classify_error(ExchangeNotAvailable("maintenance")) == "network"
    assert classify_error(NetworkError("timeout")) == "network"
    assert classify_error(TransportError("connection reset")) == "network"


def test_unknown_errors_are_other() -> None:
    assert classify_error(KeyError("x")) == "other"


def test_short_message_strips_html_redacts_ip_and_truncates() -> None:
    html = "<html><body><h1>Blocked</h1> Your IP: 5.173.159.23 " + "x" * 500 + "</body></html>"
    message = short_message(ExchangeNotAvailable(html))
    assert message.startswith("ExchangeNotAvailable: Blocked Your IP: <ip>")
    assert "<" not in message.replace("<ip>", "")
    assert "5.173" not in message
    assert len(message) <= 160
    assert message.endswith("…")


def test_short_message_keeps_short_messages_intact() -> None:
    assert short_message(RuntimeError("boom")) == "RuntimeError: boom"


def test_short_message_hides_the_api_key_from_the_address() -> None:
    request = httpx.Request("GET", "https://example.test/series", params={"api_key": "sekret"})
    with pytest.raises(httpx.HTTPStatusError) as caught:
        httpx.Response(400, request=request).raise_for_status()
    assert "sekret" in str(caught.value)
    assert "sekret" not in short_message(caught.value)
    assert "https://example.test/series" in short_message(caught.value)
