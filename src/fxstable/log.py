"""Dziennik komend na stderr: czas UTC, moduł i komunikat. Tabele wyników idą na stdout."""

from __future__ import annotations

import logging
import time

import typer


class _Stderr(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        typer.echo(self.format(record), err=True)


def setup() -> None:
    """Włącza tylko dziennik pakietu: httpx na poziomie INFO wypisałby adresy z kluczami API."""
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%SZ"
    )
    formatter.converter = time.gmtime
    handler = _Stderr()
    handler.setFormatter(formatter)
    logger = logging.getLogger("fxstable")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
