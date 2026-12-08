from __future__ import annotations

import time
from collections.abc import Callable


def with_retry[T](
    fn: Callable[[], T],
    *,
    retry_on: tuple[type[BaseException], ...],
    tries: int = 4,
    base_delay: float = 1.5,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Wywołuje fn, ponawiając przy wskazanych błędach z rosnącą przerwą (wykładniczo).

    Wyjątki spoza retry_on przerywają od razu. Po ostatniej próbie błąd jest rzucany dalej.
    """
    for attempt in range(tries):
        try:
            return fn()
        except retry_on:
            if attempt == tries - 1:
                raise
            sleep(base_delay * 2**attempt)
    raise AssertionError("niedostępne: tries musi być >= 1")
