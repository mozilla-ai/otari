"""httpx logs every request's full URL at INFO, and some providers put the query or the key in that
URL.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

REDACTED = "<redacted>"

_current_provider: ContextVar[str | None] = ContextVar("any_fetch_provider_call", default=None)


@contextmanager
def provider_call(provider: str) -> Iterator[None]:
    token = _current_provider.set(provider)
    try:
        yield
    finally:
        _current_provider.reset(token)


def _is_url(value: object) -> bool:
    return isinstance(value, httpx.URL) or (isinstance(value, str) and "://" in value)


class RedactProviderUrls(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if _current_provider.get() is not None and isinstance(record.args, tuple):
            record.args = tuple(REDACTED if _is_url(arg) else arg for arg in record.args)
        return True


def install() -> None:
    logger = logging.getLogger("httpx")
    if not any(isinstance(existing, RedactProviderUrls) for existing in logger.filters):
        logger.addFilter(RedactProviderUrls())
