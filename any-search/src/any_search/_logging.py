"""httpx logs each request's full URL at INFO, and over HTTP/2 hpack logs the path at DEBUG; some
providers put the query or key in the URL.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

REDACTED = "<redacted>"

# httpx's request line, and over HTTP/2 hpack's header records, which carry the request's path.
LOGGERS = ("httpx", "hpack.hpack", "hpack.table")

_current_provider: ContextVar[str | None] = ContextVar("any_search_provider_call", default=None)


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
            if record.name == "httpx":
                record.args = tuple(REDACTED if _is_url(arg) else arg for arg in record.args)
            else:
                # Numbers stay, for the records' %d; every header, name or value, goes.
                record.args = tuple(arg if isinstance(arg, int | float) else REDACTED for arg in record.args)
        return True


def install() -> None:
    for name in LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(existing, RedactProviderUrls) for existing in logger.filters):
            logger.addFilter(RedactProviderUrls())
