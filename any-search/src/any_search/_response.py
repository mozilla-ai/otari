"""Reading a provider's answer: its JSON object, its error tag and its dates."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

import httpx

from any_search._errors import ProviderError, safe_tag


def unexpected_response(provider: str, response: httpx.Response) -> ProviderError:
    """A successful answer that lacks a field the adapter needs, or carries one of the wrong type."""
    return ProviderError(provider, response.status_code, "unexpected_response")


def read_json_object(
    provider: str,
    response: httpx.Response,
    *,
    error_tag: Callable[[int, dict[str, Any]], str | None] | None = None,
) -> dict[str, Any]:
    """Return the JSON object the provider answered with, or raise the error it signaled.

    A 4xx or 5xx is tagged by ``error_tag``, given the status and the body (empty when the body is not a JSON
    object), and ``http_error`` when it finds no tag that looks like one, so no body text reaches the error.
    """
    try:
        body = response.json()
    except (ValueError, RecursionError):
        body = None
    status = response.status_code
    if status >= 400:
        tag = error_tag(status, body if isinstance(body, dict) else {}) if error_tag else None
        raise ProviderError(provider, status, safe_tag(tag) or "http_error")
    if not isinstance(body, dict):
        raise ProviderError(provider, status, "invalid_response")
    return body


def parse_iso_datetime(
    value: Any, *, provider: str, response: httpx.Response, invalid: Literal["none", "raise"] = "none"
) -> datetime | None:
    """An ISO 8601 date or date-time as an aware datetime, UTC when it carries no zone; ``None`` for ``None``.

    A value that is not a string is an unexpected answer. One that does not parse is ``None``, or an
    unexpected answer when ``invalid`` is ``"raise"``.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise unexpected_response(provider, response)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        if invalid == "raise":
            raise unexpected_response(provider, response) from None
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
