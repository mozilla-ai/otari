from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

import httpx

from any_search._errors import ProviderError, safe_tag


def unexpected_response(provider: str, response: httpx.Response) -> ProviderError:
    return ProviderError(provider, response.status_code, "unexpected_response")


def read_json_object(
    provider: str,
    response: httpx.Response,
    *,
    error_tag: Callable[[int, dict[str, Any]], str | None] | None = None,
) -> dict[str, Any]:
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
