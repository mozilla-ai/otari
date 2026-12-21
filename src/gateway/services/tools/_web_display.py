from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any

from any_search import SearchHit
from gateway.services.web_retrieval_network import truncate_utf8
from gateway.services.web_retrieval_policy import (
    MAX_WEB_URL_LENGTH,
    CanonicalWebURL,
    WebURLValidationError,
    canonicalize_web_url,
)

# Backend-supplied titles are unbounded; this is small enough that a full result set cannot approach
# the tool-result byte limit on its own.
_HIT_TITLE_MAX_BYTES = 512


def hit_title(title: object, url: str) -> str:
    return truncate_utf8(str(title or url).strip(), _HIT_TITLE_MAX_BYTES, suffix="…").text


def published_date(value: datetime | None) -> str | None:
    if value is None:
        return None
    if (value.hour, value.minute, value.second, value.microsecond) == (0, 0, 0, 0):
        return value.date().isoformat()
    return value.isoformat()


def search_query(arguments: Mapping[str, Any]) -> str:
    return str(arguments.get("query") or "")


def hits_to_show(results: Iterable[SearchHit]) -> Iterator[tuple[str, str, str | None]]:
    for result in results:
        url = result.url.strip()
        if url:
            yield url, hit_title(result.title, url), published_date(result.published)


def take_last_hits(pool: object) -> list[SearchHit] | None:
    """``None`` for a backend that keeps none, which is how a gateway-run search is told apart from
    an MCP server's tool of the same name.
    """
    take = getattr(pool, "take_last_hits", None)
    return take() if take is not None else None


def keep_last_read(pool: object, key: str) -> None:
    """What the pool's last fetch gave the model is held under ``key``; a pool that reads no pages holds nothing."""
    keep = getattr(pool, "keep_last_read", None)
    if keep is not None:
        keep(key)


def fetched_url(value: str) -> CanonicalWebURL | None:
    """Not held to the request's length limit again: percent-encoding can lengthen its canonical
    form past that limit.
    """
    try:
        return canonicalize_web_url(value, max_length=max(MAX_WEB_URL_LENGTH, len(value)))
    except WebURLValidationError:
        return None


def fetched_display_url(value: str) -> str:
    canonical = fetched_url(value)
    return canonical.display_url if canonical is not None else ""


def fetch_display_url(value: object) -> str:
    try:
        return canonicalize_web_url(str(value or "")).display_url
    except WebURLValidationError:
        return ""
