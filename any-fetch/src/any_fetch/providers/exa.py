"""Exa reports a page it could not fetch inside a 200, in ``statuses[].error``;
``CRAWL_EMPTY_CONTENT`` means fetched with no text.
"""

import math
from datetime import datetime
from decimal import Decimal
from functools import partial
from typing import Any, Literal

import httpx

from any_fetch._api import AnyFetch
from any_fetch._errors import ProviderError, UnsupportedParameterError, safe_tag
from any_fetch._response import parse_iso_datetime, read_json_object, unexpected_response
from any_fetch._types import FetchedPage, FetchError, OptionSpec, ProviderMetadata

DEFAULT_MAX_CHARS = 10_000
"""The text cap Exa's Python SDK asks for when its caller names none."""

MAX_CHARACTERS = 1_000_000
"""The most text Exa returns for one page."""

# The page error Exa reports for a page that was fetched and has no text.
EMPTY_CONTENT = "CRAWL_EMPTY_CONTENT"

_PASSED_THROUGH = ("highlights", "summary", "extras", "maxAgeHours", "livecrawlTimeout", "snapshotAsOf")


class ExaProvider(AnyFetch):
    METADATA = ProviderMetadata(
        name="exa",
        doc_url="https://exa.ai/docs/reference/get-contents",
        env_key="EXA_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.exa.ai",
        tier="production",
        max_urls_per_call=100,
        # Exa does not document whether its crawler runs a page's scripts.
        renders_javascript=False,
        # Exa answers with the URL as asked, even after a redirect (checked 2026-10-19).
        reports_final_url=False,
        formats=["markdown"],
        reports_cost=True,
        options=[
            OptionSpec(
                name="text",
                type="object",
                description=(
                    "How the text is extracted: verbosity, includeHtmlTags, includeSections, excludeSections. "
                    "Its length is max_chars, so maxCharacters is refused here."
                ),
            ),
            OptionSpec(name="highlights", type="object", description="Excerpts of the page; kept in raw."),
            OptionSpec(name="summary", type="object", description="A summary of the page; kept in raw."),
            OptionSpec(name="extras", type="object", description="Links and image links from the page; kept in raw."),
            OptionSpec(
                name="maxAgeHours",
                type="integer",
                description="Use a cached copy younger than this; 0 always fetches the page afresh.",
            ),
            OptionSpec(name="livecrawlTimeout", type="integer", description="Milliseconds to wait for a fresh fetch."),
            OptionSpec(
                name="snapshotAsOf",
                type="string",
                description="Return the newest stored copy as of this ISO 8601 date or date-time.",
            ),
        ],
    )

    async def _fetch(self, url: str, *, max_chars: int | None, options: dict[str, Any]) -> FetchedPage:
        text_options = options.get("text")
        if text_options is None or text_options is True:
            text_options = {}
        if not isinstance(text_options, dict):
            raise ProviderError(self.METADATA.name, None, "invalid_option")
        if "maxCharacters" in text_options:
            raise UnsupportedParameterError(self.METADATA.name, "text.maxCharacters")
        limit = max_chars or DEFAULT_MAX_CHARS
        requested = min(limit + 1, MAX_CHARACTERS)
        payload: dict[str, Any] = {"urls": [url], "text": {**text_options, "maxCharacters": requested}}
        payload.update({name: options[name] for name in _PASSED_THROUGH if name in options})

        endpoint = f"{(self._api_base or '').rstrip('/')}/contents"
        response = await self._http.request("POST", endpoint, json=payload, headers={"x-api-key": self._api_key or ""})
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results")
        # Exa documents statuses as optional; without them the page in results is the answer.
        statuses = body.get("statuses", [])
        if not isinstance(results, list) or not isinstance(statuses, list):
            raise _unexpected(response)
        cost = _cost(body, response)
        cost_source: Literal["reported", "none"] = "none" if cost is None else "reported"

        status = _status_of(url, statuses, response) if statuses else None
        if status is not None and status["status"] == "error":
            return FetchedPage(
                url=url,
                final_url=url,
                text="",
                content_type="",
                cost=cost,
                cost_source=cost_source,
                error=_page_error(status, response),
                raw=body,
            )
        final_url, title, text, published = _page(results, response)
        return FetchedPage(
            url=url,
            final_url=final_url,
            title=title,
            text=text[:limit],
            # Exa returns extracted text and does not say what the page was served as.
            content_type="",
            published=published,
            cost=cost,
            cost_source=cost_source,
            text_truncated=len(text) >= requested,
            raw=body,
        )


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return body.get("tag")


_unexpected = partial(unexpected_response, ExaProvider.METADATA.name)


def _status_of(url: str, statuses: list[Any], response: httpx.Response) -> dict[str, Any]:
    """Exa may answer for the URL as it normalized it, so one entry under another id still counts."""
    checked: list[dict[str, Any]] = []
    for status in statuses:
        if not isinstance(status, dict) or not isinstance(status.get("id"), str):
            raise _unexpected(response)
        if status.get("status") not in ("success", "error"):
            raise _unexpected(response)
        checked.append(status)
    for status in checked:
        if status["id"] == url:
            return status
    if len(checked) != 1:
        raise _unexpected(response)
    return checked[0]


def _page_error(status: dict[str, Any], response: httpx.Response) -> FetchError | None:
    error = status.get("error")
    if error is None:
        error = {}
    if not isinstance(error, dict):
        raise _unexpected(response)
    tag, code = error.get("tag"), error.get("httpStatusCode")
    if tag is not None and not isinstance(tag, str):
        raise _unexpected(response)
    if code is not None and (not isinstance(code, int) or isinstance(code, bool)):
        raise _unexpected(response)
    if tag == EMPTY_CONTENT:
        return None
    return FetchError(tag=safe_tag(tag) or "fetch_error", status=code)


def _page(results: list[Any], response: httpx.Response) -> tuple[str, str, str, datetime | None]:
    item = results[0] if results else None
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, text = item.get("url"), item.get("title"), item.get("text", "")
    if not isinstance(url, str) or not url or not isinstance(title, str) or not isinstance(text, str):
        raise _unexpected(response)
    published = None
    if "publishedDate" in item:
        published = parse_iso_datetime(
            item["publishedDate"], provider=ExaProvider.METADATA.name, response=response, invalid="raise"
        )
        if published is None:
            raise _unexpected(response)
    return url, title, text, published


def _cost(body: dict[str, Any], response: httpx.Response) -> Decimal | None:
    costs = body.get("costDollars")
    if costs is None:
        return None
    if not isinstance(costs, dict):
        raise _unexpected(response)
    total = costs.get("total")
    if total is None:
        return None
    if isinstance(total, bool) or not isinstance(total, int | float) or not 0 <= total < math.inf:
        raise _unexpected(response)
    return Decimal(str(total))
