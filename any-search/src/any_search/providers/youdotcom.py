"""You.com caps ``count`` at 100, and at 50 under highlights extraction."""

import re
from datetime import datetime
from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import safe_tag
from any_search._http import is_web_url
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 100
"""The most results You.com returns for one search."""

HIGHLIGHTS_MAX_RESULTS = 50
"""The most results You.com takes ``count`` for under highlights, the default."""

DEFAULT_COUNT = 10
"""The ``count`` You.com's SDK sends when none is passed, and You.com's own default."""

_PASSED_THROUGH = (
    "freshness",
    "offset",
    "country",
    "language",
    "safesearch",
    "knowledge",
    "include_domains",
    "exclude_domains",
    "boost_domains",
    "strict_operators",
    "extraction",
    "crawl_timeout",
)

# The tags of the statuses whose body is a sentence or the gateway's; a 402's comes from its body.
_STATUS_TAGS = {401: "unauthorized", 403: "forbidden", 422: "invalid_request"}

_ISO_DATE_START = re.compile(r"\d{4}-\d{2}-\d{2}")

_COUNTRIES = [
    "AR", "AU", "AT", "BE", "BR", "CA", "CL", "DK", "FI", "FR", "DE", "HK", "IN", "ID", "IT", "JP", "KR", "MY",
    "MX", "NL", "NZ", "NO", "CN", "PL", "PT", "PH", "RU", "SA", "ZA", "ES", "SE", "CH", "TW", "TR", "GB", "US",
]  # fmt: skip

_LANGUAGES = [
    "AR", "EU", "BN", "BG", "CA", "ZH-HANS", "ZH-HANT", "HR", "CS", "DA", "NL", "EN", "EN-GB", "ET", "FI", "FR",
    "GL", "DE", "EL", "GU", "HE", "HI", "HU", "IS", "IT", "JA", "KN", "KO", "LV", "LT", "MS", "ML", "MR", "NB",
    "PL", "PT-BR", "PT-PT", "PA", "RO", "RU", "SR", "SK", "SL", "ES", "SV", "TA", "TE", "TH", "TR", "UK", "VI",
]  # fmt: skip


def _defaults() -> dict[str, Any]:
    return {"language": "EN", "knowledge": "core", "extraction": {"extraction_mode": "highlights"}}


class YouDotComProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="youdotcom",
        doc_url="https://you.com/docs/api-reference/search/v1-search",
        env_key="YDC_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://ydc-index.io",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        options=[
            OptionSpec(
                name="freshness",
                type="string",
                description=(
                    "Only pages from day, week, month, year, or YYYY-MM-DDtoYYYY-MM-DD. time_range wins. A span "
                    "named in the query, such as 'this week', widens this to the broader of the two."
                ),
            ),
            OptionSpec(
                name="offset",
                type="integer",
                default=0,
                description=(
                    "Result page, in pages of max_results (at most 50 under highlights, 100 otherwise), from 0 to 9."
                ),
            ),
            OptionSpec(
                name="country",
                type="string",
                enum=_COUNTRIES,
                description="Country to focus on, a two-letter code in capitals.",
            ),
            # No enum: a host refuses a value its enum lacks, and null, which turns the default off,
            # is in none.
            OptionSpec(
                name="language",
                type="string",
                default="EN",
                description=(
                    f"Result language, one of {', '.join(_LANGUAGES)}. EN unless passed; null sends none. "
                    "You.com ignores a value it does not take."
                ),
            ),
            OptionSpec(
                name="safesearch",
                type="string",
                enum=["off", "moderate", "strict"],
                default="moderate",
                description="How strictly to filter adult content.",
            ),
            OptionSpec(
                name="knowledge",
                type="string",
                default="core",
                description=(
                    "core, the only value, also returns licensed knowledge results. They have no URL, so they stay "
                    "in raw. Sent unless passed; null sends none."
                ),
            ),
            OptionSpec(
                name="include_domains",
                type="array",
                description="Up to 500 domains to limit results to. Refused with exclude_domains or boost_domains.",
            ),
            OptionSpec(
                name="exclude_domains",
                type="array",
                description="Up to 5,000 domains to leave out.",
            ),
            OptionSpec(
                name="boost_domains",
                type="array",
                description="Up to 500 domains to rank higher, without leaving the others out.",
            ),
            OptionSpec(
                name="strict_operators",
                type="boolean",
                default=False,
                description="Apply quoted phrases and site: exactly. No effect under highlights.",
            ),
            OptionSpec(
                name="extraction",
                type="object",
                default={"extraction_mode": "highlights"},
                description=(
                    "highlights, sent by default, returns the query relevant passages"
                    " that are joined and returned as the snippet;"
                    " full_page returns Markdown as the text and bills per page fetched;"
                    " Markdown is always included by default in full_page.extraction_formats."
                    " HTML copy, when also listed here, is contained in raw."
                    " null sends none."
                ),
            ),
            OptionSpec(
                name="crawl_timeout",
                type="integer",
                default=10,
                description="Seconds to wait per page under full_page, 1 to 60. Refused under highlights.",
            ),
        ],
    )

    async def _search(
        self,
        query: str,
        *,
        max_results: int | None,
        time_range: TimeRange | None,
        options: dict[str, Any],
    ) -> SearchResult:
        defaults = _defaults()
        payload: dict[str, Any] = {"query": query}
        for name in _PASSED_THROUGH:
            value = options[name] if name in options else defaults.get(name)
            if value is not None:
                payload[name] = value
        if time_range is not None:
            payload["freshness"] = time_range
        if "extraction" in payload:
            payload["extraction"] = _with_markdown(payload["extraction"])
        extraction = payload.get("extraction")
        highlights = isinstance(extraction, dict) and extraction.get("extraction_mode") == "highlights"
        count = min(DEFAULT_COUNT if max_results is None else max_results, MAX_RESULTS)
        payload["count"] = min(count, HIGHLIGHTS_MAX_RESULTS) if highlights else count

        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/search"
        response = await self._http.request("POST", endpoint, json=payload, headers={"X-API-Key": self._api_key or ""})
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results", {})
        if not isinstance(results, dict):
            raise _unexpected(response)
        web = results.get("web", [])
        if not isinstance(web, list):
            raise _unexpected(response)
        hits: list[SearchHit] = []
        for item in web:
            if len(hits) == payload["count"]:
                break
            hit = _hit(item, response)
            if hit is not None:
                hits.append(hit)
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _with_markdown(extraction: Any) -> Any:
    if not isinstance(extraction, dict) or extraction.get("extraction_mode") != "full_page":
        return extraction
    full_page = extraction.get("full_page")
    if not isinstance(full_page, dict):
        return extraction
    formats = full_page.get("extraction_formats")
    if not isinstance(formats, list) or not formats or "markdown" in formats:
        return extraction
    return {**extraction, "full_page": {**full_page, "extraction_formats": ["markdown", *formats]}}


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    if status == 402:
        return safe_tag(body.get("error")) or "payment_required"
    return _STATUS_TAGS.get(status)


_unexpected = partial(unexpected_response, YouDotComProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit | None:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, description = item.get("url"), item.get("title", ""), item.get("description", "")
    contents = item.get("contents", {})
    if (
        not (url is None or isinstance(url, str))
        or not isinstance(title, str)
        or not isinstance(description, str)
        or not isinstance(contents, dict)
    ):
        raise _unexpected(response)
    highlights, markdown = contents.get("highlights", []), contents.get("markdown", "")
    if not isinstance(highlights, list) or not all(isinstance(part, str) for part in highlights):
        raise _unexpected(response)
    if not isinstance(markdown, str):
        raise _unexpected(response)
    snippets = item.get("snippets", [])
    if not isinstance(snippets, list) or not all(isinstance(part, str) for part in snippets):
        raise _unexpected(response)
    published = _published(item.get("page_age"), response)
    if url is None or not is_web_url(url):
        return None
    snippet = (
        " ".join(part.strip() for part in highlights if part.strip())
        or " ".join(part.strip() for part in snippets if part.strip())
        or description
    )
    return SearchHit(url=url, title=title, snippet=snippet, text=markdown or None, published=published, raw=item)


def _published(value: Any, response: httpx.Response) -> datetime | None:
    iso = isinstance(value, str) and _ISO_DATE_START.match(value)
    return parse_iso_datetime(
        value, provider=YouDotComProvider.METADATA.name, response=response, invalid="raise" if iso else "none"
    )
