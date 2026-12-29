"""Firecrawl's default parsers parse every PDF page at 1 credit each with no ceiling, so the adapter
defaults to ``maxPages`` 100.
"""

from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import ProviderError, safe_tag
from any_search._http import is_web_url
from any_search._response import read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchError, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 100
"""The most results Firecrawl returns for one search."""

DEFAULT_LIMIT = 10
"""The ``limit`` Firecrawl applies when none is sent, as the SDK sends none."""

DEFAULT_PARSERS: list[Any] = [{"type": "pdf", "maxPages": 100}, "image"]
"""The ``parsers`` of a ``scrapeOptions`` that passes none: Firecrawl's own, with a ceiling on the PDF pages parsed."""

_PASSED_THROUGH = (
    "tbs",
    "categories",
    "includeDomains",
    "excludeDomains",
    "location",
    "country",
    "safe",
    "highlights",
    "ignoreInvalidURLs",
    "timeout",
    "scrapeOptions",
)

_TIME_RANGES: dict[TimeRange, str] = {"day": "qdr:d", "week": "qdr:w", "month": "qdr:m", "year": "qdr:y"}

# The statuses whose body is a sentence, not a code.
_STATUS_TAGS = {401: "unauthorized", 402: "payment_required", 429: "rate_limited"}


class FirecrawlProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="firecrawl",
        doc_url="https://docs.firecrawl.dev/api-reference/endpoint/search",
        env_key="FIRECRAWL_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.firecrawl.dev",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        options=[
            OptionSpec(
                name="tbs",
                type="string",
                description=(
                    "Time filter: qdr:h, qdr:d, qdr:w, qdr:m or qdr:y, a range as "
                    "cdr:1,cd_min:MM/DD/YYYY,cd_max:MM/DD/YYYY, and sbd:1 to sort by date, joined by commas. "
                    "time_range wins. Firecrawl answers a value it does not take as if none was set."
                ),
            ),
            OptionSpec(
                name="categories",
                type="array",
                description='Categories to search, such as ["research", "pdf"]. developer and gov must be alone.',
            ),
            OptionSpec(
                name="includeDomains",
                type="array",
                description="Hostnames to limit results to, without scheme or path. Refused with excludeDomains.",
            ),
            OptionSpec(
                name="excludeDomains",
                type="array",
                description="Hostnames to leave out, without scheme or path. Refused with includeDomains.",
            ),
            OptionSpec(
                name="location",
                type="string",
                description="Where to search from, such as 'San Francisco,California,United States'. Set country too.",
            ),
            OptionSpec(
                name="country",
                type="string",
                default="US",
                description="Country to search from, a two-letter ISO code.",
            ),
            OptionSpec(
                name="safe",
                type="boolean",
                description="Filter explicit content out of the results.",
            ),
            OptionSpec(
                name="highlights",
                type="boolean",
                default=True,
                description=(
                    "Query-relevant passages of each page as its description, the snippet; false returns the "
                    "site's own description, which is shorter."
                ),
            ),
            OptionSpec(
                name="ignoreInvalidURLs",
                type="boolean",
                default=False,
                description="Leave out results whose URL Firecrawl's other endpoints would refuse.",
            ),
            OptionSpec(
                name="timeout",
                type="integer",
                default=60000,
                description=(
                    "Milliseconds Firecrawl may spend. Give the engine a longer timeout: AnySearch's own timeout "
                    "argument is in seconds and ends the call on this side."
                ),
            ),
            OptionSpec(
                name="scrapeOptions",
                type="object",
                operator_only=True,
                description=(
                    'Scrape each result too, as {"formats": ["markdown"]}; its Markdown is the text, and markdown '
                    "is always among the formats. Each page scraped adds 1 Firecrawl credit, plus the options' own, "
                    "and a PDF adds 1 for each page parsed, the first 100 unless parsers is among the options, "
                    "so a host that enforces operator-only metadata lets only trusted configuration set it."
                ),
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
        limit = min(DEFAULT_LIMIT if max_results is None else max_results, MAX_RESULTS)
        payload: dict[str, Any] = {"query": query}
        if max_results is not None:
            payload["limit"] = limit
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})
        if time_range is not None:
            payload["tbs"] = _TIME_RANGES[time_range]
        if "scrapeOptions" in payload:
            payload["scrapeOptions"] = _with_parsers(_with_markdown(payload["scrapeOptions"]))

        endpoint = f"{(self._api_base or '').rstrip('/')}/v2/search"
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}
        response = await self._http.request("POST", endpoint, json=payload, headers=headers)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        success = body.get("success")
        if not isinstance(success, bool):
            raise _unexpected(response)
        if not success:
            error = SearchError(tag=safe_tag(body.get("code")) or "unsuccessful")
            return SearchResult(provider=self.METADATA.name, hits=[], cost_source="none", error=error, raw=body)
        data = body.get("data")
        if not isinstance(data, dict):
            raise _unexpected(response)
        web = data.get("web", [])
        if not isinstance(web, list):
            raise _unexpected(response)
        hits: list[SearchHit] = []
        for item in web:
            if len(hits) == limit:
                break
            hit = _hit(item, response)
            if hit is not None:
                hits.append(hit)
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _with_markdown(scrape_options: Any) -> dict[str, Any]:
    if not isinstance(scrape_options, dict):
        raise ProviderError(FirecrawlProvider.METADATA.name, None, "invalid_option")
    formats = scrape_options.get("formats") or []
    if not isinstance(formats, list) or any(_is_markdown(entry) for entry in formats):
        return dict(scrape_options)
    return {**scrape_options, "formats": ["markdown", *formats]}


def _with_parsers(scrape_options: dict[str, Any]) -> dict[str, Any]:
    if scrape_options.get("parsers") is not None:
        return scrape_options
    return {**scrape_options, "parsers": DEFAULT_PARSERS}


def _is_markdown(entry: Any) -> bool:
    return entry == "markdown" or (isinstance(entry, dict) and entry.get("type") == "markdown")


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return _STATUS_TAGS.get(status) or safe_tag(body.get("code"))


_unexpected = partial(unexpected_response, FirecrawlProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit | None:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, description = item.get("url"), item.get("title", ""), item.get("description", "")
    markdown = item.get("markdown")
    if (
        not isinstance(url, str)
        or not isinstance(title, str)
        or not isinstance(description, str)
        or not (markdown is None or isinstance(markdown, str))
    ):
        raise _unexpected(response)
    if not is_web_url(url):
        return None
    return SearchHit(url=url, title=title, snippet=description, text=markdown or None, raw=item)
