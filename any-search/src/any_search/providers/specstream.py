"""Without ``num`` SpecStream returns every result it read and charges by the results returned, so
the count is always sent.
"""

from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import TIME_RANGE_SPANS, OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 100
"""The most results SpecStream returns for one web search."""

DEFAULT_RESULTS = 10
"""The count sent without ``max_results``: one search at the price of its first block."""

_PASSED_THROUGH = ("speed", "news", "passages", "pages_wait_ms", "language", "country", "safe", "engines", "page")


class SpecStreamProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="specstream",
        doc_url="https://specstream.ai/docs/search-api",
        env_key="SPECSTREAM_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.specstream.ai",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        reports_cost=True,
        options=[
            OptionSpec(
                name="speed",
                type="string",
                enum=["default", "fast"],
                default="default",
                cost_tier=True,
                description=(
                    "default also reads the results to answer the query; fast returns the engines' results with "
                    "their snippets in about a second. SpecStream bills each at its own price and reports the cost."
                ),
            ),
            OptionSpec(
                name="news",
                type="boolean",
                default=False,
                description="News items instead of web results, newest first, each dated. Not with passages.",
            ),
            OptionSpec(
                name="passages",
                type="boolean",
                default=False,
                description="Also return the text of the top pages closest to the query, as each hit's text.",
            ),
            OptionSpec(
                name="pages_wait_ms",
                type="integer",
                description="With passages: how long, 0 to 3500 milliseconds, the call waits for the pages' text.",
            ),
            OptionSpec(
                name="language",
                type="string",
                description="The language of the results, a two-letter ISO 639-1 code such as de.",
            ),
            OptionSpec(
                name="country",
                type="string",
                description="The country the results are for, a two-letter ISO 3166-1 code such as DE.",
            ),
            OptionSpec(
                name="safe",
                type="string",
                enum=["off", "moderate", "strict"],
                description="The safe search level, sent to every engine that takes one.",
            ),
            OptionSpec(
                name="engines",
                type="string",
                description=(
                    "The engines the search may ask, comma-separated: names, or two-letter country codes of their "
                    "operators, with a leading - to deny one."
                ),
            ),
            OptionSpec(
                name="page",
                type="integer",
                description="The page of results, 1 to 10, each of the count asked for.",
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
        count = DEFAULT_RESULTS if max_results is None else min(max_results, MAX_RESULTS)
        payload: dict[str, Any] = {"q": query if time_range is None else f"{query} after:{_since(time_range)}"}
        payload["num"] = count
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})

        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/web-search"
        response = await self._http.request(
            "POST", endpoint, json=payload, headers={"Authorization": f"Bearer {self._api_key or ''}"}
        )
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        data = body.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
            raise _unexpected(response)
        cost = _cost(data, response)
        hits = [_hit(item, response) for item in data["sources"][:count]]
        return SearchResult(provider=self.METADATA.name, hits=hits, cost=cost, cost_source="reported", raw=body)


def _since(time_range: TimeRange) -> str:
    return (datetime.now(UTC) - TIME_RANGE_SPANS[time_range]).date().isoformat()


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    error = body.get("error")
    return error.get("code") if isinstance(error, dict) else None


_unexpected = partial(unexpected_response, SpecStreamProvider.METADATA.name)


def _cost(data: dict[str, Any], response: httpx.Response) -> Decimal:
    price = data.get("price_usd")
    if isinstance(price, bool) or not isinstance(price, int | float) or not 0 <= price < float("inf"):
        raise _unexpected(response)
    return Decimal(str(price))


def _hit(item: Any, response: httpx.Response) -> SearchHit:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, snippet, excerpt = item.get("url"), item.get("title"), item.get("snippet"), item.get("excerpt")
    if not isinstance(url, str) or not url or not isinstance(title, str) or not isinstance(snippet, str):
        raise _unexpected(response)
    if excerpt is not None and not isinstance(excerpt, str):
        raise _unexpected(response)
    published = None
    for field in ("published_at", "published"):
        parsed = parse_iso_datetime(
            item.get(field), provider=SpecStreamProvider.METADATA.name, response=response, invalid="raise"
        )
        published = published or parsed
    return SearchHit(url=url, title=title, snippet=snippet, text=excerpt or None, published=published, raw=item)
