"""Perplexity 400s on ``max_results`` above 20 and on a recency filter combined with
``search_after_date_filter`` or ``search_before_date_filter``.
"""

from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import UnsupportedValueError
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 20
"""The most results Perplexity's web search returns for one search."""

_SEARCH_TYPES = ["web", "fast"]

_PASSED_THROUGH = (
    "search_type",
    "search_recency_filter",
    "search_domain_filter",
    "country",
    "search_language_filter",
    "max_tokens_per_page",
    "max_tokens",
    "search_after_date_filter",
    "search_before_date_filter",
    "last_updated_after_filter",
    "last_updated_before_filter",
)


def _date_filter(name: str, what: str) -> OptionSpec:
    return OptionSpec(name=name, type="string", description=f"Only pages {what} this date, as MM/DD/YYYY (3/1/2025).")


class PerplexityProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="perplexity",
        doc_url="https://docs.perplexity.ai/api-reference/search-post",
        env_key="PERPLEXITY_API_KEY",
        env_api_base="PERPLEXITY_BASE_URL",
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.perplexity.ai",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        options=[
            OptionSpec(
                name="search_type",
                type="string",
                enum=_SEARCH_TYPES,
                default="web",
                cost_tier=True,
                description=(
                    "web is Perplexity's general search and fast a quicker one. Perplexity bills each at its own "
                    "price per request."
                ),
            ),
            OptionSpec(
                name="search_recency_filter",
                type="string",
                enum=["hour", "day", "week", "month", "year"],
                description=(
                    "Only pages published within this span. time_range, when passed, wins. Perplexity refuses it "
                    "together with search_after_date_filter or search_before_date_filter."
                ),
            ),
            OptionSpec(
                name="search_domain_filter",
                type="array",
                description=(
                    "Up to 20 domains to search, or to leave out with a leading '-'. Perplexity documents a list "
                    "of either kind, not both."
                ),
            ),
            OptionSpec(
                name="country",
                type="string",
                description="The two-letter ISO 3166-1 country code to localize results to.",
            ),
            OptionSpec(
                name="search_language_filter",
                type="array",
                description="Up to 20 two-letter ISO 639-1 language codes to limit results to.",
            ),
            OptionSpec(
                name="max_tokens_per_page",
                type="integer",
                description="The most tokens of text to take from each page.",
            ),
            OptionSpec(
                name="max_tokens",
                type="integer",
                description="The most tokens of page text across all results.",
            ),
            _date_filter("search_after_date_filter", "published after"),
            _date_filter("search_before_date_filter", "published before"),
            _date_filter("last_updated_after_filter", "last updated after"),
            _date_filter("last_updated_before_filter", "last updated before"),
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
        if options.get("search_type") not in (None, *_SEARCH_TYPES):
            raise UnsupportedValueError(self.METADATA.name, "search_type", _SEARCH_TYPES)
        payload: dict[str, Any] = {"query": query}
        limit = None if max_results is None else min(max_results, MAX_RESULTS)
        if limit is not None:
            payload["max_results"] = limit
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})
        if time_range is not None:
            payload["search_recency_filter"] = time_range

        endpoint = f"{(self._api_base or '').rstrip('/')}/search"
        response = await self._http.request(
            "POST", endpoint, json=payload, headers={"Authorization": f"Bearer {self._api_key or ''}"}
        )
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results")
        if not isinstance(results, list):
            raise _unexpected(response)
        hits = [_hit(item, response) for item in results[:limit]]
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    error = body.get("error")
    return error.get("type") if isinstance(error, dict) else None


_unexpected = partial(unexpected_response, PerplexityProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, snippet = item.get("url"), item.get("title"), item.get("snippet")
    if not isinstance(url, str) or not url or not isinstance(title, str) or not isinstance(snippet, str):
        raise _unexpected(response)
    published = parse_iso_datetime(
        item.get("date"), provider=PerplexityProvider.METADATA.name, response=response, invalid="raise"
    )
    return SearchHit(url=url, title=title, snippet="", text=snippet or None, published=published, raw=item)
