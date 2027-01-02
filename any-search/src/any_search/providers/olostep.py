from datetime import UTC, datetime, time
from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import safe_tag
from any_search._http import is_web_url
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import TIME_RANGE_SPANS, OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 25
"""The most results Olostep returns for one search."""

DEFAULT_LIMIT = 12
"""The ``limit`` Olostep applies when none is sent."""

_PASSED_THROUGH = ("include_domains", "exclude_domains", "fast_mode", "zero_data_retention", "scrape_options")


class OlostepProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="olostep",
        doc_url="https://docs.olostep.com/features/search",
        env_key="OLOSTEP_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.olostep.com",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        options=[
            OptionSpec(
                name="include_domains",
                type="array",
                description="Hostnames to limit results to, without scheme or path.",
            ),
            OptionSpec(
                name="exclude_domains",
                type="array",
                description="Hostnames to leave out, without scheme or path.",
            ),
            OptionSpec(
                name="fast_mode",
                type="boolean",
                default=False,
                description="Search once with the query as written, which is faster and covers less.",
            ),
            OptionSpec(
                name="zero_data_retention",
                type="boolean",
                default=False,
                description="Have Olostep store neither the query nor the results. Refused with scrape_options.",
            ),
            OptionSpec(
                name="scrape_options",
                type="object",
                operator_only=True,
                description=(
                    'Scrape each result too, as {"formats": ["markdown"], "timeout": 25}, the timeout in seconds; its '
                    "Markdown is the text. Each page scraped adds to the search's price, so a host that enforces "
                    "operator-only metadata lets only trusted configuration set it."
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
        payload: dict[str, Any] = {"query": query, "limit": limit}
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})

        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/searches"
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}
        response = await self._http.request("POST", endpoint, json=payload, headers=headers)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        result = body.get("result")
        links = result.get("links") if isinstance(result, dict) else None
        if not isinstance(links, list):
            raise _unexpected(response)
        # Olostep takes no date filter, so the range is applied to its answer.
        since = None if time_range is None else _since(time_range)
        hits: list[SearchHit] = []
        for item in links:
            if len(hits) == limit:
                break
            hit = _hit(item, response)
            if hit is not None and (since is None or hit.published is None or hit.published >= since):
                hits.append(hit)
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _since(time_range: TimeRange) -> datetime:
    return datetime.combine((datetime.now(UTC) - TIME_RANGE_SPANS[time_range]).date(), time(), UTC)


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return safe_tag(body.get("code"))


_unexpected = partial(unexpected_response, OlostepProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit | None:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, description = item.get("url"), item.get("title"), item.get("description")
    markdown = item.get("markdown_content")
    if (
        not isinstance(url, str)
        or not isinstance(title, str)
        or not (description is None or isinstance(description, str))
        or not (markdown is None or isinstance(markdown, str))
    ):
        raise _unexpected(response)
    if not is_web_url(url):
        return None
    published = parse_iso_datetime(item.get("published_at"), provider=OlostepProvider.METADATA.name, response=response)
    return SearchHit(
        url=url, title=title, snippet=description or "", text=markdown or None, published=published, raw=item
    )
