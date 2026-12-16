"""Without ``contents`` the adapter sends what Exa's Python SDK sends: ``type`` ``auto`` and page
text up to 10,000 characters.
"""

import copy
import math
from datetime import UTC, datetime, time
from decimal import Decimal
from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import TIME_RANGE_SPANS, OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 100
"""The most results Exa's public API returns for one search."""

DEFAULT_CONTENTS: dict[str, Any] = {"text": {"maxCharacters": 10_000}}
"""What Exa's Python SDK asks for when its caller names no contents."""

_PASSED_THROUGH = (
    "category",
    "includeDomains",
    "excludeDomains",
    "startPublishedDate",
    "endPublishedDate",
    "userLocation",
    "moderation",
    "additionalQueries",
)


class ExaProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="exa",
        doc_url="https://exa.ai/docs/reference/search",
        env_key="EXA_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.exa.ai",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        reports_cost=True,
        options=[
            OptionSpec(
                name="type",
                type="string",
                enum=["instant", "fast", "auto", "deep-lite", "deep", "deep-reasoning"],
                default="auto",
                description="The search mode. The deep modes cost more and take longer.",
            ),
            OptionSpec(
                name="numResults",
                type="integer",
                default=10,
                description="How many results to return, used only when max_results is not passed.",
            ),
            OptionSpec(
                name="contents",
                type="object",
                default=copy.deepcopy(DEFAULT_CONTENTS),
                description=(
                    "What to return of each page: text, highlights, summary, extras. Sent as given; false "
                    "sends none. Highlights become the hit's snippet and text its text."
                ),
            ),
            OptionSpec(
                name="category",
                type="string",
                enum=["company", "publication", "news", "personal site", "financial report", "people"],
                description="A category of results to focus on.",
            ),
            OptionSpec(name="includeDomains", type="array", description="Only return results from these domains."),
            OptionSpec(name="excludeDomains", type="array", description="Never return results from these domains."),
            OptionSpec(
                name="startPublishedDate",
                type="string",
                description="Only results published after this ISO 8601 date-time. time_range, when passed, wins.",
            ),
            OptionSpec(
                name="endPublishedDate",
                type="string",
                description="Only results published before this ISO 8601 date-time.",
            ),
            OptionSpec(
                name="userLocation",
                type="string",
                description="The user's two-letter ISO 3166-1 country code, to localize results.",
            ),
            OptionSpec(name="moderation", type="boolean", default=False, description="Filter unsafe content."),
            OptionSpec(
                name="additionalQueries",
                type="array",
                description="Up to 10 more phrasings of the query, for the deep modes only.",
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
        payload: dict[str, Any] = {"query": query, "type": options.get("type") or "auto"}
        count: Any = max_results if max_results is not None else options.get("numResults")
        limit = count if isinstance(count, int) and not isinstance(count, bool) and count >= 1 else None
        if limit is not None:
            count = limit = min(limit, MAX_RESULTS)
        if count is not None:
            payload["numResults"] = count
        payload.update({name: options[name] for name in _PASSED_THROUGH if name in options})
        if time_range is not None:
            payload["startPublishedDate"] = _since(time_range)
        contents = options.get("contents")
        if contents is None:
            payload["contents"] = copy.deepcopy(DEFAULT_CONTENTS)
        elif contents is not False:
            payload["contents"] = contents

        endpoint = f"{(self._api_base or '').rstrip('/')}/search"
        response = await self._http.request("POST", endpoint, json=payload, headers={"x-api-key": self._api_key or ""})
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results")
        if not isinstance(results, list):
            raise _unexpected(response)
        hits = [_hit(item, response) for item in (results if limit is None else results[:limit])]
        cost = _cost(body, response)
        return SearchResult(
            provider=self.METADATA.name,
            hits=hits,
            cost=cost,
            cost_source="none" if cost is None else "reported",
            raw=body,
        )


def _since(time_range: TimeRange) -> str:
    """Exa often dates a page by its day alone, as midnight, so the range starts at the start of its
    first day.
    """
    start = datetime.combine((datetime.now(UTC) - TIME_RANGE_SPANS[time_range]).date(), time(), UTC)
    return start.isoformat(timespec="seconds").replace("+00:00", "Z")


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return body.get("tag")


_unexpected = partial(unexpected_response, ExaProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title = item.get("url"), item.get("title")
    if not isinstance(url, str) or not url or not isinstance(title, str):
        raise _unexpected(response)
    text = item.get("text", "")
    highlights = item.get("highlights", [])
    if not isinstance(text, str) or not isinstance(highlights, list):
        raise _unexpected(response)
    if not all(isinstance(part, str) for part in highlights):
        raise _unexpected(response)
    published = None
    if "publishedDate" in item:
        published = parse_iso_datetime(
            item["publishedDate"], provider=ExaProvider.METADATA.name, response=response, invalid="raise"
        )
        if published is None:
            raise _unexpected(response)
    return SearchHit(
        url=url,
        title=title,
        snippet=" ".join(part.strip() for part in highlights if part.strip()),
        text=text or None,
        published=published,
        raw=item,
    )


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
