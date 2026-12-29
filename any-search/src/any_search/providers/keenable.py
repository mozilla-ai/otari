"""The keyless endpoint requires the ``X-Keenable-Title`` header, and Keenable refuses a field it
does not know with a 400.
"""

from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import safe_tag
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 50
"""The most results Keenable returns for one search."""

DEFAULT_COUNT = 10
"""Keenable's own ``max_results`` when none is passed."""

DEFAULT_TITLE = "any-search"
"""The ``X-Keenable-Title`` every call carries unless the option names the app."""

TITLE_HEADER = "X-Keenable-Title"

_BODY_OPTIONS = (
    "mode",
    "site",
    "exclude_domains",
    "published_after",
    "published_before",
    "acquired_after",
    "acquired_before",
    "snippet_max_length",
    "disable_cards",
    "moderation",
    "query_time",
    "objective",
)

_PUBLISHED_AFTER = {"day": "1d", "week": "7d", "month": "30d", "year": "365d"}

_TOO_MANY_REQUESTS = 429


class KeenableProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="keenable",
        doc_url="https://docs.keenable.ai/api-reference/search",
        env_key="KEENABLE_API_KEY",
        env_api_base="KEENABLE_API_URL",
        requires_api_key=False,
        requires_api_base=False,
        default_api_base="https://api.keenable.ai",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        options=[
            OptionSpec(
                name="mode",
                type="string",
                enum=["pro", "realtime"],
                default="pro",
                description="pro retrieves more deeply; realtime answers fastest. Both cost the same.",
            ),
            OptionSpec(
                name="site",
                type="string",
                description="Only results from one site, its subdomains included, such as arxiv.org or github.com/org.",
            ),
            OptionSpec(
                name="exclude_domains",
                type="array",
                description=(
                    "Hosts to leave out, with their subdomains, such as example.com; a leading dot leaves out a "
                    "suffix, such as .gov."
                ),
            ),
            OptionSpec(
                name="published_after",
                type="string",
                description=(
                    "Only pages published on or after a date (YYYY-MM-DD), an ISO 8601 timestamp, or a span back "
                    "from now such as 7d or 2mo; pages with no known publish date are left out. time_range, when "
                    "passed, wins."
                ),
            ),
            OptionSpec(
                name="published_before",
                type="string",
                description="Only pages published on or before a date, a timestamp, or a span back from now.",
            ),
            OptionSpec(
                name="acquired_after",
                type="string",
                description="Only pages Keenable indexed on or after a date, a timestamp, or a span back from now.",
            ),
            OptionSpec(
                name="acquired_before",
                type="string",
                description="Only pages Keenable indexed on or before a date, a timestamp, or a span back from now.",
            ),
            OptionSpec(
                name="snippet_max_length",
                type="integer",
                description="The most characters of page text in each snippet, from 180 to 10,000.",
            ),
            OptionSpec(
                name="disable_cards",
                type="boolean",
                default=False,
                description=(
                    "Return web pages only, without the cards Keenable writes for queries such as prices or "
                    "exchange rates, whose URLs expire after a day."
                ),
            ),
            OptionSpec(
                name="moderation",
                type="string",
                enum=["moderate", "strict"],
                description="Leave out adult content, moderately or strictly. Not filtered unless passed.",
            ),
            OptionSpec(
                name="query_time",
                type="string",
                description=(
                    "Search the index as it stood at a date, a timestamp, or a span back from now. Needs Keenable's "
                    "Time Machine on the account, else a 403. time_range and the spans in the other date options "
                    "still count back from now."
                ),
            ),
            OptionSpec(
                name="objective",
                type="string",
                description="What the search is for, in up to 1,000 characters. Keenable logs it with the query.",
            ),
            OptionSpec(
                name=TITLE_HEADER,
                type="string",
                default=DEFAULT_TITLE,
                description=(
                    "The app name sent as a header, up to 256 characters, which Keenable logs with each search "
                    "and its keyless endpoint requires."
                ),
                operator_only=True,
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
        count = min(DEFAULT_COUNT if max_results is None else max_results, MAX_RESULTS)
        payload: dict[str, Any] = {"query": query, "max_results": count}
        payload.update({name: options[name] for name in _BODY_OPTIONS if options.get(name) is not None})
        if time_range is not None:
            payload["published_after"] = _PUBLISHED_AFTER[time_range]
        headers = {TITLE_HEADER: str(options.get(TITLE_HEADER) or "").strip() or DEFAULT_TITLE}
        path = "/v1/search"
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        else:
            path = "/v1/search/public"

        endpoint = f"{(self._api_base or '').rstrip('/')}{path}"
        response = await self._http.request("POST", endpoint, json=payload, headers=headers)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results")
        if not isinstance(results, list):
            raise _unexpected(response)
        hits = [_hit(item, response) for item in results[:count]]
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return safe_tag(body.get("code")) or ("rate_limited" if status == _TOO_MANY_REQUESTS else None)


_unexpected = partial(unexpected_response, KeenableProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title = item.get("url"), item.get("title")
    snippet, description = item.get("snippet", ""), item.get("description", "")
    if not isinstance(url, str) or not url or not isinstance(title, str):
        raise _unexpected(response)
    if not isinstance(snippet, str) or not isinstance(description, str):
        raise _unexpected(response)
    return SearchHit(
        url=url,
        title=title,
        snippet=snippet if snippet.strip() else description,
        published=parse_iso_datetime(
            item.get("published_at"), provider=KeenableProvider.METADATA.name, response=response, invalid="raise"
        ),
        raw=item,
    )
