"""Serply serves one page of Google's results, so ``num=20`` answers with the same page as
``num=10``.
"""

from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._http import is_web_url
from any_search._response import read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 10
"""The most results Serply returns for one search: one page of Google's results."""

_TBS = {"day": "qdr:d", "week": "qdr:w", "month": "qdr:m", "year": "qdr:y"}

_QUERY_OPTIONS = ("gl", "start", "tbs", "tbm")

_HEADER_OPTIONS = ("X-Proxy-Location", "X-User-Agent")

_DETAIL_TAGS = (
    ("invalid api key", "invalid_api_key"),
    ("api key missing", "missing_api_key"),
)


class SerplyProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="serply",
        doc_url="https://serply.io/docs/resources/google-search",
        env_key="SERPLY_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.serply.io",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=True,
        key_in_url=False,
        options=[
            OptionSpec(
                name="gl",
                type="string",
                description=(
                    "The country to localize results for, a two-letter code such as us, de or jp. "
                    "Without it or X-Proxy-Location, results can differ between calls."
                ),
            ),
            OptionSpec(
                name="start",
                type="integer",
                default=0,
                description="The zero-based offset into the results, to page through them: 10 is the second page.",
            ),
            OptionSpec(
                name="tbs",
                type="string",
                description="Google's own time filter, such as qdr:w for the past week. time_range, when passed, wins.",
            ),
            OptionSpec(
                name="tbm",
                type="string",
                enum=["nws"],
                description="Search Google News instead of the web; its results come in the same shape.",
            ),
            OptionSpec(
                name="X-Proxy-Location",
                type="string",
                enum=["EU", "CA", "US", "IE", "GB", "FR", "DE", "SE", "IN", "JP", "KR", "SG", "AU", "BR"],
                description="The region the search is run from, sent as a header. gl reaches any country.",
            ),
            OptionSpec(
                name="X-User-Agent",
                type="string",
                enum=["desktop", "mobile"],
                description="The device Google is searched as, sent as a header.",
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
        count = MAX_RESULTS if max_results is None else min(max_results, MAX_RESULTS)
        params: dict[str, Any] = {"q": query, "num": count}
        params.update({name: options[name] for name in _QUERY_OPTIONS if options.get(name) is not None})
        if time_range is not None:
            params["tbs"] = _TBS[time_range]
        headers = {name: str(options[name]) for name in _HEADER_OPTIONS if options.get(name) is not None}
        headers["X-Api-Key"] = self._api_key or ""

        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/search"
        response = await self._http.request("GET", endpoint, params=params, headers=headers)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results")
        if not isinstance(results, list):
            raise _unexpected(response)
        hits: list[SearchHit] = []
        for item in results:
            if len(hits) == count:
                break
            hit = _hit(item, response)
            if hit is not None:
                hits.append(hit)
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _error_tag(status: int, body: dict[str, Any]) -> str:
    detail = body.get("detail")
    lowered = detail.strip().lower() if isinstance(detail, str) else ""
    return next((tag for start, tag in _DETAIL_TAGS if lowered.startswith(start)), "http_error")


_unexpected = partial(unexpected_response, SerplyProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit | None:
    if not isinstance(item, dict):
        raise _unexpected(response)
    link, title, description = item.get("link"), item.get("title"), item.get("description")
    if not isinstance(link, str) or not isinstance(title, str) or not isinstance(description, str):
        raise _unexpected(response)
    if not is_web_url(link):
        return None
    return SearchHit(url=link, title=title, snippet=description, raw=item)
