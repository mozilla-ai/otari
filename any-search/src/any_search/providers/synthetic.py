"""A 401 ``Invalid API Key.`` is also the status for a valid key whose account has no subscription."""

from datetime import UTC, datetime, time
from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import TIME_RANGE_SPANS, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 10
"""The most results Synthetic returns for one search; it takes no count."""

_ERROR_TAGS = (
    ("invalid api key", "invalid_api_key"),
    ("authorization header required", "missing_api_key"),
    ("the search api is subscription-only", "subscription_required"),
)


class SyntheticProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="synthetic",
        doc_url="https://dev.synthetic.new/docs/synthetic/search",
        env_key="SYNTHETIC_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.synthetic.new",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        options=[],
    )

    async def _search(
        self,
        query: str,
        *,
        max_results: int | None,
        time_range: TimeRange | None,
        options: dict[str, Any],
    ) -> SearchResult:
        endpoint = f"{(self._api_base or '').rstrip('/')}/v2/search"
        response = await self._http.request(
            "POST", endpoint, json={"query": query}, headers={"Authorization": f"Bearer {self._api_key or ''}"}
        )
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results")
        if not isinstance(results, list):
            raise _unexpected(response)
        since = None if time_range is None else _since(time_range)
        count = MAX_RESULTS if max_results is None else min(max_results, MAX_RESULTS)
        hits: list[SearchHit] = []
        for item in results:
            if len(hits) == count:
                break
            hit = _hit(item, response)
            if since is None or hit.published is None or hit.published >= since:
                hits.append(hit)
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _since(time_range: TimeRange) -> datetime:
    return datetime.combine((datetime.now(UTC) - TIME_RANGE_SPANS[time_range]).date(), time(), UTC)


def _error_tag(status: int, body: dict[str, Any]) -> str:
    error = body.get("error")
    lowered = error.strip().lower() if isinstance(error, str) else ""
    return next((tag for start, tag in _ERROR_TAGS if lowered.startswith(start)), "http_error")


_unexpected = partial(unexpected_response, SyntheticProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, text = item.get("url"), item.get("title"), item.get("text")
    if not isinstance(url, str) or not url or not isinstance(title, str):
        raise _unexpected(response)
    if text is not None and not isinstance(text, str):
        raise _unexpected(response)
    published = parse_iso_datetime(
        item.get("published"), provider=SyntheticProvider.METADATA.name, response=response, invalid="raise"
    )
    return SearchHit(url=url, title=title, snippet="", text=text or None, published=published, raw=item)
