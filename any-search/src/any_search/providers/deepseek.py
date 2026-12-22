"""DeepSeek counts the ``after:`` day from midnight China Standard Time (UTC+8), and the operator
counts toward its 128-character query limit.
"""

from datetime import UTC, datetime
from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import safe_tag
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import TIME_RANGE_SPANS, OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 50
"""The most results DeepSeek returns for one search."""

_PASSED_THROUGH = ("ori_question", "localization", "need_content")


class DeepSeekProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="deepseek",
        doc_url="https://api-docs.deepseek.com/api/search",
        env_key="DEEPSEEK_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.deepseek.com",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=False,
        key_in_url=False,
        options=[
            OptionSpec(
                name="ori_question",
                type="string",
                description="The question behind the search, up to 128 characters, to help DeepSeek read the query.",
            ),
            OptionSpec(
                name="localization",
                type="string",
                default="",
                description="An IP address to localize the results to.",
            ),
            OptionSpec(
                name="need_content",
                type="boolean",
                default=False,
                description="Return each page's text, which becomes the hit's text. The price is the same.",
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
        payload: dict[str, Any] = {"query": query if time_range is None else f"{query} after:{_since(time_range)}"}
        limit = None if max_results is None else min(max_results, MAX_RESULTS)
        if limit is not None:
            payload["count"] = limit
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})

        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/tools/search"
        response = await self._http.request(
            "POST", endpoint, json=payload, headers={"Authorization": f"Bearer {self._api_key or ''}"}
        )
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results = body.get("results")
        if not isinstance(results, list):
            raise _unexpected(response)
        hits = [_hit(item, response) for item in results[:limit]]
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _since(time_range: TimeRange) -> str:
    return (datetime.now(UTC) - TIME_RANGE_SPANS[time_range]).date().isoformat()


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    error = body.get("error")
    return (safe_tag(error.get("type")) or safe_tag(error.get("code"))) if isinstance(error, dict) else None


_unexpected = partial(unexpected_response, DeepSeekProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, snippet, content = item.get("url"), item.get("title"), item.get("snippet"), item.get("content")
    if not isinstance(url, str) or not url:
        raise _unexpected(response)
    if not isinstance(title, str) or not isinstance(snippet, str) or not isinstance(content, str):
        raise _unexpected(response)
    if "date" not in item:
        raise _unexpected(response)
    published = parse_iso_datetime(
        item["date"], provider=DeepSeekProvider.METADATA.name, response=response, invalid="raise"
    )
    return SearchHit(url=url, title=title, snippet=snippet, text=content or None, published=published, raw=item)
