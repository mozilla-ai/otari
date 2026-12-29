"""SearXNG answers a 403 when ``json`` is not among the instance's ``search.formats``, and so can a
proxy in front of it.
"""

import re
from datetime import datetime
from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import UnsupportedValueError
from any_search._http import is_web_url
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchError, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 100
"""The most hits the adapter returns from one search, which is one page of SearXNG's merged results."""

_FIELD_OPTIONS = ("engines", "categories", "language", "safesearch", "pageno")

_ISO_DATE_START = re.compile(r"\d{4}-\d{2}-\d{2}")

_METHODS = ("get", "post")

_ERROR_TAGS = (("invalid value", "invalid_parameter"), ("empty ", "invalid_parameter"))


class SearxngProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="searxng",
        doc_url="https://docs.searxng.org/dev/search_api.html",
        env_key=None,
        env_api_base="SEARXNG_BASE_URL",
        requires_api_key=False,
        requires_api_base=True,
        default_api_base=None,
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=True,
        key_in_url=False,
        options=[
            OptionSpec(
                name="engines",
                type="string",
                description=(
                    "The engines to search, comma-separated, such as wikinews,arxiv. SearXNG ignores a name it does "
                    "not know, and with no name it knows searches its default engines. An engine that fails is "
                    "suspended for everyone the instance serves."
                ),
                operator_only=True,
            ),
            OptionSpec(
                name="method",
                type="string",
                enum=list(_METHODS),
                default=_METHODS[0],
                description=(
                    "How the search is sent: get puts the query in the URL, which the instance's access log can "
                    "record; post sends it as form data."
                ),
                operator_only=True,
            ),
            OptionSpec(
                name="categories",
                type="string",
                description="The categories to search, comma-separated, such as general, news or science.",
            ),
            OptionSpec(
                name="language",
                type="string",
                description="The language to search in, such as en, de-CH or all. The instance's setting by default.",
            ),
            OptionSpec(
                name="safesearch",
                type="integer",
                description="Filter adult content: 0 none, 1 moderate, 2 strict. The instance's setting by default.",
            ),
            OptionSpec(name="pageno", type="integer", default=1, description="The page of results, from 1."),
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
        fields: dict[str, Any] = {"q": query, "format": "json"}
        fields.update({name: options[name] for name in _FIELD_OPTIONS if options.get(name) is not None})
        if time_range is not None:
            fields["time_range"] = time_range

        method = options.get("method")
        if method is None:
            method = _METHODS[0]
        if method not in _METHODS:
            raise UnsupportedValueError(self.METADATA.name, "method", list(_METHODS))

        endpoint = f"{(self._api_base or '').rstrip('/')}/search"
        if method == "post":
            response = await self._http.request("POST", endpoint, data=fields)
        else:
            response = await self._http.request("GET", endpoint, params=fields)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        results, unresponsive = body.get("results"), body.get("unresponsive_engines", [])
        if not isinstance(results, list) or not isinstance(unresponsive, list):
            raise _unexpected(response)
        hits: list[SearchHit] = []
        for item in results:
            if len(hits) == count:
                break
            hit = _hit(item, response)
            if hit is not None:
                hits.append(hit)
        if not hits and unresponsive:
            error = SearchError(tag="engines_unresponsive")
            return SearchResult(provider=self.METADATA.name, hits=[], cost_source="none", error=error, raw=body)
        return SearchResult(provider=self.METADATA.name, hits=hits, cost_source="none", raw=body)


def _error_tag(status: int, body: dict[str, Any]) -> str:
    if status == 403:
        return "forbidden"
    if status != 400:
        return "http_error"
    error = body.get("error")
    lowered = error.strip().lower() if isinstance(error, str) else ""
    return next((tag for start, tag in _ERROR_TAGS if lowered.startswith(start)), "http_error")


_unexpected = partial(unexpected_response, SearxngProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit | None:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, content = item.get("url"), item.get("title", ""), item.get("content", "")
    if not isinstance(url, str | None) or not isinstance(title, str) or not isinstance(content, str):
        raise _unexpected(response)
    if url is None or not is_web_url(url):
        return None
    return SearchHit(url=url, title=title, snippet=content, published=_published(item, response), raw=item)


def _published(item: dict[str, Any], response: httpx.Response) -> datetime | None:
    value = item.get("publishedDate")
    iso = isinstance(value, str) and _ISO_DATE_START.match(value)
    return parse_iso_datetime(
        value, provider=SearxngProvider.METADATA.name, response=response, invalid="raise" if iso else "none"
    )
