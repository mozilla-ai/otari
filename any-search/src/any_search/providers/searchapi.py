"""Google phased ``num`` out in September 2025, yet SearchApi still honors a ``num`` below 10 and
answers a larger one as 10 (checked 2026-11-23).
"""

from functools import partial
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx

from any_search._api import AnySearch
from any_search._errors import safe_tag
from any_search._http import is_web_url
from any_search._response import read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchError, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 10
"""The most results SearchApi returns for one search: one page of Google's results."""

_TIME_PERIODS = {"day": "last_day", "week": "last_week", "month": "last_month", "year": "last_year"}
# The sentence SearchApi puts in ``error`` when Google answered no results; any other sentence is an error.
_NO_RESULTS = "Google didn't return any results."
_TIME_OPTIONS = ("time_period", "time_period_min", "time_period_max")

_QUERY_OPTIONS = (
    "gl",
    "hl",
    "location",
    "device",
    "safe",
    "page",
    "time_period",
    "time_period_min",
    "time_period_max",
    "lr",
    "cr",
    "nfpr",
    "filter",
)

_STATUS_TAGS = {
    400: "invalid_request",
    401: "invalid_api_key",
    402: "payment_required",
    429: "rate_limited",
}


class SearchApiProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="searchapi",
        doc_url="https://www.searchapi.io/docs/google",
        env_key="SEARCHAPI_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://www.searchapi.io",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=True,
        key_in_url=False,
        options=[
            OptionSpec(
                name="gl",
                type="string",
                description=(
                    "The country to search from, a two-letter code such as us, de or jp. SearchApi's default is us."
                ),
            ),
            OptionSpec(
                name="hl",
                type="string",
                description=(
                    "The interface language, such as en or de: the language Google renders the page "
                    "and the result dates in, not a filter on the pages found (that is lr). "
                    "SearchApi's default is en."
                ),
            ),
            OptionSpec(
                name="location",
                type="string",
                description=(
                    "The place the search is run from, as Google names it, such as Kansas City, Kansas; "
                    "the most popular match is taken."
                ),
            ),
            OptionSpec(
                name="device",
                type="string",
                enum=["desktop", "mobile", "tablet"],
                description="The device Google is searched as. SearchApi's default is desktop.",
            ),
            OptionSpec(
                name="safe",
                type="string",
                enum=["active", "blur", "off"],
                description="Google's SafeSearch level. SearchApi's default is blur.",
            ),
            OptionSpec(
                name="page",
                type="integer",
                description="The page of results, from 1; a page holds max_results results, at most 10.",
            ),
            OptionSpec(
                name="time_period",
                type="string",
                enum=[
                    "last_1_minute",
                    "last_5_minutes",
                    "last_15_minutes",
                    "last_30_minutes",
                    "last_hour",
                    "last_day",
                    "last_week",
                    "last_month",
                    "last_year",
                ],
                description=(
                    "SearchApi's own recency filter, finer than time_range below a day. time_range, when passed, wins."
                ),
            ),
            OptionSpec(
                name="time_period_min",
                type="string",
                description="Only results from this date on, as MM/DD/YYYY.",
            ),
            OptionSpec(
                name="time_period_max",
                type="string",
                description="Only results up to this date, as MM/DD/YYYY.",
            ),
            OptionSpec(
                name="lr",
                type="string",
                description="Only pages in these languages, such as lang_de or lang_it|lang_de.",
            ),
            OptionSpec(
                name="cr",
                type="string",
                description=(
                    "Only pages from this country, such as countryDE, by their domain or where they are served from."
                ),
            ),
            OptionSpec(
                name="nfpr",
                type="integer",
                description="1 leaves out the results of Google's spelling correction. SearchApi's default is 0.",
            ),
            OptionSpec(
                name="filter",
                type="integer",
                description=(
                    "0 turns off Google's duplicate content and host crowding filters. SearchApi's default is 1."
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
        count = MAX_RESULTS if max_results is None else min(max_results, MAX_RESULTS)
        params: dict[str, Any] = {"engine": "google", "q": query, "num": count}
        params.update({name: options[name] for name in _QUERY_OPTIONS if options.get(name) is not None})
        if time_range is not None:
            for name in _TIME_OPTIONS:
                params.pop(name, None)
            params["time_period"] = _TIME_PERIODS[time_range]
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}

        endpoint = f"{(self._api_base or '').rstrip('/')}/api/v1/search"
        response = await self._http.request("GET", endpoint, params=params, headers=headers)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        metadata = body.get("search_metadata")
        if not isinstance(metadata, dict) or not isinstance(metadata.get("status"), str):
            raise _unexpected(response)
        if metadata["status"] != "Success":
            error = SearchError(tag=_status_tag(metadata["status"]))
            return SearchResult(provider=self.METADATA.name, hits=[], cost_source="none", error=error, raw=body)
        if "organic_results" not in body:
            # No results is a 200 with no ``organic_results``, carrying Google's no-results sentence
            # in ``error`` or no ``error`` at all.
            error_text = body.get("error")
            if "error" in body and not isinstance(error_text, str):
                raise _unexpected(response)
            if isinstance(error_text, str) and error_text != _NO_RESULTS:
                error = SearchError(tag="provider_error")
                return SearchResult(provider=self.METADATA.name, hits=[], cost_source="none", error=error, raw=body)
        results = body.get("organic_results", [])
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


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return _STATUS_TAGS.get(status)


def _status_tag(status: str) -> str:
    return safe_tag(status.strip().lower().replace(" ", "_")) or "error"


_unexpected = partial(unexpected_response, SearchApiProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit | None:
    if not isinstance(item, dict):
        raise _unexpected(response)
    # SearchApi omits ``snippet`` on some results and never sends null.
    link, title, snippet = item.get("link"), item.get("title"), item.get("snippet", "")
    if not isinstance(link, str) or not isinstance(title, str) or not isinstance(snippet, str):
        raise _unexpected(response)
    url = _destination(link)
    if url is None:
        return None
    return SearchHit(url=url, title=title, snippet=snippet, raw=item)


def _destination(link: str) -> str | None:
    """``google.com/goto?url=...`` is a Google redirect whose ``url`` is usually an opaque session
    token, not an address; a hit with it would fetch Google.
    """
    if not is_web_url(link):
        return None
    parts = urlsplit(link)
    if (parts.hostname or "").lower() in ("google.com", "www.google.com") and parts.path == "/goto":
        target = parse_qs(parts.query).get("url", [""])[0]
        return target if is_web_url(target) else None
    return link
