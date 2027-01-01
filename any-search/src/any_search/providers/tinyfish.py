"""TinySearch, TinyFish's web search API, has no result-count parameter and answers one page of
results per call, so ``max_results`` only cuts that page.
"""

from functools import partial
from typing import Any

import httpx

from any_search._api import AnySearch
from any_search._errors import safe_tag
from any_search._http import is_web_url
from any_search._response import parse_iso_datetime, read_json_object, unexpected_response
from any_search._types import OptionSpec, ProviderMetadata, SearchHit, SearchResult, TimeRange

MAX_RESULTS = 10
"""The most results TinySearch returns for one search: one page."""

_QUERY_OPTIONS = (
    "location",
    "language",
    "domain_type",
    "include_domains",
    "exclude_domains",
    "recency_minutes",
    "after_date",
    "before_date",
    "pub_year_min",
    "pub_year_max",
    "page",
)

_LIST_OPTIONS = ("include_domains", "exclude_domains")

_DATE_OPTIONS = ("recency_minutes", "after_date", "before_date")

_RECENCY_MINUTES = {"day": 1440, "week": 10080, "month": 43200, "year": 525600}


class TinyFishProvider(AnySearch):
    METADATA = ProviderMetadata(
        name="tinyfish",
        doc_url="https://docs.tinyfish.ai/tinysearch/api/search",
        env_key="TINYFISH_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.search.tinyfish.ai",
        tier="production",
        max_results=MAX_RESULTS,
        query_in_url=True,
        key_in_url=False,
        options=[
            OptionSpec(
                name="location",
                type="string",
                description=(
                    "The country to search from, a code such as US, GB or DE. Without it, TinySearch derives it "
                    "from language, or uses US."
                ),
            ),
            OptionSpec(
                name="language",
                type="string",
                description=(
                    "The language of the results, a code such as en, fr or de. Without it, TinySearch derives it "
                    "from location, or uses en."
                ),
            ),
            OptionSpec(
                name="domain_type",
                type="string",
                enum=["web", "news", "research_paper"],
                default="web",
                description="What to search: web, news or research_paper. Dates are refused with research_paper.",
            ),
            OptionSpec(
                name="include_domains",
                type="array",
                description=(
                    "Domains to limit results to, such as github.com. With exclude_domains, at most 1,000 "
                    "characters once joined by commas."
                ),
            ),
            OptionSpec(
                name="exclude_domains",
                type="array",
                description="Domains to leave out, such as example.com.",
            ),
            OptionSpec(
                name="recency_minutes",
                type="integer",
                description=(
                    "Only results from the last this many minutes, from 1 to 5,256,000. Refused with after_date "
                    "or before_date. time_range, when passed, wins."
                ),
            ),
            OptionSpec(
                name="after_date",
                type="string",
                description="Only results dated after a date (YYYY-MM-DD).",
            ),
            OptionSpec(
                name="before_date",
                type="string",
                description="Only results dated before a date (YYYY-MM-DD), on or after after_date.",
            ),
            OptionSpec(
                name="pub_year_min",
                type="integer",
                description="With research_paper, only papers published in or after a year.",
            ),
            OptionSpec(
                name="pub_year_max",
                type="integer",
                description="With research_paper, only papers published in or before a year.",
            ),
            OptionSpec(
                name="page",
                type="integer",
                default=0,
                description="The zero-based page of results, up to 10: 1 is the second page.",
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
        params: dict[str, Any] = {"query": query}
        params.update({name: options[name] for name in _QUERY_OPTIONS if options.get(name) is not None})
        for name in _LIST_OPTIONS:
            if isinstance(params.get(name), (list, tuple)):
                if params[name]:
                    params[name] = ",".join(str(domain) for domain in params[name])
                else:
                    del params[name]
        if time_range is not None:
            for name in _DATE_OPTIONS:
                params.pop(name, None)
            params["recency_minutes"] = _RECENCY_MINUTES[time_range]
        headers = {"X-API-Key": self._api_key or "", "X-TF-Client-Name": "any-search"}

        endpoint = f"{(self._api_base or '').rstrip('/')}/"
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


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    error = body.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return safe_tag(code.lower()) if isinstance(code, str) else None


_unexpected = partial(unexpected_response, TinyFishProvider.METADATA.name)


def _hit(item: Any, response: httpx.Response) -> SearchHit | None:
    if not isinstance(item, dict):
        raise _unexpected(response)
    url, title, snippet = item.get("url"), item.get("title"), item.get("snippet", "")
    if not isinstance(url, str) or not isinstance(title, str) or not isinstance(snippet, str):
        raise _unexpected(response)
    if not is_web_url(url):
        return None
    return SearchHit(
        url=url,
        title=title,
        snippet=snippet,
        published=parse_iso_datetime(item.get("date"), provider=TinyFishProvider.METADATA.name, response=response),
        raw=item,
    )
