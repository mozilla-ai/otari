"""The Olostep adapter: the request it sends, how it reads recorded answers, and the fields it checks."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from any_search import AnySearch, MissingCredentialError, ProviderError, SearchResult, UnsupportedParameterError
from any_search._http import USER_AGENT
from any_search.providers.olostep import DEFAULT_LIMIT, MAX_RESULTS

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "olostep"
KEY = "test-key"
QUERY = "python release schedule"
SENTINEL = "sentinel-body-text"


def _recorded(case: str) -> httpx.Response:
    recorded = json.loads((FIXTURES / f"{case}.json").read_text())
    return httpx.Response(recorded["status"], json=recorded["body"])


async def _search(
    answer: httpx.Response | None = None, *, api_base: str | None = None, **kwargs: Any
) -> tuple[SearchResult, httpx.Request]:
    """Search through a transport that answers with ``answer`` and keeps the request it was sent."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return answer if answer is not None else _recorded("normal")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with AnySearch.create("olostep", api_key=KEY, api_base=api_base, client=client) as olostep:
            result = await olostep.search(QUERY, **kwargs)
    return result, sent[0]


def _payload(request: httpx.Request) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(request.content)
    return payload


def _item(**fields: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "url": "https://example.com/page",
        "title": f"Title {SENTINEL}",
        "description": f"Description {SENTINEL}",
        "published_at": None,
    }
    item.update(fields)
    return item


def _answer(*items: Any) -> dict[str, Any]:
    """A successful answer holding ``items`` as its links."""
    return {"id": "search_1", "object": "search", "credits_consumed": 15, "result": {"links": list(items)}}


def test_metadata() -> None:
    metadata = AnySearch.get_provider_metadata("olostep")
    assert (metadata.tier, metadata.env_key, metadata.requires_api_key) == ("production", "OLOSTEP_API_KEY", True)
    assert (metadata.env_api_base, metadata.default_api_base) == (None, "https://api.olostep.com")
    assert (metadata.query_in_url, metadata.key_in_url, metadata.reports_cost) == (False, False, False)
    assert metadata.max_results == MAX_RESULTS == 25
    assert not any(option.cost_tier for option in metadata.options)
    assert [option.name for option in metadata.options if option.operator_only] == ["scrape_options"]
    # A people or companies search, which category asks for, has its own price and an answer the envelope cannot read.
    assert not {option.name for option in metadata.options} & {"query", "limit", "category", "metadata", "storage"}


@pytest.mark.asyncio
async def test_posts_the_query_and_the_limit_with_a_bearer_key() -> None:
    _, request = await _search()
    assert (request.method, str(request.url)) == ("POST", "https://api.olostep.com/v1/searches")
    assert _payload(request) == {"query": QUERY, "limit": DEFAULT_LIMIT}
    assert (request.headers["Authorization"], request.headers["User-Agent"]) == (f"Bearer {KEY}", USER_AGENT)


@pytest.mark.asyncio
async def test_api_base_replaces_the_endpoint() -> None:
    _, request = await _search(api_base="https://proxy.example/olostep/")
    assert str(request.url) == "https://proxy.example/olostep/v1/searches"


@pytest.mark.asyncio
async def test_native_options_are_sent_as_given_and_none_is_not_sent() -> None:
    options: dict[str, Any] = {
        "include_domains": ["python.org"],
        "fast_mode": True,
        "zero_data_retention": False,
        "scrape_options": {"formats": ["markdown"], "timeout": 10},
    }
    _, request = await _search(**options, exclude_domains=None)
    assert _payload(request) == {"query": QUERY, "limit": DEFAULT_LIMIT, **options}


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_results", "limit"), [(1, 1), (25, 25), (100, 25)])
async def test_max_results_is_the_limit_at_most_25(max_results: int, limit: int) -> None:
    _, request = await _search(max_results=max_results)
    assert _payload(request)["limit"] == limit


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["limit", "category", "metadata", "storage"])
async def test_a_reserved_or_unoffered_option_is_refused(name: str) -> None:
    with pytest.raises(UnsupportedParameterError, match=name):
        await _search(None, **{name: "x"})


@pytest.mark.asyncio
async def test_time_range_is_not_sent_and_drops_only_the_hits_dated_before_its_first_day() -> None:
    now = datetime.now(UTC)
    first_day = (now - timedelta(days=7)).date()
    answer = _answer(
        _item(url="https://example.com/old", published_at=(first_day - timedelta(days=1)).isoformat()),
        _item(url="https://example.com/first-day", published_at=first_day.isoformat()),
        _item(url="https://example.com/undated"),
        _item(url="https://example.com/recent", published_at=now.strftime("%Y-%m-%dT%H:%M:%SZ")),
    )
    result, request = await _search(httpx.Response(200, json=answer), time_range="week")
    assert [hit.url.rsplit("/", 1)[1] for hit in result.hits] == ["first-day", "undated", "recent"]
    assert _payload(request) == {"query": QUERY, "limit": DEFAULT_LIMIT}


@pytest.mark.asyncio
async def test_reads_the_recorded_answer() -> None:
    result, _ = await _search()
    recorded = _recorded("normal").json()
    links = recorded["result"]["links"]
    assert [hit.url for hit in result.hits] == [item["url"] for item in links]
    assert [hit.title for hit in result.hits] == [item["title"] for item in links]
    assert [hit.snippet for hit in result.hits] == [item["description"] for item in links]
    assert [hit.published for hit in result.hits] == [None, datetime(2026, 6, 10, tzinfo=UTC)]
    assert all(hit.text is None for hit in result.hits)
    assert [hit.raw for hit in result.hits] == links
    assert (result.cost, result.cost_source, result.error) == (None, "none", None)
    assert result.raw == recorded


@pytest.mark.asyncio
async def test_the_recorded_empty_answer_has_no_hits() -> None:
    result, _ = await _search(_recorded("empty"))
    assert (result.hits, result.error) == ([], None)


@pytest.mark.asyncio
async def test_markdown_content_is_the_text() -> None:
    answer = _answer(_item(markdown_content="# Page"), _item(markdown_content=None), _item(markdown_content=""))
    result, _ = await _search(httpx.Response(200, json=answer))
    assert [hit.text for hit in result.hits] == ["# Page", None, None]


@pytest.mark.asyncio
async def test_published_at_is_a_day_or_a_time_and_one_that_does_not_parse_stays_in_raw() -> None:
    answer = _answer(
        _item(published_at="2026-12-25"), _item(published_at="2026-12-27T23:00:09Z"), _item(published_at="last week")
    )
    result, _ = await _search(httpx.Response(200, json=answer))
    assert [hit.published for hit in result.hits] == [
        datetime(2026, 12, 25, tzinfo=UTC),
        datetime(2026, 12, 27, 23, 0, 9, tzinfo=UTC),
        None,
    ]
    assert result.hits[2].raw["published_at"] == "last week"


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["", "example.com/page", "ftp://example.com/file", "https://"])
async def test_a_result_without_a_web_url_is_dropped_and_the_count_filled_after_it(url: str) -> None:
    answer = _answer(
        *(_item(url=u) for u in (url, "https://example.com/a", "https://example.com/b", "https://c.example"))
    )
    result, _ = await _search(httpx.Response(200, json=answer), max_results=2)
    assert [hit.url for hit in result.hits] == ["https://example.com/a", "https://example.com/b"]


@pytest.mark.asyncio
async def test_a_result_without_a_description_or_a_date_has_none() -> None:
    answer = _answer({"url": "https://example.com/", "title": ""}, _item(description=None))
    result, _ = await _search(httpx.Response(200, json=answer))
    assert [(hit.snippet, hit.published) for hit in result.hits] == [("", None), ("", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="result-missing"),
        pytest.param({"result": [SENTINEL]}, id="result-not-an-object"),
        pytest.param({"result": {}}, id="links-missing"),
        pytest.param({"result": {"links": None}}, id="links-null"),
        pytest.param({"result": {"links": {"0": SENTINEL}}}, id="links-not-a-list"),
        pytest.param(_answer(SENTINEL), id="item-not-an-object"),
        pytest.param(_answer({"title": SENTINEL}), id="url-missing"),
        pytest.param(_answer(_item(url=[SENTINEL])), id="url-not-a-string"),
        pytest.param(_answer({"url": "https://example.com/"}), id="title-missing"),
        pytest.param(_answer(_item(title=[SENTINEL])), id="title-not-a-string"),
        pytest.param(_answer(_item(description={"text": SENTINEL})), id="description-not-a-string"),
        pytest.param(_answer(_item(markdown_content=[SENTINEL])), id="markdown-not-a-string"),
        pytest.param(_answer(_item(published_at=1798421001)), id="published-not-a-string"),
    ],
)
async def test_a_field_missing_or_of_the_wrong_type_raises_without_the_body(body: dict[str, Any]) -> None:
    with pytest.raises(ProviderError) as raised:
        await _search(httpx.Response(200, json=body))
    assert (raised.value.status, raised.value.tag) == (200, "unexpected_response")
    assert SENTINEL not in str(raised.value) and SENTINEL not in repr(raised.value)


@pytest.mark.asyncio
async def test_the_recorded_refused_key_is_tagged_with_its_code() -> None:
    with pytest.raises(ProviderError) as raised:
        await _search(_recorded("error"))
    assert (raised.value.provider, raised.value.status, raised.value.tag) == ("olostep", 401, "invalid_api_key")
    assert "invalid. Try" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "tag"),
    [
        (402, {"code": "credits_exhausted", "detail": SENTINEL}, "credits_exhausted"),
        (400, {"code": "validation_error", "errors": [{"message": f"{QUERY} {SENTINEL}"}]}, "validation_error"),
        (500, {"code": f"not a code {SENTINEL}", "detail": SENTINEL}, "http_error"),
        (502, {"message": SENTINEL}, "http_error"),
    ],
)
async def test_a_failure_is_tagged_with_its_code_and_carries_no_body_text(
    status: int, body: dict[str, Any], tag: str
) -> None:
    with pytest.raises(ProviderError) as raised:
        await _search(httpx.Response(status, json=body))
    assert (raised.value.status, raised.value.tag) == (status, tag)
    assert SENTINEL not in str(raised.value) and QUERY not in str(raised.value)


def test_a_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLOSTEP_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError, match="OLOSTEP_API_KEY"):
        AnySearch.create("olostep")
