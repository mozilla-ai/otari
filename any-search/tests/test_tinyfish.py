"""The TinySearch adapter: the request it sends, how it reads TinySearch's recorded answers, and what it logs."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from any_search import AnySearch, MissingCredentialError, ProviderError, SearchResult
from any_search._http import USER_AGENT
from any_search.providers.tinyfish import MAX_RESULTS

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tinyfish"
KEY = "test-key"
SENTINEL = "sentinel-body-text"


def _recorded(case: str) -> httpx.Response:
    recorded = json.loads((FIXTURES / f"{case}.json").read_text())
    body = recorded["body"]
    if isinstance(body, str):
        return httpx.Response(recorded["status"], text=body)
    return httpx.Response(recorded["status"], json=body)


async def _search(
    answer: httpx.Response | None = None, *, api_base: str | None = None, **kwargs: Any
) -> tuple[SearchResult, httpx.Request]:
    """Search through a transport that answers with ``answer`` and keeps the request it was sent."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return answer if answer is not None else _recorded("normal")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with AnySearch.create("tinyfish", api_key=KEY, api_base=api_base, client=client) as tinyfish:
            result = await tinyfish.search("Apple Music individual plan monthly price", **kwargs)
    return result, sent[0]


def _params(request: httpx.Request) -> dict[str, str]:
    return dict(request.url.params)


def test_metadata() -> None:
    metadata = AnySearch.get_provider_metadata("tinyfish")
    assert (metadata.tier, metadata.env_key, metadata.requires_api_key) == ("production", "TINYFISH_API_KEY", True)
    assert (metadata.query_in_url, metadata.key_in_url) == (True, False)
    assert metadata.max_results == MAX_RESULTS == 10
    assert not [option for option in metadata.options if option.operator_only]
    names = {option.name for option in metadata.options}
    assert not names & {"query", "X-API-Key", "X-TF-Client-Name", "User-Agent"}


@pytest.mark.asyncio
async def test_sends_the_query_as_parameters_of_a_get_and_the_key_as_a_header() -> None:
    _, request = await _search()
    assert (request.method, str(request.url.copy_with(query=None))) == ("GET", "https://api.search.tinyfish.ai/")
    assert _params(request) == {"query": "Apple Music individual plan monthly price"}
    assert (request.headers["X-API-Key"], request.headers["User-Agent"]) == (KEY, USER_AGENT)
    assert request.headers["X-TF-Client-Name"] == "any-search"
    assert KEY not in str(request.url)
    assert request.content == b""


@pytest.mark.asyncio
async def test_api_base_replaces_the_endpoint() -> None:
    _, request = await _search(api_base="https://proxy.example/tinyfish/")
    assert str(request.url.copy_with(query=None)) == "https://proxy.example/tinyfish/"


@pytest.mark.asyncio
async def test_max_results_cuts_the_hits_and_is_not_sent() -> None:
    result, request = await _search(max_results=2)
    assert len(result.hits) == 2
    assert set(_params(request)) == {"query"}


@pytest.mark.asyncio
async def test_max_results_is_capped_at_one_page() -> None:
    answer = httpx.Response(200, json={"results": [_item(str(i)) for i in range(MAX_RESULTS + 1)]})
    result, _ = await _search(answer, max_results=50)
    assert len(result.hits) == MAX_RESULTS


@pytest.mark.asyncio
async def test_options_pass_through_as_parameters_and_lists_are_joined_by_commas() -> None:
    options: dict[str, Any] = {
        "location": "DE",
        "language": "de",
        "domain_type": "news",
        "exclude_domains": ["example.com", "example.org"],
        "after_date": "2026-01-01",
        "page": 1,
    }
    _, request = await _search(**options)
    assert _params(request) == {
        "query": "Apple Music individual plan monthly price",
        "location": "DE",
        "language": "de",
        "domain_type": "news",
        "exclude_domains": "example.com,example.org",
        "after_date": "2026-01-01",
        "page": "1",
    }


@pytest.mark.asyncio
async def test_include_domains_are_joined_and_an_empty_list_is_not_sent() -> None:
    _, request = await _search(include_domains=["github.com", "python.org"], exclude_domains=[])
    params = _params(request)
    assert params["include_domains"] == "github.com,python.org"
    assert "exclude_domains" not in params


@pytest.mark.asyncio
async def test_research_paper_takes_its_year_filters() -> None:
    _, request = await _search(domain_type="research_paper", pub_year_min=2020, pub_year_max=2026)
    params = _params(request)
    assert (params["domain_type"], params["pub_year_min"], params["pub_year_max"]) == ("research_paper", "2020", "2026")


@pytest.mark.asyncio
async def test_an_option_set_to_null_is_not_sent() -> None:
    options: dict[str, Any] = {"location": None, "page": None, "include_domains": None}
    _, request = await _search(**options)
    assert set(_params(request)) == {"query"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("time_range", "minutes"), [("day", "1440"), ("week", "10080"), ("month", "43200"), ("year", "525600")]
)
async def test_time_range_is_recency_minutes_and_wins_over_the_date_options(time_range: str, minutes: str) -> None:
    _, request = await _search(
        time_range=time_range, recency_minutes=5, after_date="2026-01-01", before_date="2026-02-01"
    )
    params = _params(request)
    assert params["recency_minutes"] == minutes
    assert "after_date" not in params and "before_date" not in params


@pytest.mark.asyncio
async def test_reads_the_recorded_answer() -> None:
    result, _ = await _search()
    recorded = _recorded("normal").json()["results"]
    assert [hit.url for hit in result.hits] == [item["url"] for item in recorded]
    first = result.hits[0]
    assert (first.title, first.snippet, first.text) == (recorded[0]["title"], recorded[0]["snippet"], None)
    # An ISO date is read; a display date such as "Jul 17, 2026" stays in raw only.
    assert [hit.published for hit in result.hits][:4] == [
        datetime(2026, 7, 17, 18, 22, tzinfo=UTC),
        None,
        datetime(2026, 7, 17, 22, 52, 4, tzinfo=UTC),
        None,
    ]
    assert first.raw == recorded[0]
    assert (result.cost, result.cost_source, result.error) == (None, "none", None)
    assert result.raw == _recorded("normal").json()


@pytest.mark.asyncio
async def test_an_empty_answer_has_no_hits_and_no_error() -> None:
    result, _ = await _search(_recorded("empty"))
    assert (result.hits, result.error) == ([], None)


@pytest.mark.asyncio
async def test_a_refused_key_raises_with_its_status_and_no_body_text() -> None:
    recorded = _recorded("error")
    with pytest.raises(ProviderError) as raised:
        await _search(recorded)
    assert (raised.value.status, raised.value.tag) == (401, "invalid_api_key")
    assert json.dumps(recorded.json()) not in str(raised.value)


def _failure(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": SENTINEL}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "tag"),
    [
        (_failure(402, "INSUFFICIENT_CREDITS"), "insufficient_credits"),
        (_failure(429, "RATE_LIMIT_EXCEEDED"), "rate_limit_exceeded"),
        (httpx.Response(429, json={"error": {"code": f"{SENTINEL} with spaces"}}), "http_error"),
        (httpx.Response(500, json={"error": 7}), "http_error"),
        (httpx.Response(502, text=f"<html>{SENTINEL}</html>"), "http_error"),
        (httpx.Response(503, json=[SENTINEL]), "http_error"),
    ],
)
async def test_any_failure_is_tagged_by_its_code_without_its_text(answer: httpx.Response, tag: str) -> None:
    with pytest.raises(ProviderError) as raised:
        await _search(answer)
    assert (raised.value.status, raised.value.tag) == (answer.status_code, tag)
    assert SENTINEL not in str(raised.value) and SENTINEL not in repr(raised.value)


def _item(name: str) -> dict[str, Any]:
    return {
        "position": 1,
        "site_name": "Example",
        "title": f"{name.upper()} {SENTINEL}",
        "snippet": f"about {name.upper()} {SENTINEL}",
        "url": f"https://example.com/{name}",
    }


def _answer() -> dict[str, Any]:
    """A successful answer with every field the adapter reads, and a sentinel no error may carry."""
    return {"results": [_item("a")]}


@pytest.mark.asyncio
async def test_unread_fields_are_ignored() -> None:
    body = _answer()
    body["results"][0].update(site_name=7, publisher="unread", newField={"any": "thing"})
    body.update(total_results="unread", page=[7], newTopLevel=[])
    result, _ = await _search(httpx.Response(200, json=body))
    assert [hit.url for hit in result.hits] == ["https://example.com/a"]


@pytest.mark.asyncio
async def test_only_the_items_within_the_count_are_read() -> None:
    body = _answer()
    body["results"].append({"url": "https://example.com/past-the-count"})
    result, _ = await _search(httpx.Response(200, json=body), max_results=1)
    assert [hit.url for hit in result.hits] == ["https://example.com/a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "CAESGQoXaHR0cHM6Ly9leGFtcGxlLmNvbS90b2tlbg",
        "/url?q=x",
        "ftp://example.com/a",
        "",
        "https://",
        "http:///a",
        "http://[::1",
        "https://example.com:not-a-port/a",
        "https://example.com:99999/a",
        "https://exa mple.com/a",
    ],
)
async def test_a_url_that_is_not_a_web_url_is_dropped_and_the_count_filled_after_it(url: str) -> None:
    body = {"results": [{**_item("token"), "url": url}, _item("b"), _item("c")]}
    result, _ = await _search(httpx.Response(200, json=body), max_results=2)
    assert [hit.url for hit in result.hits] == ["https://example.com/b", "https://example.com/c"]


def _without(*path: str | int) -> Any:
    """A change to an answer that deletes the field at ``path``."""

    def change(body: dict[str, Any]) -> None:
        parent: Any = body
        for step in path[:-1]:
            parent = parent[step]
        del parent[path[-1]]

    return change


def _setting(value: Any, *path: str | int) -> Any:
    """A change to an answer that sets the field at ``path`` to ``value``."""

    def change(body: dict[str, Any]) -> None:
        parent: Any = body
        for step in path[:-1]:
            parent = parent[step]
        parent[path[-1]] = value

    return change


ITEM = ("results", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_without("results"), id="results-missing"),
        pytest.param(_setting({}, "results"), id="results-not-a-list"),
        pytest.param(_setting(None, "results"), id="results-null"),
        pytest.param(_setting(["an item"], "results"), id="item-not-an-object"),
        pytest.param(_without(*ITEM, "url"), id="url-missing"),
        pytest.param(_setting(7, *ITEM, "url"), id="url-not-a-string"),
        pytest.param(_without(*ITEM, "title"), id="title-missing"),
        pytest.param(_setting(None, *ITEM, "title"), id="title-null"),
        pytest.param(_setting(None, *ITEM, "snippet"), id="snippet-null"),
        pytest.param(_setting(7, *ITEM, "date"), id="date-not-a-string"),
    ],
)
async def test_a_field_missing_or_of_the_wrong_type_raises_without_the_body(change: Any) -> None:
    body = _answer()
    change(body)
    with pytest.raises(ProviderError) as raised:
        await _search(httpx.Response(200, json=body))
    assert (raised.value.status, raised.value.tag) == (200, "unexpected_response")
    assert SENTINEL not in str(raised.value) and SENTINEL not in repr(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [httpx.Response(200, text="<html>results</html>"), httpx.Response(200, json=[])],
)
async def test_a_body_that_is_not_a_search_answer_is_refused(answer: httpx.Response) -> None:
    with pytest.raises(ProviderError) as raised:
        await _search(answer)
    assert (raised.value.status, raised.value.tag) == (200, "invalid_response")


def test_a_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError, match="TINYFISH_API_KEY"):
        AnySearch.create("tinyfish")


SENTINEL_KEY = "sentinel-key-5a1f62"
SENTINEL_QUERY = "sentinel-query-9e4c17"


@asynccontextmanager
async def _local_tinyfish(*, answers: bool = True) -> AsyncIterator[str]:
    """A local server that answers every request with the recorded search over a real socket, or hangs up."""
    body = json.dumps(_recorded("normal").json()).encode()

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        if answers:
            head = f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
            writer.write(head.encode() + body)
            await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        yield f"http://127.0.0.1:{port}"


def _texts(exc: BaseException | None) -> list[str]:
    texts: list[str] = []
    while exc is not None:
        texts += [str(exc), repr(exc)]
        exc = exc.__cause__ or exc.__context__
    return texts


@pytest.mark.asyncio
@pytest.mark.usefixtures("log_filter")
async def test_no_log_record_from_httpx_or_httpcore_carries_the_key_or_the_query(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Through a real transport, since ``MockTransport`` skips httpcore, which logs below httpx at DEBUG."""
    caplog.set_level(logging.DEBUG)
    async with _local_tinyfish() as api_base, httpx.AsyncClient(trust_env=False) as client:
        async with AnySearch.create("tinyfish", api_key=SENTINEL_KEY, api_base=api_base, client=client) as tinyfish:
            result = await tinyfish.search(SENTINEL_QUERY)
    assert result.hits
    messages = [record.getMessage() for record in caplog.records]
    assert {"httpx", "httpcore.http11"} <= {record.name for record in caplog.records}
    assert [message for message in messages if SENTINEL_KEY in message or SENTINEL_QUERY in message] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("log_filter")
async def test_a_transport_failure_carries_neither_the_key_nor_the_query(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    # The server hangs up without an answer, which httpx raises as a transport error.
    async with _local_tinyfish(answers=False) as api_base, httpx.AsyncClient(trust_env=False) as client:
        async with AnySearch.create("tinyfish", api_key=SENTINEL_KEY, api_base=api_base, client=client) as tinyfish:
            with pytest.raises(ProviderError) as raised:
                await tinyfish.search(SENTINEL_QUERY)
    assert raised.value.tag == "network"
    texts = _texts(raised.value) + [record.getMessage() for record in caplog.records]
    assert [text for text in texts if SENTINEL_KEY in text or SENTINEL_QUERY in text] == []
