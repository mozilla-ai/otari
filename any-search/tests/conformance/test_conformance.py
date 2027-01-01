"""What every provider must do, checked over ``AnySearch.get_supported_providers()``.

A provider joins by adding to ``SCENARIOS`` how to drive it into each case. A
provider that calls HTTP answers from a handler on ``httpx.MockTransport``,
replaying its recorded fixtures.
"""

import inspect
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import httpx
import pytest

from any_search import (
    SHARED_PARAMETERS,
    AnySearch,
    ProviderError,
    SearchError,
    SearchResult,
    TimeRange,
    UnsupportedParameterError,
)

Case = Literal["normal", "empty", "error", "in_body_error"]


@dataclass(frozen=True)
class Scenario:
    options: dict[str, Any] = field(default_factory=dict)
    # Answers the provider's requests; None for a provider that sends none.
    handler: Callable[[httpx.Request], httpx.Response] | None = None


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _replay(provider: str, case: str) -> Callable[[httpx.Request], httpx.Response]:
    """Answer every request with the response recorded in ``fixtures/<provider>/<case>.json``."""
    recorded = json.loads((FIXTURES / provider / f"{case}.json").read_text())
    body = recorded["body"]

    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(recorded["status"], text=body)
        return httpx.Response(recorded["status"], json=body)

    return handler


# A provider that signals no error inside a successful response leaves "in_body_error" out.
SCENARIOS: dict[str, dict[Case, Scenario]] = {
    "brave": {
        "normal": Scenario(handler=_replay("brave", "normal")),
        "empty": Scenario(handler=_replay("brave", "empty")),
        "error": Scenario(handler=_replay("brave", "error")),
    },
    "deepseek": {
        "normal": Scenario(handler=_replay("deepseek", "normal")),
        "empty": Scenario(handler=_replay("deepseek", "empty")),
        "error": Scenario(handler=_replay("deepseek", "error")),
    },
    "exa": {
        "normal": Scenario(handler=_replay("exa", "normal")),
        "empty": Scenario(handler=_replay("exa", "empty")),
        "error": Scenario(handler=_replay("exa", "error")),
    },
    "firecrawl": {
        "normal": Scenario(handler=_replay("firecrawl", "normal")),
        "empty": Scenario(handler=_replay("firecrawl", "empty")),
        "error": Scenario(handler=_replay("firecrawl", "error")),
    },
    "fake": {
        "normal": Scenario(),
        "empty": Scenario({"hits": []}),
        "error": Scenario({"error": "rate_limit", "error_status": 429}),
        "in_body_error": Scenario({"in_body_error": "engine_unavailable"}),
    },
    # Recorded without a key. The fixture sets KEENABLE_API_KEY, so these replay on the keyed endpoint,
    # whose answer has the same shape plus a usage object the adapter does not read.
    "keenable": {
        "normal": Scenario(handler=_replay("keenable", "normal")),
        "empty": Scenario(handler=_replay("keenable", "empty")),
        "error": Scenario(handler=_replay("keenable", "error")),
    },
    "mojeek": {
        "normal": Scenario(handler=_replay("mojeek", "normal")),
        "empty": Scenario(handler=_replay("mojeek", "empty")),
        "error": Scenario(handler=_replay("mojeek", "error")),
        "in_body_error": Scenario(handler=_replay("mojeek", "in_body_error")),
    },
    "perplexity": {
        "normal": Scenario(handler=_replay("perplexity", "normal")),
        "empty": Scenario(handler=_replay("perplexity", "empty")),
        "error": Scenario(handler=_replay("perplexity", "error")),
    },
    "searchapi": {
        "normal": Scenario(handler=_replay("searchapi", "normal")),
        "empty": Scenario(handler=_replay("searchapi", "empty")),
        "error": Scenario(handler=_replay("searchapi", "error")),
    },
    "searxng": {
        "normal": Scenario(handler=_replay("searxng", "normal")),
        "empty": Scenario(handler=_replay("searxng", "empty")),
        "error": Scenario(handler=_replay("searxng", "error")),
        "in_body_error": Scenario(handler=_replay("searxng", "in_body_error")),
    },
    "serply": {
        "normal": Scenario(handler=_replay("serply", "normal")),
        "empty": Scenario(handler=_replay("serply", "empty")),
        "error": Scenario(handler=_replay("serply", "error")),
    },
    "specstream": {
        "normal": Scenario(handler=_replay("specstream", "normal")),
        "empty": Scenario(handler=_replay("specstream", "empty")),
        "error": Scenario(handler=_replay("specstream", "error")),
    },
    "tavily": {
        "normal": Scenario(handler=_replay("tavily", "normal")),
        "empty": Scenario(handler=_replay("tavily", "empty")),
        "error": Scenario(handler=_replay("tavily", "error")),
    },
    "tinyfish": {
        "normal": Scenario(handler=_replay("tinyfish", "normal")),
        "empty": Scenario(handler=_replay("tinyfish", "empty")),
        "error": Scenario(handler=_replay("tinyfish", "error")),
    },
    # Synthetic's "normal" is the example its documentation gives, and "empty" that shape with no
    # results; neither is a recording, since a search needs a subscription. Record both once one is
    # available.
    "synthetic": {
        "normal": Scenario(handler=_replay("synthetic", "normal")),
        "empty": Scenario(handler=_replay("synthetic", "empty")),
        "error": Scenario(handler=_replay("synthetic", "error")),
    },
    "youdotcom": {
        "normal": Scenario(handler=_replay("youdotcom", "normal")),
        "empty": Scenario(handler=_replay("youdotcom", "empty")),
        "error": Scenario(handler=_replay("youdotcom", "error")),
    },
}

PROVIDERS = AnySearch.get_supported_providers()
# The test tier answers from memory and sends no requests.
HTTP_PROVIDERS = [provider for provider in PROVIDERS if AnySearch.get_provider_metadata(provider).tier != "test"]
SENTINEL_QUERY = "sentinel-query-5f1c2b"
SENTINEL_KEY = "sentinel-key-9d4e7a"
TIMEOUT = 7.5


@pytest.fixture(autouse=True)
def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every provider that reads a key or a base URL from the environment a fake one, never the developer's own."""
    for provider in PROVIDERS:
        metadata = AnySearch.get_provider_metadata(provider)
        if metadata.env_key:
            monkeypatch.setenv(metadata.env_key, "conformance-key")
        if metadata.env_api_base:
            monkeypatch.setenv(metadata.env_api_base, "https://conformance.example")


def _scenario(provider: str, case: Case) -> Scenario:
    scenario = SCENARIOS[provider].get(case)
    if scenario is None:
        pytest.skip(f"{provider} signals no {case}")
    return scenario


@asynccontextmanager
async def _provider(provider: str, scenario: Scenario, **kwargs: Any) -> AsyncIterator[AnySearch]:
    async with AsyncExitStack() as stack:
        if scenario.handler is not None and "client" not in kwargs:
            transport = httpx.MockTransport(scenario.handler)
            kwargs["client"] = await stack.enter_async_context(httpx.AsyncClient(transport=transport))
        yield await stack.enter_async_context(AnySearch.create(provider, timeout=TIMEOUT, **kwargs))


async def _search(provider: str, case: Case, **kwargs: Any) -> SearchResult:
    scenario = _scenario(provider, case)
    async with _provider(provider, scenario) as engine:
        return await engine.search("conformance", **scenario.options, **kwargs)


def _exception_texts(exc: BaseException | None) -> list[str]:
    texts: list[str] = []
    while exc is not None:
        texts += [str(exc), repr(exc)]
        exc = exc.__cause__ or exc.__context__
    return texts


def test_every_provider_has_scenarios() -> None:
    assert sorted(SCENARIOS) == PROVIDERS
    for cases in SCENARIOS.values():
        assert {"normal", "empty", "error"} <= cases.keys()


@pytest.mark.parametrize("provider", PROVIDERS)
def test_metadata_describes_the_provider(provider: str) -> None:
    metadata = AnySearch.get_provider_metadata(provider)
    assert metadata.name == provider
    assert metadata.max_results >= 1
    assert metadata.env_key or not metadata.requires_api_key
    names = [option.name for option in metadata.options]
    assert len(names) == len(set(names))
    assert not {"max_results", "time_range"} & set(names)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_normal_answer_fills_the_envelope(provider: str) -> None:
    result = await _search(provider, "normal")
    assert result.provider == provider
    assert result.hits
    assert result.error is None
    for hit in result.hits:
        assert hit.url
        assert isinstance(hit.title, str)
        assert isinstance(hit.snippet, str)
    assert (result.cost is None) == (result.cost_source == "none")
    assert (result.cost_source == "reported") == AnySearch.get_provider_metadata(provider).reports_cost
    assert "raw=" not in repr(result)
    assert "raw=" not in repr(result.hits[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_max_results_is_honored(provider: str) -> None:
    assert len((await _search(provider, "normal", max_results=1)).hits) <= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("time_range", get_args(TimeRange))
async def test_every_time_range_is_taken(provider: str, time_range: TimeRange) -> None:
    assert (await _search(provider, "normal", time_range=time_range)).error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_an_empty_answer_has_no_hits(provider: str) -> None:
    result = await _search(provider, "empty")
    assert (result.hits, result.error) == ([], None)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_failure_raises_a_provider_error(provider: str) -> None:
    with pytest.raises(ProviderError) as raised:
        await _search(provider, "error")
    assert raised.value.provider == provider
    assert raised.value.tag


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_an_error_inside_a_successful_answer_is_returned(provider: str) -> None:
    result = await _search(provider, "in_body_error")
    assert isinstance(result.error, SearchError)
    assert result.error.tag


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_an_unknown_option_is_refused(provider: str) -> None:
    with pytest.raises(UnsupportedParameterError):
        await _search(provider, "normal", not_an_option=1)


def test_the_shared_parameters_are_the_keywords_search_takes() -> None:
    parameters = inspect.signature(AnySearch.search).parameters.values()
    keywords = [parameter.name for parameter in parameters if parameter.kind is inspect.Parameter.KEYWORD_ONLY]
    assert keywords == list(SHARED_PARAMETERS)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_no_native_option_takes_a_shared_parameters_name(provider: str) -> None:
    names = {option.name for option in AnySearch.get_provider_metadata(provider).options}
    assert names.isdisjoint(SHARED_PARAMETERS)


@pytest.mark.asyncio
@pytest.mark.usefixtures("log_filter")
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("case", get_args(Case))
async def test_no_exception_repr_or_log_record_carries_the_query_or_the_key(
    provider: str, case: Case, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")
    scenario = _scenario(provider, case)
    texts: list[str] = []
    async with _provider(provider, scenario, api_key=SENTINEL_KEY) as engine:
        texts.append(repr(engine))
        try:
            await engine.search(SENTINEL_QUERY, **scenario.options)
        except Exception as exc:
            texts += _exception_texts(exc)
    texts += [record.getMessage() for record in caplog.records]
    assert [text for text in texts if SENTINEL_QUERY in text or SENTINEL_KEY in text] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", HTTP_PROVIDERS)
async def test_a_given_client_is_used_with_the_timeout_and_left_open(provider: str) -> None:
    scenario = _scenario(provider, "normal")
    handler = scenario.handler
    assert handler is not None
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        async with _provider(provider, scenario, client=client) as engine:
            await engine.search("conformance", **scenario.options)
        assert sent
        expected = {"connect": TIMEOUT, "read": TIMEOUT, "write": TIMEOUT, "pool": TIMEOUT}
        assert all(request.extensions["timeout"] == expected for request in sent)
        assert not client.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", HTTP_PROVIDERS)
async def test_a_redirect_is_not_followed_and_raises_a_provider_error(provider: str) -> None:
    scenario = _scenario(provider, "normal")
    sent: list[httpx.Request] = []

    def redirect(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        # A JSON object, which an adapter with an optional result list could read as an empty answer.
        return httpx.Response(302, headers={"Location": "https://elsewhere.example/"}, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(redirect), follow_redirects=True) as client:
        async with _provider(provider, scenario, client=client) as engine:
            with pytest.raises(ProviderError) as raised:
                await engine.search("conformance", **scenario.options)
    assert sent and all(request.url.host != "elsewhere.example" for request in sent)
    assert (raised.value.provider, raised.value.status, raised.value.tag) == (provider, 302, "http_error")
