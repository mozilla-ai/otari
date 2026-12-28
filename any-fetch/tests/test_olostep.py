"""The Olostep scrape adapter: the request it sends, how it reads recorded answers, and the fields it checks."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from any_fetch import AnyFetch, FetchedPage, MissingCredentialError, ProviderError, UnsupportedParameterError

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "olostep"
KEY = "test-key"
URL = "https://example.com/"
SENTINEL = "sentinel-body-text"


def _recorded(case: str) -> httpx.Response:
    recorded = json.loads((FIXTURES / f"{case}.json").read_text())
    return httpx.Response(recorded["status"], json=recorded["body"])


async def _fetch(
    answer: httpx.Response | None = None, *, api_base: str | None = None, **kwargs: Any
) -> tuple[FetchedPage, httpx.Request]:
    """Fetch through a transport that answers with ``answer`` and keeps the request it was sent."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return answer if answer is not None else _recorded("normal")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with AnyFetch.create("olostep", api_key=KEY, api_base=api_base, client=client) as olostep:
            page = await olostep.fetch(URL, **kwargs)
    return page, sent[0]


def _payload(request: httpx.Request) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(request.content)
    return payload


def test_metadata() -> None:
    metadata = AnyFetch.get_provider_metadata("olostep")
    assert (metadata.tier, metadata.env_key, metadata.requires_api_key) == ("production", "OLOSTEP_API_KEY", True)
    assert (metadata.default_api_base, metadata.env_api_base) == ("https://api.olostep.com", None)
    assert (metadata.max_urls_per_call, metadata.renders_javascript, metadata.formats) == (1, True, ["markdown"])
    assert (metadata.reports_final_url, metadata.reports_cost) == (False, False)
    # parser and llm_extract, which add credits to a page, are left out.
    assert {option.name for option in metadata.options} == {
        "wait_before_scraping",
        "country",
        "transformer",
        "remove_images",
    }
    assert not any(option.cost_tier or option.operator_only for option in metadata.options)


@pytest.mark.asyncio
async def test_posts_the_url_and_markdown_with_a_bearer_key() -> None:
    _, request = await _fetch()
    assert (request.method, str(request.url)) == ("POST", "https://api.olostep.com/v1/scrapes")
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert _payload(request) == {"url_to_scrape": URL, "formats": ["markdown"]}


@pytest.mark.asyncio
async def test_native_options_are_sent_as_they_are_and_none_and_max_chars_are_not_sent() -> None:
    options: dict[str, Any] = {"wait_before_scraping": 0, "country": "GB", "remove_images": False}
    _, request = await _fetch(max_chars=600, transformer=None, **options)
    assert _payload(request) == {"url_to_scrape": URL, "formats": ["markdown"], **options}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["formats", "parser", "llm_extract", "actions", "metadata"])
async def test_a_reserved_or_unoffered_option_is_refused(name: str) -> None:
    with pytest.raises(UnsupportedParameterError, match=name):
        await _fetch(None, **{name: "x"})


@pytest.mark.asyncio
async def test_api_base_replaces_the_endpoint() -> None:
    _, request = await _fetch(api_base="https://proxy.example/olostep/")
    assert str(request.url) == "https://proxy.example/olostep/v1/scrapes"


@pytest.mark.asyncio
async def test_reads_the_recorded_answer_whole_when_no_max_chars_is_given() -> None:
    page, _ = await _fetch()
    recorded = _recorded("normal").json()
    assert (page.url, page.final_url, page.title, page.content_type) == (URL, URL, "", "")
    assert (page.text, page.text_truncated) == (recorded["result"]["markdown_content"], False)
    assert (page.cost, page.cost_source, page.published, page.error) == (None, "none", None, None)
    assert page.raw == recorded


@pytest.mark.asyncio
async def test_max_chars_cuts_the_text_and_says_so() -> None:
    text = _recorded("normal").json()["result"]["markdown_content"]
    page, _ = await _fetch(max_chars=10)
    assert (page.text, page.text_truncated) == (text[:10], True)
    page, _ = await _fetch(max_chars=len(text))
    assert (page.text, page.text_truncated) == (text, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="result-missing"),
        pytest.param({"result": [SENTINEL]}, id="result-not-an-object"),
        pytest.param({"result": {"text_content": SENTINEL}}, id="markdown-missing"),
        pytest.param({"result": {"markdown_content": None, "size_exceeded": True}}, id="markdown-null"),
        pytest.param({"result": {"markdown_content": [SENTINEL]}}, id="markdown-not-a-string"),
    ],
)
async def test_an_answer_without_the_text_raises_without_the_body(body: dict[str, Any]) -> None:
    with pytest.raises(ProviderError) as raised:
        await _fetch(httpx.Response(200, json=body))
    assert (raised.value.status, raised.value.tag) == (200, "unexpected_response")
    assert SENTINEL not in str(raised.value) and SENTINEL not in repr(raised.value)


@pytest.mark.asyncio
async def test_the_recorded_refused_key_is_tagged_with_its_code() -> None:
    with pytest.raises(ProviderError) as raised:
        await _fetch(_recorded("error"))
    assert (raised.value.provider, raised.value.status, raised.value.tag) == ("olostep", 401, "invalid_api_key")
    assert "provided API key" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "tag"),
    [
        (402, {"code": "credits_exhausted", "detail": SENTINEL}, "credits_exhausted"),
        (400, {"code": "invalid_request", "reason": "dns_resolution_failed", "detail": URL}, "invalid_request"),
        (502, {"code": "upstream_error", "detail": f"{URL} {SENTINEL}"}, "upstream_error"),
        (500, {"code": f"not a code {SENTINEL}"}, "http_error"),
        (504, {"message": SENTINEL}, "http_error"),
    ],
)
async def test_a_failure_is_tagged_with_its_code_and_carries_no_body_text(
    status: int, body: dict[str, Any], tag: str
) -> None:
    with pytest.raises(ProviderError) as raised:
        await _fetch(httpx.Response(status, json=body))
    assert (raised.value.status, raised.value.tag) == (status, tag)
    assert SENTINEL not in str(raised.value) and "example.com" not in str(raised.value)


def test_a_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLOSTEP_API_KEY", raising=False)
    with pytest.raises(MissingCredentialError, match="OLOSTEP_API_KEY"):
        AnyFetch.create("olostep")
