from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from langchain_core.load import dumps
from langchain_core.tools import BaseTool, ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_otari import DEFAULT_BASE_URL, ChatOtari, OtariWebFetch, OtariWebSearch
from pydantic import SecretStr, ValidationError


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_API_KEY", "project-secret")
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.example/api/v1/")


@pytest.mark.parametrize(("tool_type", "field"), [(OtariWebSearch, "query"), (OtariWebFetch, "url")])
def test_tool_boundary(tool_type: type[BaseTool], field: str) -> None:
    tool = tool_type(user="trusted-id", end_user_budget_id="trusted-budget")
    with pytest.raises(ValueError, match="requires a user"):
        tool_type(end_user_budget_id="trusted-budget")
    for invalid in ("", " ", "id\r\nInjected: yes"):
        with pytest.raises(ValidationError):
            tool_type(user="trusted-id", end_user_budget_id=invalid)
    with pytest.raises(ValidationError):
        tool_type(user="a" * 257)
    with pytest.raises(ValidationError):
        tool_type(user="")
    schema = convert_to_openai_tool(tool)["function"]["parameters"]
    assert list(schema["properties"]) == [field]
    assert schema["required"] == [field]
    for serialized in (repr(tool), dumps(tool), tool.model_dump_json(), json.dumps(schema)):
        assert "trusted-budget" not in serialized
        assert "trusted-id" not in serialized
        assert "project-secret" not in serialized
        assert "gateway.example" not in serialized
    for extra in (
        "api_key",
        "base_url",
        "user",
        "end_user_budget_id",
        "Otari-End-User-Budget",
        "provider_options",
        "include_raw",
        "search_tool_name",
        "fetch_tool_name",
        "max_results",
        "max_chars",
        "search_domain_filter",
    ):
        with pytest.raises(ValidationError):
            tool.invoke({field: "https://example.com", extra: "override"})
    with pytest.raises(ValidationError):
        tool.invoke({field: ""})


@pytest.mark.parametrize("asynchronous", [False, True])
def test_tools_from_chat(monkeypatch: pytest.MonkeyPatch, asynchronous: bool) -> None:
    chat = ChatOtari(model="alias", api_key=SecretStr("chat-secret"), base_url="https://chat.example/v1")
    monkeypatch.setenv("OTARI_BASE_URL", "https://other.example/api/v1")
    monkeypatch.setenv("OTARI_API_KEY", "other-secret")
    search = OtariWebSearch.from_chat(chat, max_results=2, user="id")
    fetch = OtariWebFetch.from_chat(chat, max_chars=8, user="id")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer chat-secret"
        assert json.loads(request.content)["user"] == "id"
        if request.url.path.endswith("/search"):
            assert str(request.url) == "https://chat.example/v1/search"
            return httpx.Response(200, json={"results": []})
        assert str(request.url) == "https://chat.example/v1/fetch"
        return httpx.Response(200, json={"final_url": "https://example.com", "text": "page", "truncated": False})

    async def asend(client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        return respond(request)

    monkeypatch.setattr(httpx.Client, "send", lambda self, request: respond(request))
    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    for tool, value in [(search, "query"), (fetch, "https://example.com")]:
        assert "chat-secret" not in dumps(tool)
        if asynchronous:
            asyncio.run(tool.ainvoke(value))
        else:
            tool.invoke(value)
        with pytest.raises(ValueError, match="Configure the gateway"):
            type(tool).from_chat(chat, base_url="https://other.example")
    with pytest.raises(ValueError, match="resolved API root"):
        OtariWebSearch.from_chat(chat.model_copy(update={"openai_api_base": None}))


def test_gateway_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.example")
    monkeypatch.delenv("OTARI_BASE_URL")
    assert OtariWebSearch().base_url == DEFAULT_BASE_URL
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        OtariWebFetch(api_key="")
    monkeypatch.delenv("OTARI_API_KEY")
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        OtariWebSearch()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("user", "budget"), [(None, None), ("trusted-id", None), ("   ", None), ("trusted-id", "trusted-budget")]
)
def test_direct_calls(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool, user: str | None, budget: str | None
) -> None:
    identity = {"user": user} if user is not None else {}

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"] == httpx.Timeout(30).as_dict()
        assert request.headers.get("Otari-End-User-Budget") == budget
        assert request.method == "POST"
        if request.url.path.endswith("/search"):
            assert str(request.url) == "https://gateway.example/api/v1/search"
            assert request.headers["authorization"] == "Bearer project-secret"
            assert json.loads(request.content) == {"query": "otari", "max_results": 1, **identity}
            result = {"title": "Otari", "url": "https://otari.ai/", "snippet": "x" * 2000}
            return httpx.Response(200, json={"results": [result, result], "raw": {"secret": "private"}})
        assert str(request.url) == "https://custom.example/api/v1/fetch"
        assert request.headers["authorization"] == "Bearer explicit"
        assert json.loads(request.content) == {"url": "https://example.com", "max_chars": 4, **identity}
        return httpx.Response(
            200,
            json={
                "title": "Page",
                "final_url": "https://example.com/page",
                "text": "longer",
                "truncated": False,
                "raw": {"secret": "private"},
            },
        )

    async def async_send(client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        return respond(request)

    if asynchronous:
        monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    else:
        monkeypatch.setattr(httpx.Client, "send", lambda self, request: respond(request))

    search = OtariWebSearch(max_results=1, user=user, end_user_budget_id=budget)
    fetch = OtariWebFetch(
        api_key="explicit", base_url="https://custom.example/api/v1", max_chars=4, user=user, end_user_budget_id=budget
    )
    query = {"query": "otari"}
    page = {"url": "https://example.com"}
    results = asyncio.run(search.ainvoke(query)) if asynchronous else search.invoke(query)
    content = asyncio.run(fetch.ainvoke(page)) if asynchronous else fetch.invoke(page)
    assert results == "Otari\nhttps://otari.ai/\n" + "x" * 1000
    assert content == "Page\nhttps://example.com/page\nlong\n[truncated]"


@pytest.mark.parametrize("status", [200, 302, 403, 500])
def test_errors_hide_response(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    monkeypatch.setattr(httpx.Client, "send", lambda self, request: httpx.Response(status, json={"error": "private"}))
    with pytest.raises(ToolException) as exc:
        OtariWebSearch(handle_tool_error=False).invoke("query")
    assert OtariWebSearch().invoke("query") == str(exc.value)
    assert "private" not in str(exc.value)
    assert "project-secret" not in str(exc.value)
    if status != 200:
        assert str(status) in str(exc.value)


def test_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail(client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private")

    monkeypatch.setattr(httpx.AsyncClient, "send", fail)
    assert asyncio.run(OtariWebFetch().ainvoke("https://example.com")) == "Otari fetch request failed."


def test_empty_search_and_gateway_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx.Client, "send", lambda self, request: httpx.Response(200, json={"results": []}))
    assert OtariWebSearch().invoke("query") == "No results found."
    page = {"final_url": "https://example.com/", "text": "short", "truncated": True}
    monkeypatch.setattr(httpx.Client, "send", lambda self, request: httpx.Response(200, json=page))
    assert OtariWebFetch().invoke("https://example.com/").endswith("short\n[truncated]")


@pytest.mark.parametrize("limit", [0, 50001])
def test_output_limits(limit: int) -> None:
    with pytest.raises(ValidationError):
        OtariWebSearch(max_results=limit)
    with pytest.raises(ValidationError):
        OtariWebFetch(max_chars=limit)
