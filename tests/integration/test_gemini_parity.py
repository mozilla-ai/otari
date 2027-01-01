"""Gemini on the request path: native code execution, native tools, attachments past the inline limit and caching.

The pure logic is covered by ``tests/unit/test_code_executor.py`` and
``tests/unit/test_content_normalizer.py``. These pin what reaches the provider
call through the chat and messages routes.
"""

from __future__ import annotations

import base64
from collections.abc import Generator
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    Choice,
    CompletionUsage,
    PromptTokensDetails,
)
from any_llm.types.messages import MessageResponse, MessageUsage, TextBlock
from fastapi.testclient import TestClient
from openai.types.responses import Response, ResponseUsage
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.services.files import FileService

from .conftest import build_test_client

_GEMINI = "gemini:gemini-2.5-flash"
_SANDBOX_URL = "http://127.0.0.1:9999/sandbox"
_DATED = {"type": "code_execution_20250825", "name": "code_execution"}
_BARE = {"type": "code_execution"}
_NATIVE: dict[str, Any] = {"code_execution": {}}
_URI = "https://generativelanguage.googleapis.com/v1beta/files/abc"


def _chat_response() -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=0,
        model="gemini-2.5-flash",
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="ok"), finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )


def _messages_response() -> MessageResponse:
    return MessageResponse(
        id="msg_test",
        type="message",
        role="assistant",
        model="gemini-2.5-flash",
        content=[TextBlock(type="text", text="ok", citations=None)],
        stop_reason=cast(Any, "end_turn"),
        stop_sequence=None,
        usage=MessageUsage(input_tokens=5, output_tokens=2),
    )


def _fake_sandbox(**_: Any) -> Any:
    backend = AsyncMock()
    backend.purpose_hints = lambda: []
    backend.openai_tools = [{"type": "function", "function": {"name": "sandbox_probe", "parameters": {}}}]
    return AsyncMock(__aenter__=AsyncMock(return_value=backend), __aexit__=AsyncMock(return_value=None))


def _post_chat(client: TestClient, headers: dict[str, str], body: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    seen: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        seen.update(kwargs)
        return _chat_response()

    with (
        patch("gateway.api.routes.chat.acompletion", new=fake_acompletion),
        patch("gateway.api.routes._pipeline.SandboxBackend", new=_fake_sandbox),
    ):
        response = client.post(f"{API_ROOT}/chat/completions", json=body, headers=headers)
    return response, seen


def _post_messages(client: TestClient, headers: dict[str, str], body: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    seen: dict[str, Any] = {}

    async def fake_amessages(**kwargs: Any) -> MessageResponse:
        seen.update(kwargs)
        return _messages_response()

    with (
        patch("gateway.api.routes.messages.amessages", new=fake_amessages),
        patch("gateway.api.routes._pipeline.SandboxBackend", new=_fake_sandbox),
    ):
        response = client.post(f"{API_ROOT}/messages", json=body, headers=headers)
    return response, seen


def _chat_body(*tools: dict[str, Any], content: Any = "compute") -> dict[str, Any]:
    body: dict[str, Any] = {"model": _GEMINI, "messages": [{"role": "user", "content": content}]}
    if tools:
        body["tools"] = list(tools)
    return body


def _messages_body(*tools: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": _GEMINI,
        "messages": [{"role": "user", "content": "compute"}],
        "max_tokens": 100,
        "tools": list(tools),
    }


@pytest.mark.parametrize("sandbox", [True, False])
@pytest.mark.parametrize("declared", [_BARE, _NATIVE])
def test_gemini_runs_code_itself_on_chat(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    sandbox: bool,
    declared: dict[str, Any],
) -> None:
    if sandbox:
        monkeypatch.setenv("OTARI_SANDBOX_URL", _SANDBOX_URL)
    else:
        monkeypatch.delenv("OTARI_SANDBOX_URL", raising=False)

    response, seen = _post_chat(client, api_key_header, _chat_body(declared))

    assert response.status_code == 200, response.text
    assert seen["tools"] == [_NATIVE]


def test_gemini_runs_anthropics_dated_keyword_itself_on_messages(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTARI_SANDBOX_URL", _SANDBOX_URL)

    response, seen = _post_messages(client, api_key_header, _messages_body(_DATED))

    assert response.status_code == 200, response.text
    assert seen["tools"] == [_NATIVE]


def test_geminis_own_declaration_runs_on_the_sandbox_when_the_request_asks_for_otari(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gemini's spelling carries no ``type``, and is still decided by the executor rather than forwarded."""
    monkeypatch.setenv("OTARI_SANDBOX_URL", _SANDBOX_URL)
    headers = {**api_key_header, "Otari-Code-Execution": "otari"}
    seen: list[dict[str, Any]] = []

    async def fake_loop_acompletion(**kwargs: Any) -> ChatCompletion:
        seen.append(kwargs)
        return _chat_response()

    with patch("gateway.services.mcp_loop.acompletion", new=fake_loop_acompletion):
        response, direct = _post_chat(client, headers, _chat_body(_NATIVE))

    assert response.status_code == 200, response.text
    assert seen and not direct
    assert "sandbox_probe" in [tool.get("function", {}).get("name") for tool in seen[0]["tools"]]
    for kwargs in seen:
        assert _NATIVE not in kwargs["tools"]
        assert _BARE not in kwargs["tools"]


def test_a_gemini_native_tool_reaches_the_provider_untouched_on_messages(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    function = {"name": "lookup", "description": "", "input_schema": {"type": "object", "properties": {}}}

    response, seen = _post_messages(client, api_key_header, _messages_body({"google_search": {}}, function))

    assert response.status_code == 200, response.text
    assert seen["tools"] == [{"google_search": {}}, function]


@pytest.fixture
def small_inline_client(test_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    # A config of its own, with the key declared at construction: a copy's providers do not survive the boot,
    # so the key would come from the environment, which CI sets to a real one.
    config = GatewayConfig(
        database_url=test_config.database_url,
        master_key=test_config.master_key,
        auto_migrate=False,
        require_pricing=False,
        providers={"gemini": {"api_key": "g-key"}},
        files_gemini_inline_max_bytes=100,
    )
    yield from build_test_client(config)


def _key_header(client: TestClient, test_config: GatewayConfig) -> dict[str, str]:
    created = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "gemini-inline"},
        headers={API_KEY_HEADER: f"Bearer {test_config.master_key}"},
    )
    assert created.status_code in (200, 201), created.text
    return {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def _pdf_part(size: int) -> dict[str, Any]:
    data = base64.b64encode(b"x" * size).decode("ascii")
    return {"type": "file", "file": {"file_data": f"data:application/pdf;base64,{data}", "filename": "big.pdf"}}


def test_an_attachment_past_geminis_inline_limit_reaches_it_by_uri(
    small_inline_client: TestClient, test_config: GatewayConfig
) -> None:
    headers = _key_header(small_inline_client, test_config)
    upload = AsyncMock(return_value=_URI)

    with patch.object(FileService, "attachment_uri", new=upload):
        response, seen = _post_chat(small_inline_client, headers, _chat_body(content=[_pdf_part(500)]))

    assert response.status_code == 200, response.text
    assert seen["messages"][0]["content"] == [{"type": "file", "file": {"file_data": _URI, "filename": "big.pdf"}}]
    assert upload.await_args is not None
    assert upload.await_args.kwargs["filename"] == "big.pdf"
    assert upload.await_args.kwargs["credential"].api_key == "g-key"


def test_an_attachment_that_cannot_be_moved_is_refused_before_the_provider(
    small_inline_client: TestClient, test_config: GatewayConfig
) -> None:
    headers = _key_header(small_inline_client, test_config)

    with patch.object(FileService, "attachment_uri", new=AsyncMock(side_effect=RuntimeError("refused"))):
        response, seen = _post_chat(small_inline_client, headers, _chat_body(content=[_pdf_part(500)]))

    assert response.status_code == 400, response.text
    assert "inline" in response.text
    assert seen == {}


def test_an_attachment_that_cannot_be_moved_is_refused_on_messages_too(
    small_inline_client: TestClient, test_config: GatewayConfig
) -> None:
    headers = _key_header(small_inline_client, test_config)
    body = {
        "model": _GEMINI,
        "max_tokens": 100,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": base64.b64encode(b"x" * 500).decode("ascii"),
                        },
                    }
                ],
            }
        ],
    }

    with patch.object(FileService, "attachment_uri", new=AsyncMock(side_effect=RuntimeError("refused"))):
        response, seen = _post_messages(small_inline_client, headers, body)

    assert response.status_code == 400, response.text
    assert "inline" in response.text
    assert seen == {}


def test_gemini_is_served_on_responses(client: TestClient, api_key_header: dict[str, str]) -> None:
    """any-llm serves Gemini's Responses API through Interactions, so the route does not refuse it."""
    seen: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        seen.update(kwargs)
        return Response(
            id="resp_test",
            created_at=0.0,
            model="gemini-2.5-flash",
            object="response",
            status=cast(Any, "completed"),
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            usage=ResponseUsage(
                input_tokens=5,
                input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
                output_tokens=2,
                output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
                total_tokens=7,
            ),
        )

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        response = client.post(f"{API_ROOT}/responses", json={"model": _GEMINI, "input": "hi"}, headers=api_key_header)

    assert response.status_code == 200, response.text
    assert str(seen.get("provider") or seen.get("model", "")).startswith("gemini")


def test_a_cache_write_on_chat_is_billed_at_the_write_price(
    client: TestClient, api_key_header: dict[str, str], master_key_header: dict[str, str]
) -> None:
    """Gemini's context caches (and Anthropic) report the write on ``prompt_tokens_details``."""
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "gemini:gemini-cache-write",
            "input_price_per_million": 1.0,
            "output_price_per_million": 0.0,
            "cache_read_price_per_million": 0.25,
            "cache_write_price_per_million": 2.0,
            "effective_at": "2020-01-01T00:00:00Z",
        },
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text
    completion = _chat_response()
    completion.usage = CompletionUsage(
        prompt_tokens=3_000_000,
        completion_tokens=0,
        total_tokens=3_000_000,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=0, cache_write_tokens=1_000_000),
    )

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=completion)):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "gemini:gemini-cache-write", "messages": [{"role": "user", "content": "hi"}]},
            headers=api_key_header,
        )
    assert response.status_code == 200, response.text

    logs = client.get(
        f"{API_ROOT}/usage", params={"endpoint": "/v1/chat/completions"}, headers=master_key_header
    ).json()
    # Two million fresh input tokens at 1.0 and one million written at 2.0.
    assert logs[0]["cost"] == pytest.approx(4.0)
