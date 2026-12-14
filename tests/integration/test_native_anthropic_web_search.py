"""Client-declared Anthropic search reaches the SDK through Chat and bridged Responses."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import Mock, patch

import pytest
from anthropic.resources.messages import AsyncMessages
from anthropic.types import Message, RawMessageStreamEvent
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from gateway.core.config import API_ROOT, GatewayConfig

from .conftest import declared_test_providers

_MODEL = "claude-haiku-4-5"
_SEARCH = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 2,
    "allowed_domains": ["example.com"],
    "user_location": {"type": "approximate", "country": "US"},
    "cache_control": {"type": "ephemeral"},
}
_FUNCTION = {
    "type": "function",
    "function": {"name": "lookup", "description": "Look up a record", "parameters": {"type": "object"}},
}


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    return GatewayConfig(
        database_url=postgres_url,
        providers=declared_test_providers(),
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        search_tools={"fake-search": {"provider": "fake"}},
        web_search_default_tool="fake-search",
        web_search_intercept=False,
    )


def _reply() -> Message:
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": _MODEL,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 1},
        }
    )


async def _events() -> AsyncIterator[RawMessageStreamEvent]:
    adapter = TypeAdapter(RawMessageStreamEvent)
    for event in [
        {"type": "message_start", "message": {**_reply().model_dump(), "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]:
        yield adapter.validate_python(event)


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("executor", [None, "auto", "provider"])
def test_native_search_declaration_reaches_anthropic_without_opening_gateway_search(
    client: TestClient,
    api_key_header: dict[str, str],
    endpoint: str,
    stream: bool,
    mixed: bool,
    executor: str | None,
) -> None:
    calls: list[dict[str, Any]] = []

    async def create(_self: Any, **kwargs: Any) -> Message:
        calls.append(kwargs)
        return _reply()

    @asynccontextmanager
    async def stream_messages(_self: Any, **kwargs: Any) -> AsyncIterator[AsyncIterator[RawMessageStreamEvent]]:
        calls.append(kwargs)
        yield _events()

    body: dict[str, Any] = {
        "model": f"anthropic:{_MODEL}",
        "tools": [_SEARCH, _FUNCTION] if mixed else [_SEARCH],
        "tool_choice": "auto",
        "stream": stream,
        "max_tokens": 64,
    }
    if endpoint == "responses":
        body["input"] = "Search the web"
        body["max_output_tokens"] = body.pop("max_tokens")
    else:
        body["messages"] = [{"role": "user", "content": "Search the web"}]
    headers = {**api_key_header, **({"Otari-Web-Search": executor} if executor else {})}
    gateway_search = Mock(side_effect=AssertionError("native search must not open a gateway backend"))
    with (
        patch.object(AsyncMessages, "create", new=create),
        patch.object(AsyncMessages, "stream", new=stream_messages),
        patch("gateway.api.routes._pipeline.build_web_search_backends", new=gateway_search),
    ):
        response = client.post(f"{API_ROOT}/{endpoint}", json=body, headers=headers)

    assert response.status_code == 200, response.text
    assert '"ok"' in response.text
    if stream:
        assert ("response.completed" if endpoint == "responses" else "data: [DONE]") in response.text
    assert len(calls) == 1
    assert calls[0]["model"] == _MODEL
    assert calls[0]["tools"][0] == _SEARCH
    assert calls[0]["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": False}
    if mixed:
        assert calls[0]["tools"][1] == {
            "name": "lookup",
            "description": "Look up a record",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        }
    else:
        assert len(calls[0]["tools"]) == 1
    gateway_search.assert_not_called()
