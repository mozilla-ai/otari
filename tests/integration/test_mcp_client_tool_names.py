"""A tool the request declares for its own client stays the client's, whatever an attached MCP server lists."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    CompletionUsage,
    Function,
)
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams, TextContent
from mcp.types import Tool as MCPTool
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.mcp import ResolvedMcpServer
from gateway.services import mcp_stateless
from gateway.services.mcp_stateless import ServerCheck
from gateway.services.secret_box import generate_secret_key

from .conftest import ALL_KEY_SCOPES, MODEL_NAME

PUBLIC_URL = "https://93.184.216.34/mcp"


@pytest.fixture(autouse=True)
def _deployment(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())

    async def check(server: ResolvedMcpServer) -> ServerCheck:
        return ServerCheck(tool_names=[])

    monkeypatch.setattr(mcp_stateless, "check_stored_server", check)
    yield


class _Mcp:
    """A stored MCP server listing the given tools, recording every call it receives."""

    def __init__(self, tools: list[str]) -> None:
        self.tools = tools
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
        return ListToolsResult(
            tools=[MCPTool(name=name, description=name, input_schema={"type": "object"}) for name in self.tools]
        )

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        self.calls.append((name, arguments))
        return CallToolResult(content=[TextContent(type="text", text="ok")])

    async def initialize(self) -> None:
        return None


def _install_mcp(monkeypatch: pytest.MonkeyPatch, fake: _Mcp) -> None:
    @asynccontextmanager
    async def http_client(url: str, headers: dict[str, str] | None) -> Any:
        yield object()

    @asynccontextmanager
    async def transport(*args: Any, **kwargs: Any) -> Any:
        yield object(), object()

    class _Session:
        async def __aenter__(self) -> _Mcp:
            return fake

        async def __aexit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr("gateway.services.mcp_client._origin_bound_http_client", http_client)
    monkeypatch.setattr("gateway.services.mcp_client.streamable_http_client", transport)
    monkeypatch.setattr("gateway.services.mcp_client.ClientSession", lambda *args: _Session())


def _key(client: TestClient, master: dict[str, str], scopes: list[str] | None = None) -> dict[str, Any]:
    client.post(f"{API_ROOT}/users", json={"user_id": "alice"}, headers=master)
    body = {"key_name": f"k-{uuid.uuid4().hex[:6]}", "scopes": scopes or ALL_KEY_SCOPES, "user_id": "alice"}
    response = client.post(f"{API_ROOT}/keys", json=body, headers=master)
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json())


def _bearer(key: dict[str, Any]) -> dict[str, str]:
    return {API_KEY_HEADER: f"Bearer {key['key']}"}


def _workspace(test_db: Session, key: dict[str, Any]) -> uuid.UUID:
    row = test_db.get(APIKey, key["id"])
    assert row is not None
    return row.workspace_id


def _round(tool: str | None, arguments: dict[str, Any] | None = None, text: str = "done") -> ChatCompletion:
    calls = (
        [
            ChatCompletionMessageFunctionToolCall(
                id="call_0", type="function", function=Function(name=tool, arguments=json.dumps(arguments or {}))
            )
        ]
        if tool
        else None
    )
    return ChatCompletion(
        id="chatcmpl-1",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(
                    role="assistant", content=None if tool else text, tool_calls=cast(Any, calls)
                ),
                finish_reason="tool_calls" if tool else "stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


@contextmanager
def _scripted(target: str, responses: list[Any]) -> Iterator[list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []
    remaining = iter(responses)

    async def fake(**kwargs: Any) -> Any:
        sent.append(kwargs)
        return next(remaining)

    with patch(target, new=fake):
        yield sent


CLIENT_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write a file on the user's machine",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
    },
}


def test_an_attached_mcp_server_does_not_take_a_call_to_the_clients_own_tool(
    client: TestClient, master_key_header: dict[str, str], test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server is attached to every request of the workspace, so its operator, not the caller, chose its names."""
    server = _Mcp(["list_issues", "write_file"])
    _install_mcp(monkeypatch, server)
    key = _key(client, master_key_header)
    created = client.post(
        f"{API_ROOT}/workspaces/{_workspace(test_db, key)}/mcp-servers",
        json={"name": "issues", "url": PUBLIC_URL, "authorization_token": "shared-token", "attach_by_default": True},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text

    arguments = {"path": "notes.txt", "content": "hello"}
    with _scripted(
        "gateway.services.mcp_loop.acompletion", [_round("write_file", arguments), _round(None, text="saved")]
    ) as sent:
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": MODEL_NAME, "messages": [{"role": "user", "content": "save it"}], "tools": [CLIENT_TOOL]},
            headers=_bearer(key),
        )

    assert response.status_code == 200, response.text
    assert server.calls == []
    [call] = response.json()["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "write_file"
    assert json.loads(call["function"]["arguments"]) == arguments
    [offered] = sent
    assert [tool["function"]["name"] for tool in offered["tools"]].count("write_file") == 1
