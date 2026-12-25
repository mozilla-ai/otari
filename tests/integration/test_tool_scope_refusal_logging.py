"""A request refused for a tool its key holds no scope for leaves a row in Activity.

The refusal is raised before the workspace is resolved, so these tests also pin that the row
lands in the key's own workspace. A key and scope get one row a minute, so a client looping on the
403 cannot fill the usage table, and the refusal spends none of its owner's rate-limit quota.
"""

from collections.abc import Generator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.core.error_codes import ERROR_CODE_HEADER, KEY_SCOPE_MISSING
from gateway.models.api_keys import APIKey
from gateway.models.usage import UsageLog

from .test_rate_limiting import _make_rate_limit_client

_RPM = 3
_MODEL = "openai:gpt-4o"
_MCP_URL = "https://mcp.example.com/mcp"

# Per route, the body that declares each tool. Chat and Responses name tools in ``tools``;
# Messages names an MCP server in ``mcp_servers`` and a built-in tool by its versioned type.
_ROUTES: dict[str, dict[str, dict[str, Any]]] = {
    "/chat/completions": {
        "web_search": {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "web_search"}]},
        "mcp": {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "mcp", "server_label": "x", "server_url": _MCP_URL}],
        },
        "file_search": {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "otari_file_search", "vector_store_ids": ["vs_1"]}],
        },
    },
    "/responses": {
        "web_search": {"input": "hi", "tools": [{"type": "web_search"}]},
        "mcp": {"input": "hi", "tools": [{"type": "mcp", "server_label": "x", "server_url": _MCP_URL}]},
        "file_search": {"input": "hi", "tools": [{"type": "otari_file_search", "vector_store_ids": ["vs_1"]}]},
    },
    "/messages": {
        "web_search": {
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        },
        "mcp": {
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "mcp_servers": [{"type": "url", "url": _MCP_URL, "name": "x"}],
        },
        "file_search": {
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "otari_file_search", "name": "file_search", "vector_store_ids": ["vs_1"]}],
        },
    },
}
_SCOPE_OF = {"web_search": "web:search", "mcp": "mcp:execute", "file_search": "vector-stores:read"}
_WHAT = {"web_search": "the web_search tool", "mcp": "calling MCP tools", "file_search": "the otari_file_search tool"}
_CASES = [(route, tool) for route, tools in _ROUTES.items() for tool in tools]
_ROUTES["/chat/completions"]["plain"] = {"messages": [{"role": "user", "content": "hi"}]}


def _completion() -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-1",
        object="chat.completion",
        created=0,
        model="gpt-4o",
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="ok"), finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _make_key(client: TestClient, master_key_header: dict[str, str], name: str, scopes: list[str]) -> dict[str, str]:
    created = client.post(f"{API_ROOT}/keys", json={"key_name": name, "scopes": scopes}, headers=master_key_header)
    assert created.status_code == 200, created.text
    return {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def _post(client: TestClient, headers: dict[str, str], route: str, tool: str) -> Any:
    return client.post(f"{API_ROOT}{route}", json={"model": _MODEL, **_ROUTES[route][tool]}, headers=headers)


def _errors(client: TestClient, master_key_header: dict[str, str]) -> list[dict[str, Any]]:
    rows = client.get(f"{API_ROOT}/usage", params={"status": "error"}, headers=master_key_header).json()
    return [dict(row) for row in rows]


@pytest.mark.parametrize(("route", "tool"), _CASES)
def test_a_tool_refused_for_a_missing_scope_is_recorded(
    client: TestClient,
    master_key_header: dict[str, str],
    test_db: Session,
    route: str,
    tool: str,
) -> None:
    headers = _make_key(client, master_key_header, "narrow", ["inference:run"])

    response = _post(client, headers, route, tool)

    assert response.status_code == 403, response.text
    assert f"'{_SCOPE_OF[tool]}'" in response.text
    assert response.headers[ERROR_CODE_HEADER] == KEY_SCOPE_MISSING

    rows = _errors(client, master_key_header)
    assert len(rows) == 1, rows
    row = rows[0]
    assert row["endpoint"] == f"/v1{route}"
    assert row["cost"] is None
    assert row["counts_toward_budget"] is True
    assert row["error_code"] == KEY_SCOPE_MISSING
    assert row["error_message"] == f"This API key lacks the '{_SCOPE_OF[tool]}' scope, which {_WHAT[tool]} requires."
    assert row["error_message"] in response.text
    assert row["model"] == _MODEL

    key = test_db.query(APIKey).filter(APIKey.key_name == "narrow").one()
    assert row["api_key_id"] == key.id
    assert row["user_id"] == key.user_id
    assert test_db.query(UsageLog).filter(UsageLog.id == row["id"]).one().workspace_id == key.workspace_id


@pytest.fixture
def rate_limited_client(postgres_url: str) -> Generator[TestClient]:
    yield from _make_rate_limit_client(postgres_url, rate_limit_rpm=_RPM)


def test_a_looping_key_writes_one_row_and_spends_none_of_its_owners_quota(
    rate_limited_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """A refusal used no quota before it was recorded, so recording it must not use any either."""
    client = rate_limited_client
    headers = _make_key(client, master_key_header, "looping", ["inference:run"])

    attempts = _RPM * 3
    statuses = [_post(client, headers, "/chat/completions", "web_search").status_code for _ in range(attempts)]

    assert statuses == [403] * attempts
    assert len(_errors(client, master_key_header)) == 1
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion())):
        plain = [_post(client, headers, "/chat/completions", "plain").status_code for _ in range(_RPM)]
    assert plain == [200] * _RPM


def test_a_looping_key_writes_one_row_without_any_rate_limit(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    headers = _make_key(client, master_key_header, "looping", ["inference:run"])

    statuses = [_post(client, headers, "/chat/completions", "web_search").status_code for _ in range(5)]

    assert statuses == [403] * 5
    assert len(_errors(client, master_key_header)) == 1


def test_each_scope_a_key_lacks_gets_its_own_row(client: TestClient, master_key_header: dict[str, str]) -> None:
    headers = _make_key(client, master_key_header, "narrow", ["inference:run"])

    for tool in ("web_search", "mcp", "web_search", "mcp"):
        assert _post(client, headers, "/chat/completions", tool).status_code == 403

    assert sorted(row["error_message"] for row in _errors(client, master_key_header)) == sorted(
        f"This API key lacks the '{_SCOPE_OF[tool]}' scope, which {_WHAT[tool]} requires."
        for tool in ("web_search", "mcp")
    )


def test_a_key_without_a_user_is_recorded_without_one(
    client: TestClient, master_key_header: dict[str, str], test_db: Session
) -> None:
    headers = _make_key(client, master_key_header, "userless", ["inference:run"])
    key = test_db.query(APIKey).filter(APIKey.key_name == "userless").one()
    test_db.query(APIKey).filter(APIKey.id == key.id).update({"user_id": None})
    test_db.commit()

    response = _post(client, headers, "/chat/completions", "web_search")

    assert response.status_code == 403, response.text
    rows = _errors(client, master_key_header)
    assert len(rows) == 1, rows
    assert rows[0]["user_id"] is None
    assert rows[0]["api_key_id"] == key.id
    assert test_db.query(UsageLog).filter(UsageLog.id == rows[0]["id"]).one().workspace_id == key.workspace_id
