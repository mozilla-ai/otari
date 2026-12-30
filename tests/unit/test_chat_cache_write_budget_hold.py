"""Chat Completions must hold a requested cache write at the write rate, as Messages already does."""

from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from fastapi.testclient import TestClient

from gateway.api.deps import reset_config
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.database import reset_db
from gateway.core.error_codes import BUDGET_EXCEEDED, ERROR_CODE_HEADER
from gateway.main import create_app
from gateway.models.pricing import ModelPricing
from gateway.services._tool_loop import prompt_chars
from gateway.services.budgets._reservations import estimate_cost

MASTER = "sk-test-master"
MODEL = "anthropic:claude-hold-test"
PROMPT = "cache me " * 200
INPUT_RATE = 3.0
OUTPUT_RATE = 15.0
WRITE_RATE = 3.75


@pytest.fixture(autouse=True)
def _reset_app_globals() -> Iterator[None]:
    yield
    reset_config()
    reset_db()


def _client(tmp_path: Path) -> TestClient:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'chat-cache-hold.db'}",
        master_key=MASTER,
        providers={"anthropic": {"api_key": "sk-test-provider"}},
        require_pricing=True,
        bootstrap_api_key=False,
        model_discovery=False,
    )
    return TestClient(create_app(config))


def _pricing() -> ModelPricing:
    return ModelPricing(
        model_key=MODEL,
        input_price_per_million=INPUT_RATE,
        output_price_per_million=OUTPUT_RATE,
        cache_write_price_per_million=WRITE_RATE,
    )


def _cached_messages(ttl: str | None) -> list[dict[str, Any]]:
    control: dict[str, str] = {"type": "ephemeral"}
    if ttl is not None:
        control["ttl"] = ttl
    return [{"role": "user", "content": [{"type": "text", "text": PROMPT, "cache_control": control}]}]


def _message_level_cached_messages(ttl: str | None) -> list[dict[str, Any]]:
    control: dict[str, str] = {"type": "ephemeral"}
    if ttl is not None:
        control["ttl"] = ttl
    return [{"role": "user", "content": PROMPT, "cache_control": control}]


def _plain_messages() -> list[dict[str, Any]]:
    return [{"role": "user", "content": PROMPT}]


def _hold(
    messages: list[dict[str, Any]],
    ttl: Literal["5m", "1h"] | None,
    tools: list[dict[str, Any]] | None = None,
) -> Decimal:
    chars = prompt_chars(messages)
    if tools is not None:
        chars += len(str(tools))
    return estimate_cost(
        _pricing(),
        prompt_chars=chars,
        max_output_tokens=1,
        default_output_tokens=1024,
        cache_write_ttl=ttl,
    )


def _budget_between(low: Decimal, high: Decimal) -> Decimal:
    return (low + high) / 2


def _setup(client: TestClient, budget: Decimal, user_id: str) -> dict[str, str]:
    master = {API_KEY_HEADER: f"Bearer {MASTER}"}
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": MODEL,
            "input_price_per_million": INPUT_RATE,
            "output_price_per_million": OUTPUT_RATE,
            "cache_write_price_per_million": WRITE_RATE,
        },
        headers=master,
    )
    assert priced.status_code == 200, priced.text
    created = client.post(f"{API_ROOT}/budgets", json={"max_budget": float(budget)}, headers=master)
    assert created.status_code == 200, created.text
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": user_id, "budget_id": created.json()["budget_id"]},
        headers=master,
    )
    assert user.status_code == 200, user.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": user_id, "user_id": user_id}, headers=master)
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _completion() -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-hold",
        object="chat.completion",
        created=0,
        model="claude-hold-test",
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="x"), finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11),
    )


def _schema_tools(default: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "set_mode",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "object",
                            "default": default,
                        }
                    },
                },
            },
        }
    ]


def _post_chat(
    client: TestClient,
    headers: dict[str, str],
    messages: list[dict[str, Any]],
    *,
    stream: bool = False,
    tools: list[dict[str, Any]] | None = None,
) -> Any:
    payload: dict[str, Any] = {"model": MODEL, "messages": messages, "max_tokens": 1, "stream": stream}
    if tools is not None:
        payload["tools"] = tools
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(return_value=_completion())):
        return client.post(
            f"{API_ROOT}/chat/completions",
            json=payload,
            headers=headers,
        )


@pytest.mark.parametrize("ttl", [None, "1h"])
def test_chat_refuses_a_cache_write_the_write_rate_hold_cannot_cover(tmp_path: Path, ttl: str | None) -> None:
    messages = _cached_messages(ttl)
    write_ttl: Literal["5m", "1h"] = "1h" if ttl == "1h" else "5m"
    budget = _budget_between(_hold(messages, None), _hold(messages, write_ttl))
    with _client(tmp_path) as client:
        headers = _setup(client, budget, "chat-hold-user")
        response = _post_chat(client, headers, messages)

    assert response.status_code == 403, response.text
    assert response.headers[ERROR_CODE_HEADER] == BUDGET_EXCEEDED


def test_chat_stream_refuses_a_cache_write_the_write_rate_hold_cannot_cover(tmp_path: Path) -> None:
    messages = _cached_messages(None)
    budget = _budget_between(_hold(messages, None), _hold(messages, "5m"))
    with _client(tmp_path) as client:
        headers = _setup(client, budget, "chat-stream-hold-user")
        response = _post_chat(client, headers, messages, stream=True)

    assert response.status_code == 403, response.text
    assert response.headers[ERROR_CODE_HEADER] == BUDGET_EXCEEDED


def test_chat_without_cache_control_still_fits_the_input_rate_hold(tmp_path: Path) -> None:
    messages = _plain_messages()
    cached = _cached_messages(None)
    budget = _budget_between(_hold(cached, None), _hold(cached, "5m"))
    with _client(tmp_path) as client:
        headers = _setup(client, budget, "chat-plain-user")
        response = _post_chat(client, headers, messages)

    assert response.status_code == 200, response.text


def test_chat_refuses_message_level_cache_control_the_write_rate_hold_cannot_cover(tmp_path: Path) -> None:
    messages = _message_level_cached_messages(None)
    budget = _budget_between(_hold(messages, None), _hold(messages, "5m"))
    with _client(tmp_path) as client:
        headers = _setup(client, budget, "chat-message-hold-user")
        response = _post_chat(client, headers, messages)

    assert response.status_code == 403, response.text
    assert response.headers[ERROR_CODE_HEADER] == BUDGET_EXCEEDED


def test_chat_admits_a_cache_write_the_write_rate_hold_covers(tmp_path: Path) -> None:
    messages = _cached_messages(None)
    budget = _hold(messages, "5m")
    with _client(tmp_path) as client:
        headers = _setup(client, budget, "chat-write-fits-user")
        response = _post_chat(client, headers, messages)

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "default",
    [
        {"type": "ephemeral", "ttl": "1h"},
        {"cache_control": {"type": "ephemeral", "ttl": "1h"}},
    ],
)
def test_chat_ignores_cache_control_shaped_tool_schema_defaults(tmp_path: Path, default: dict[str, Any]) -> None:
    messages = _plain_messages()
    tools = _schema_tools(default)
    budget = _budget_between(_hold(messages, None, tools), _hold(messages, "1h", tools))
    with _client(tmp_path) as client:
        headers = _setup(client, budget, "chat-schema-user")
        response = _post_chat(client, headers, messages, tools=tools)

    assert response.status_code == 200, response.text


def test_messages_already_refuses_the_same_cache_write_hold(tmp_path: Path) -> None:
    from any_llm.types.messages import MessageResponse, MessageUsage, TextBlock

    messages = _cached_messages(None)
    budget = _budget_between(_hold(messages, None), _hold(messages, "5m"))
    result = MessageResponse(
        id="msg_hold",
        type="message",
        role="assistant",
        content=[TextBlock(type="text", text="x")],
        model="claude-hold-test",
        stop_reason="end_turn",
        usage=MessageUsage(input_tokens=10, output_tokens=1),
    )
    with _client(tmp_path) as client:
        headers = _setup(client, budget, "messages-hold-user")
        with patch("gateway.api.routes.messages.amessages", new=AsyncMock(return_value=result)):
            response = client.post(
                f"{API_ROOT}/messages",
                json={"model": MODEL, "max_tokens": 1, "messages": messages},
                headers=headers,
            )

    assert response.status_code == 403, response.text
    assert response.json()["code"] == BUDGET_EXCEEDED
