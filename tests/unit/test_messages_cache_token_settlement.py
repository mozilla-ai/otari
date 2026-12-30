"""Messages reports cache tokens outside ``input_tokens``, so token limits must count them too."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.types.completion import CompletionUsage
from any_llm.types.messages import MessageResponse, MessageStartEvent, MessageUsage, TextBlock
from fastapi.testclient import TestClient as GatewayClient

from gateway.api.deps import reset_config
from gateway.api.routes._pipeline_settlement import _settled_tokens
from gateway.api.routes.messages import _messages_stream_usage, _MessagesAdapter
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.database import reset_db
from gateway.core.usage import GatewayUsage
from gateway.main import create_app


@pytest.fixture(autouse=True)
def _clean_process_globals() -> Iterator[None]:
    yield
    reset_config()
    reset_db()


def _messages_usage() -> GatewayUsage:
    result = MessageResponse.model_construct(
        usage=MessageUsage(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=8000,
            cache_creation_input_tokens=2000,
            cache_creation=None,
            server_tool_use=None,
            service_tier=None,
        ),
    )
    usage = _MessagesAdapter().extract_usage(result)
    assert isinstance(usage, GatewayUsage)
    return usage


def test_messages_usage_keeps_cache_outside_the_reported_total() -> None:
    usage = _messages_usage()
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 120
    assert usage.cache_read_tokens == 8000
    assert usage.cache_write_tokens == 2000
    assert usage.cache_tokens_in_prompt is False


def test_settled_tokens_count_messages_cache_reads_and_writes() -> None:
    assert _settled_tokens(_messages_usage()) == 10_120


def test_settled_tokens_count_a_cache_only_messages_start() -> None:
    start = MessageStartEvent(
        type="message_start",
        message=MessageResponse(
            id="msg_start",
            type="message",
            role="assistant",
            model="claude-sonnet-4-0",
            content=[TextBlock(type="text", text="", citations=None)],
            stop_reason=None,
            stop_sequence=None,
            usage=MessageUsage(
                input_tokens=0,
                output_tokens=0,
                cache_read_input_tokens=8000,
                cache_creation_input_tokens=0,
                cache_creation=None,
                server_tool_use=None,
                service_tier=None,
            ),
            container=None,
        ),
    )
    usage = _messages_stream_usage(start)
    assert usage is not None
    assert usage.total_tokens == 0
    assert _settled_tokens(usage) == 8000


def test_settled_tokens_keep_openai_cached_tokens_inside_the_prompt() -> None:
    usage = GatewayUsage(
        prompt_tokens=1000,
        completion_tokens=20,
        total_tokens=1020,
        cache_read_tokens=400,
        cache_tokens_in_prompt=True,
    )
    assert _settled_tokens(usage) == 1020
    assert _settled_tokens(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)) == 15
    assert _settled_tokens(None) == 0


def test_a_messages_cache_hit_consumes_the_token_limit(tmp_path: Path) -> None:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'tokens.db'}",
        master_key="test-master-key",
        auto_migrate=True,
        require_pricing=False,
        bootstrap_api_key=False,
        providers={"anthropic": {"api_key": "test-anthropic-key"}},
    )
    master = {API_KEY_HEADER: "Bearer test-master-key"}
    reply = MessageResponse(
        id="msg_cache",
        type="message",
        role="assistant",
        model="claude-sonnet-4-0",
        content=[TextBlock(type="text", text="hi", citations=None)],
        stop_reason=cast(Any, "end_turn"),
        stop_sequence=None,
        usage=MessageUsage(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=8000,
            cache_creation_input_tokens=2000,
            cache_creation=None,
            server_tool_use=None,
            service_tier=None,
        ),
        container=None,
    )

    async def fake_amessages(**_: Any) -> MessageResponse:
        return reply

    with GatewayClient(create_app(config)) as client:
        assert (
            client.post(
                f"{API_ROOT}/pricing",
                json={
                    "model_key": "anthropic:claude-sonnet-4-0",
                    "input_price_per_million": 3.0,
                    "output_price_per_million": 15.0,
                    "cache_read_price_per_million": 0.3,
                    "cache_write_price_per_million": 3.75,
                },
                headers=master,
            ).status_code
            == 200
        )
        budget = client.post(
            f"{API_ROOT}/budgets",
            json={"token_limit": 5000, "max_budget": 10.0},
            headers=master,
        )
        assert budget.status_code == 200, budget.text
        assert (
            client.post(
                f"{API_ROOT}/users",
                json={"user_id": "cache-user", "budget_id": budget.json()["budget_id"]},
                headers=master,
            ).status_code
            == 200
        )
        key = client.post(
            f"{API_ROOT}/keys",
            json={"key_name": "cache-key", "user_id": "cache-user"},
            headers=master,
        )
        assert key.status_code == 200, key.text
        headers = {API_KEY_HEADER: f"Bearer {key.json()['key']}"}
        body = {
            "model": "anthropic:claude-sonnet-4-0",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
        }
        with patch("gateway.api.routes.messages.amessages", new=fake_amessages):
            first = client.post(f"{API_ROOT}/messages", json=body, headers=headers)
        assert first.status_code == 200, first.text
        user = client.get(f"{API_ROOT}/users/cache-user", headers=master)
        assert user.status_code == 200, user.text
        assert user.json()["current_tokens"] == 10_120
        with patch("gateway.api.routes.messages.amessages", new=fake_amessages):
            second = client.post(f"{API_ROOT}/messages", json=body, headers=headers)
        assert second.status_code == 403, second.text
