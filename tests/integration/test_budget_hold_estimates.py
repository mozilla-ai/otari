"""The budget hold covers what the provider bills a request, so concurrent requests settle within the budget.

Each burst gates the mocked provider until every admitted request is in flight, so
every hold is taken before any of them settles, which is when an estimate that
leaves part of the bill out lets the burst through.
"""

import asyncio
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from any_llm.types.messages import MessageResponse, MessageUsage, TextBlock
from fastapi.testclient import TestClient
from openai.types.responses import Response, ResponseUsage
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.users import User
from gateway.services import model_catalog_service
from gateway.types.models_dev import parse_catalog

from .conftest import MODEL_NAME, build_test_client, declared_test_providers

USER_ID = "hold-estimate-user"
# $10 per million tokens either way: the 1024-token default output hold is $0.01024.
INPUT_RATE = 10.0
OUTPUT_RATE = 10.0
MAX_BUDGET = Decimal("0.10")
BURST = 10
ANTHROPIC_MODEL = "anthropic:claude-hold-test"
# A model the catalog does not describe, so its context window is unknown.
OPENAI_MODEL = "openai:gpt-hold-test"
# MODEL_NAME's own output limit, as the catalog below lists it: $0.65536 at OUTPUT_RATE.
MODEL_OUTPUT_LIMIT = 65_536
# A catalog that knows how much output MODEL_NAME serves, which the test fixtures otherwise leave unsaid.
CATALOG = {
    "google": {
        "id": "google",
        "name": "Google",
        "models": {
            "gemini-2.5-flash": {
                "id": "gemini-2.5-flash",
                "name": "Gemini 2.5 Flash",
                "limit": {"context": 1_048_576, "output": MODEL_OUTPUT_LIMIT},
            }
        },
    }
}


@pytest.fixture
def hold_client(postgres_url: str) -> Any:
    config = GatewayConfig(
        providers=declared_test_providers(),
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
    )
    yield from build_test_client(config)


def _price(client: TestClient, master: dict[str, str], model: str) -> None:
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": model, "input_price_per_million": INPUT_RATE, "output_price_per_million": OUTPUT_RATE},
        headers=master,
    )
    assert priced.status_code == 200, priced.text


def _setup(
    client: TestClient, master: dict[str, str], *, model: str = MODEL_NAME, budget: Decimal = MAX_BUDGET
) -> dict[str, str]:
    _price(client, master, model)
    created = client.post(f"{API_ROOT}/budgets", json={"max_budget": float(budget)}, headers=master)
    assert created.status_code == 200, created.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": USER_ID, "budget_id": created.json()["budget_id"]}, headers=master
    )
    assert user.status_code == 200, user.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "hold-estimate", "user_id": USER_ID}, headers=master)
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _spend(make_session: Callable[[], Session]) -> Decimal:
    with make_session() as db:
        user = db.query(User).filter(User.user_id == USER_ID).one()
        return Decimal(str(user.spend))


def _gate(n: int) -> Callable[[], Any]:
    """Wait until ``n`` provider calls are in flight, giving up after a few seconds for those refused at admission."""
    state = {"entered": 0}

    async def _wait() -> None:
        state["entered"] += 1
        for _ in range(60):
            if state["entered"] >= n:
                return
            await asyncio.sleep(0.05)

    return _wait


def _gated_completion(n: int, usage: CompletionUsage, seen: list[dict[str, Any]]) -> Callable[..., Any]:
    wait = _gate(n)

    async def _acompletion(**kwargs: Any) -> ChatCompletion:
        seen.append(kwargs)
        await wait()
        return ChatCompletion(
            id="chatcmpl-hold",
            object="chat.completion",
            created=0,
            model=MODEL_NAME,
            choices=[
                Choice(index=0, message=ChatCompletionMessage(role="assistant", content="x"), finish_reason="length")
            ],
            usage=usage,
        )

    return _acompletion


def _gated_messages(n: int, input_tokens: int, seen: list[dict[str, Any]]) -> Callable[..., Any]:
    wait = _gate(n)

    async def _amessages(**kwargs: Any) -> MessageResponse:
        seen.append(kwargs)
        await wait()
        return MessageResponse(
            id="msg_hold",
            type="message",
            role="assistant",
            content=[TextBlock(type="text", text="x")],
            model="claude-hold-test",
            stop_reason="end_turn",
            usage=MessageUsage(input_tokens=input_tokens, output_tokens=1),
        )

    return _amessages


def _gated_responses(n: int, input_tokens: int, seen: list[dict[str, Any]]) -> Callable[..., Any]:
    wait = _gate(n)

    async def _aresponses(**kwargs: Any) -> Response:
        seen.append(kwargs)
        await wait()
        return Response(
            id="resp_hold",
            created_at=0.0,
            model="gpt-hold-test",
            object="response",
            status="completed",
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            usage=ResponseUsage(
                input_tokens=input_tokens,
                input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
                output_tokens=1,
                output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
                total_tokens=input_tokens + 1,
            ),
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata=None,
            temperature=None,
            top_p=None,
        )

    return _aresponses


def _burst(client: TestClient, path: str, headers: dict[str, str], body: dict[str, Any], n: int = BURST) -> list[int]:
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(client.post, f"{API_ROOT}{path}", json=body, headers=headers) for _ in range(n)]
        return [future.result().status_code for future in futures]


def _large_tools() -> list[dict[str, Any]]:
    """One function tool whose definition is about 100k input tokens: $1.00 at $10/M."""
    return [
        {
            "type": "function",
            "function": {"name": "f", "description": "d" * 400_000, "parameters": {"type": "object"}},
        }
    ]


def test_omitted_max_tokens_holds_the_models_output_limit(
    hold_client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """A request with no output cap holds the model's whole output limit, which is what the model may write.

    The model writes 100k tokens ($1.00) per request: a hold of the 1024-token
    default would admit every request of the burst on a $0.10 budget.
    """
    headers = _setup(hold_client, master_key_header)
    seen: list[dict[str, Any]] = []
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=100_000, total_tokens=100_010)
    body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "write forever"}]}
    with (
        patch.object(model_catalog_service, "_fallback", return_value=parse_catalog(CATALOG)),
        patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_gated_completion(BURST, usage, seen))),
    ):
        statuses = _burst(hold_client, "/chat/completions", headers, body)
        refused = hold_client.post(f"{API_ROOT}/chat/completions", json=body, headers=headers)
    assert statuses == [403] * BURST
    assert _spend(db_session_factory) <= MAX_BUDGET
    # The refusal names the output it priced, so the caller knows a lower max_tokens may fit.
    assert f"assumes {MODEL_OUTPUT_LIMIT} output tokens" in refused.json()["detail"]


def test_omitted_max_tokens_is_not_forwarded_when_the_hold_fits(
    hold_client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """Holding the model's output limit does not cap the answer: the provider is sent no output limit."""
    headers = _setup(hold_client, master_key_header, budget=Decimal("100"))
    seen: list[dict[str, Any]] = []
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    with (
        patch.object(model_catalog_service, "_fallback", return_value=parse_catalog(CATALOG)),
        patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_gated_completion(1, usage, seen))),
    ):
        response = hold_client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}]},
            headers=headers,
        )
    assert response.status_code == 200, response.text
    assert seen and seen[0].get("max_tokens") is None
    # Settled at what was used; the rest of the hold is released.
    assert _spend(db_session_factory) == Decimal("0.00015")


def test_tool_definitions_are_held_before_dispatch(
    hold_client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """Chat Completions bills function tool definitions as input, so the first round's hold prices them."""
    headers = _setup(hold_client, master_key_header)
    tools = _large_tools()
    prompt_tokens = len(json.dumps(tools)) // 4
    seen: list[dict[str, Any]] = []
    usage = CompletionUsage(prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_gated_completion(BURST, usage, seen))):
        statuses = _burst(
            hold_client,
            "/chat/completions",
            headers,
            {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "tools": tools, "max_tokens": 1},
        )
    assert statuses == [403] * BURST
    assert _spend(db_session_factory) <= MAX_BUDGET


def test_messages_tool_definitions_are_held_before_dispatch(
    hold_client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The Messages route holds its tool definitions as input too."""
    headers = _setup(hold_client, master_key_header, model=ANTHROPIC_MODEL)
    tools = [{"name": "f", "description": "d" * 400_000, "input_schema": {"type": "object"}}]
    input_tokens = len(json.dumps(tools)) // 4
    seen: list[dict[str, Any]] = []
    with patch(
        "gateway.api.routes.messages.amessages",
        new=AsyncMock(side_effect=_gated_messages(BURST, input_tokens, seen)),
    ):
        statuses = _burst(
            hold_client,
            "/messages",
            headers,
            {
                "model": ANTHROPIC_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "max_tokens": 1,
            },
        )
    assert statuses == [403] * BURST
    assert _spend(db_session_factory) <= MAX_BUDGET


@pytest.mark.parametrize(
    "stored", [{"previous_response_id": "resp_big"}, {"conversation": "conv_big"}], ids=["previous", "conversation"]
)
def test_stored_context_is_held_before_dispatch(
    hold_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stored: dict[str, str],
) -> None:
    """A Responses turn continuing stored state is billed the whole stored conversation as input.

    The model is unknown to the catalog, so the turn holds the configured
    ``budget_estimate_stored_context_tokens`` (128k tokens, $1.28) rather than its
    one-word ``input``, and a 100k-token stored conversation cannot be continued on
    a $0.10 budget.
    """
    headers = _setup(hold_client, master_key_header, model=OPENAI_MODEL)
    seen: list[dict[str, Any]] = []
    body = {"model": OPENAI_MODEL, "input": "go on", "max_output_tokens": 16, **stored}
    with patch(
        "gateway.api.routes.responses.aresponses", new=AsyncMock(side_effect=_gated_responses(BURST, 100_000, seen))
    ):
        statuses = _burst(hold_client, "/responses", headers, body)
    assert statuses == [403] * BURST
    assert _spend(db_session_factory) <= MAX_BUDGET
