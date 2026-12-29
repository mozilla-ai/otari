"""What the request held is not what an answer without usage is billed at, and the row is what it settles at."""

import json
import time
from collections.abc import AsyncIterator, Callable
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
    CompletionUsage,
    Function,
)
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE
from gateway.services import model_catalog_service
from gateway.types.models_dev import parse_catalog

from .conftest import (
    FAKE_SEARCH,
    MODEL_NAME,
    build_test_client,
    declared_test_providers,
    price_fake_search,
    serve_search_tools,
)

USER_ID = "held-nothing-user"
# The user an answer without usage owes a search to.
SEARCH_USER_ID = "answer-with-search-user"
# The user whose only ceiling is a token limit on their key, and holds nothing on their own row.
TOKENS_USER_ID = "answer-scoped-tokens-user"
# The user whose request asks for more output than the model serves.
CAP_USER_ID = "answer-over-the-cap-user"
# The model's own output limit, as the catalog below lists it for MODEL_NAME.
MODEL_OUTPUT_LIMIT = 4_096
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
# Two words, so the answering round prices its prompt alone: twelve characters is two prompt tokens, rounded up.
SEARCH_PROMPT = "what otari"
# What the answering round costs at TOKEN_RATE: ``max_tokens`` 9 plus the prompt, which counts the declared
# ``tools`` list beside the messages since the provider bills it as input too, is nineteen tokens.
MODEL_COST = Decimal(19)
# Long enough that the token estimate is a whole dollar, far from any rounding noise.
LONG_PROMPT = "x" * 40_000
# $1,000,000 per million input tokens: 10,000 estimated prompt tokens is $10,000 for the 40,000 characters.
TOKEN_RATE = 1_000_000.0
FLOOR = Decimal("10000")
# $0.01 per call, in the per-million-requests convention ``flat_request_cost`` uses.
SEARCH_RATE_PER_MILLION = 10_000.0
SEARCH_UNIT_COST = Decimal("0.01")
HIT_WITH_TEXT = {"url": "https://otari.example", "title": "Otari", "text": "Otari is a gateway."}


@pytest.fixture
def policy_client(postgres_url: str) -> Any:
    config = GatewayConfig(
        providers=declared_test_providers(),
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
    )
    yield from build_test_client(config)


def _price(client: TestClient, headers: dict[str, str]) -> None:
    _price_at(client, headers, input_rate=TOKEN_RATE, output_rate=0.0)


def _price_at(client: TestClient, headers: dict[str, str], *, input_rate: float, output_rate: float) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": MODEL_NAME,
            "input_price_per_million": input_rate,
            "output_price_per_million": output_rate,
            "unit": "token",
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text


def _budget(client: TestClient, headers: dict[str, str], *, token_limit: int | None = None) -> str:
    created = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 1_000_000.0, **({"token_limit": token_limit} if token_limit is not None else {})},
        headers=headers,
    )
    assert created.status_code == 200, created.text
    budget_id: str = created.json()["budget_id"]
    return budget_id


def _key(client: TestClient, headers: dict[str, str], *, budget: str, user_id: str = USER_ID) -> dict[str, str]:
    """A key for ``user_id`` whose spend only a scoped ceiling caps when ``budget`` is ``scoped``."""
    user: dict[str, Any] = {"user_id": user_id}
    if budget == "user":
        user["budget_id"] = _budget(client, headers)
    created = client.post(f"{API_ROOT}/users", json=user, headers=headers)
    assert created.status_code == 200, created.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "held-nothing-key", "user_id": user_id}, headers=headers)
    assert key.status_code == 200, key.text
    if budget == "scoped":
        # The only ceiling the request holds against is the one on its own key.
        ceiling = client.post(
            f"{API_ROOT}/scoped-budgets",
            json={"scope_type": "api_token", "scope_id": key.json()["id"], "budget_id": _budget(client, headers)},
            headers=headers,
        )
        assert ceiling.status_code in (200, 201), ceiling.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _completion(usage: CompletionUsage | None) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-held-nothing",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=usage,
    )


def _chat(client: TestClient, headers: dict[str, str], *, stream: bool, max_tokens: int | None = None) -> Any:
    async def _acompletion(**_kwargs: Any) -> Any:
        return _streamed_answer() if stream else _completion(None)

    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_acompletion)):
        return client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": LONG_PROMPT}],
                **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                "stream": stream,
            },
            headers=headers,
        )


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
def test_a_declared_cap_beyond_the_model_is_charged_what_the_model_serves(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
) -> None:
    """A client cannot be charged for output the model cannot write.

    A request that asks for a million output tokens of a model that stops at its own limit is priced, and
    charged when the answer reports no usage, at that limit: the same figure its budget hold assumes.
    """
    # Both meters at the same rate, so the output the estimate assumes is visible in the row's cost.
    _price_at(policy_client, master_key_header, input_rate=TOKEN_RATE, output_rate=TOKEN_RATE)
    headers = _key(policy_client, master_key_header, budget="none", user_id=CAP_USER_ID)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": "estimate"}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text

    with patch.object(model_catalog_service, "_fallback", return_value=parse_catalog(CATALOG)):
        response = _chat(policy_client, headers, stream=stream, max_tokens=1_000_000)

    assert response.status_code == 200, response.text
    row = _row(db_session_factory, user_id=CAP_USER_ID)
    # The long prompt's tokens, and the model's limit rather than the million the client asked for.
    prompt_tokens = (len(str([{"role": "user", "content": LONG_PROMPT}])) + 3) // 4
    assert row.cost == Decimal(prompt_tokens + MODEL_OUTPUT_LIMIT)
    assert _spend(db_session_factory, user_id=CAP_USER_ID) == pytest.approx(float(row.cost), rel=1e-9)


def _answer_chunk(content: str | None = None, finish_reason: str | None = None) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chunk-1",
        object="chat.completion.chunk",
        created=0,
        model=MODEL_NAME,
        choices=[
            ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content=content), finish_reason=finish_reason)
        ],
    )


def _streamed_answer() -> AsyncIterator[ChatCompletionChunk]:
    """One streamed round that answers in full and reports no usage."""
    return _events(_answer_chunk("hi", "stop"))


async def _events(*chunks: ChatCompletionChunk) -> AsyncIterator[ChatCompletionChunk]:
    for chunk in chunks:
        yield chunk


def _row(make_session: Callable[[], Session], *, user_id: str = USER_ID, timeout: float = 3.0) -> UsageLog:
    """The request's usage row, polled because a background log writer commits it."""
    deadline = time.monotonic() + timeout
    while True:
        with make_session() as db:
            row = db.execute(select(UsageLog).where(UsageLog.user_id == user_id)).scalar_one_or_none()
            if row is not None:
                db.expunge(row)
                return row
        assert time.monotonic() < deadline, "the usage row was never written"
        time.sleep(0.1)


def _spend(db_session_factory: Callable[[], Session], *, user_id: str = USER_ID) -> float:
    with db_session_factory() as db:
        user = db.query(User).filter(User.user_id == user_id).first()
        return float(user.spend) if user else 0.0


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("budget", ["none", "scoped"], ids=["no-budget", "scoped-only"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
def test_a_request_that_held_nothing_is_still_billed_its_estimate(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
    budget: str,
    policy: str,
) -> None:
    """A user with no budget holds zero for every request, so the hold cannot be what it is billed at."""
    _price(policy_client, master_key_header)
    headers = _key(policy_client, master_key_header, budget=budget)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": policy}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text

    response = _chat(policy_client, headers, stream=stream)

    assert response.status_code == 200, response.text
    row = _row(db_session_factory)
    assert row.status == ("error" if policy == "fail" else "success")
    assert row.cost is not None and row.cost >= FLOOR
    assert _spend(db_session_factory) >= float(FLOOR)


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
def test_a_scoped_token_ceiling_counts_the_tokens_of_an_answer_without_usage(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
    policy: str,
) -> None:
    """A user whose only ceiling is scoped holds no tokens on their own row.

    Settling the provider's unreported tokens from the per-user hold therefore records zero for a request that
    certainly used some, and the ceiling's cap never sees it. The tokens come from the request's own size.
    """
    _price(policy_client, master_key_header)
    created = policy_client.post(f"{API_ROOT}/users", json={"user_id": TOKENS_USER_ID}, headers=master_key_header)
    assert created.status_code == 200, created.text
    key = policy_client.post(
        f"{API_ROOT}/keys", json={"key_name": "scoped-tokens-key", "user_id": TOKENS_USER_ID}, headers=master_key_header
    )
    assert key.status_code == 200, key.text
    ceiling = policy_client.post(
        f"{API_ROOT}/scoped-budgets",
        json={
            "scope_type": "api_token",
            "scope_id": key.json()["id"],
            "budget_id": _budget(policy_client, master_key_header, token_limit=1_000_000),
        },
        headers=master_key_header,
    )
    assert ceiling.status_code in (200, 201), ceiling.text
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": policy}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text
    headers = {API_KEY_HEADER: f"Bearer {key.json()['key']}"}

    response = _chat(policy_client, headers, stream=stream, max_tokens=9)

    assert response.status_code == 200, response.text
    # The long prompt's tokens and the nine the request allowed, on the ceiling rather than as zero.
    prompt_tokens = (len(str([{"role": "user", "content": LONG_PROMPT}])) + 3) // 4
    assert _ceiling_tokens(policy_client, master_key_header, key.json()["id"]) == prompt_tokens + 9
    assert _spend(db_session_factory, user_id=TOKENS_USER_ID) > 0


def _ceiling_tokens(client: TestClient, headers: dict[str, str], key_id: str) -> int:
    """The tokens the key's scoped ceiling counts, which only a settlement writes after the hold is released."""
    response = client.get(f"{API_ROOT}/scoped-budgets?scope_type=api_token&scope_id={key_id}", headers=headers)
    assert response.status_code == 200, response.text
    [entry] = [row for row in response.json() if row["scope_id"] == key_id]
    counted: int = entry["current_tokens"]
    return counted


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
def test_a_search_on_an_answer_without_usage_is_charged_once(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    policy: str,
) -> None:
    """A usage-less answer is billed once: the row carries the search, and spend is exactly what the row says.

    Reconcile is the only writer of spend, so a settlement that leaves the row's tool cost out of it records a
    search the user's budget never sees. A user with no budget holds nothing, so nothing hides the difference.
    """
    _price(policy_client, master_key_header)
    price_fake_search(policy_client, master_key_header, per_million=SEARCH_RATE_PER_MILLION)
    config: GatewayConfig = policy_client.app.state.config  # type: ignore[attr-defined]
    serve_search_tools(monkeypatch, config, {FAKE_SEARCH: {"provider": "fake", "options": {"hits": [HIT_WITH_TEXT]}}})
    monkeypatch.setattr(config, "web_search_default_tool", FAKE_SEARCH)
    headers = _key(policy_client, master_key_header, budget="none", user_id=SEARCH_USER_ID)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": policy}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text
    # One round asks the gateway for a search; the round after it answers with no usage at all.
    with patch("gateway.services.mcp_loop.acompletion", new=AsyncMock(side_effect=_rounds(stream))):
        response = policy_client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": SEARCH_PROMPT}],
                "tools": [{"type": "otari_web_search"}],
                "max_tokens": 9,
                "stream": stream,
            },
            headers=headers,
        )

    assert response.status_code == 200, response.text
    row = _row(db_session_factory, user_id=SEARCH_USER_ID)
    assert row.tool_cost == SEARCH_UNIT_COST
    assert (row.billing_meters or {})[TOOL_METER_NAMESPACE]["web_search"]["billed"] == 1
    assert row.cost is not None
    # The row records the search beside the model's own estimate, and spend settles at the whole row, once.
    assert row.cost == MODEL_COST + SEARCH_UNIT_COST
    assert _spend(db_session_factory, user_id=SEARCH_USER_ID) == pytest.approx(float(row.cost), rel=1e-9)


def _rounds(stream: bool) -> list[Any]:
    """The tool loop's rounds: one that asks for the search, then a round that answers with no usage."""
    return [
        _streamed_tool_round() if stream else _tool_round(),
        _streamed_answer() if stream else _completion(None),
    ]


def _tool_round() -> ChatCompletion:
    return _completion(None).model_copy(
        update={
            "choices": [
                Choice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content=None, tool_calls=cast(Any, _tool_call())),
                    finish_reason="tool_calls",
                )
            ]
        }
    )


def _streamed_tool_round() -> AsyncIterator[ChatCompletionChunk]:
    argument = json.dumps({"query": "otari"})
    return _events(
        ChatCompletionChunk(
            id="chunk-1",
            object="chat.completion.chunk",
            created=0,
            model=MODEL_NAME,
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="call_1",
                                type="function",
                                function=ChoiceDeltaToolCallFunction(name="web_search", arguments=argument),
                            )
                        ],
                    ),
                )
            ],
        ),
        _answer_chunk(None, "tool_calls"),
    )


def _quantize(cost: Decimal) -> Decimal:
    """An amount as the row and the spend counter keep it: six places, half up."""
    return cost.quantize(Decimal("0.000001"))


def _tool_call() -> Any:
    return [
        ChatCompletionMessageFunctionToolCall(
            id="call_1",
            type="function",
            function=Function(name="web_search", arguments='{"query": "otari"}'),
        )
    ]
