"""A successful answer the provider returned without usage data settles per ``stream_missing_usage_policy``.

Some providers return a whole response without a usage object. Streamed and
non-streamed answers must settle such a response the same way: a model priced per
token is charged the estimate the request reserved under ``estimate`` (the
default) and ``fail``, and nothing under ``allow_free``; ``fail`` records the row
as an error. A model priced per request is charged its flat rate whatever the
answer reports, and an answer with usage settles on that usage.
"""

import time
from collections.abc import AsyncIterator, Callable, Generator
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    CompletionUsage,
)
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.usage import UsageLog
from gateway.services.budgets import reserve_budget

from .conftest import build_test_client, declared_test_providers

USER_ID = "missing-usage-user"
MODEL = "openai:gpt-4o"
# Long enough that the token estimate is a whole dollar, far from any rounding noise.
LONG_PROMPT = "x" * 40_000
# $1,000,000 per million input tokens: 1,000 estimated prompt tokens is $1,000 for the 4,000 characters,
# so a request over LONG_PROMPT reserves at least $10,000.
TOKEN_RATE = 1_000_000.0
# $0.005 per request, stored as USD per million requests.
PER_REQUEST_RATE = 5000.0
FLAT_COST = Decimal("0.005")
REPORTED_USAGE = CompletionUsage(prompt_tokens=12, completion_tokens=34, total_tokens=46)


@pytest.fixture
def policy_client(postgres_url: str) -> Generator[TestClient]:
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


def _price(client: TestClient, headers: dict[str, str], *, unit: str) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": MODEL,
            "input_price_per_million": TOKEN_RATE if unit == "token" else PER_REQUEST_RATE,
            "output_price_per_million": 0.0,
            "unit": unit,
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text


def _user_key(client: TestClient, headers: dict[str, str], *, max_budget: float = 100_000.0) -> dict[str, str]:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": max_budget}, headers=headers)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": USER_ID, "budget_id": budget.json()["budget_id"]},
        headers=headers,
    )
    assert user.status_code == 200, user.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "missing-usage-key", "user_id": USER_ID}, headers=headers)
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


def _completion(usage: CompletionUsage | None) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-missing-usage",
        object="chat.completion",
        created=0,
        model=MODEL,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=usage,
    )


def _chunks(usage: CompletionUsage | None) -> list[ChatCompletionChunk]:
    chunks = [
        ChatCompletionChunk(
            id="chunk-1",
            object="chat.completion.chunk",
            created=0,
            model=MODEL,
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content="hi"), finish_reason="stop")],
        )
    ]
    if usage is not None:
        chunks.append(
            ChatCompletionChunk(
                id="chunk-1", object="chat.completion.chunk", created=0, model=MODEL, choices=[], usage=usage
            )
        )
    return chunks


def _chat(
    client: TestClient, headers: dict[str, str], *, stream: bool, usage: CompletionUsage | None
) -> tuple[Any, list[Decimal]]:
    """Send one chat request and return the response and every amount reserved for it."""

    async def _acompletion(**_kwargs: Any) -> Any:
        if not stream:
            return _completion(usage)

        async def _stream() -> AsyncIterator[ChatCompletionChunk]:
            for chunk in _chunks(usage):
                yield chunk

        return _stream()

    reserved: list[Decimal] = []

    async def _capture(*args: Any, **kwargs: Any) -> Any:
        reserved.append(Decimal(str(args[2])))
        return await reserve_budget(*args, **kwargs)

    with (
        patch("gateway.api.routes.chat.acompletion", side_effect=_acompletion),
        patch("gateway.api.routes._pipeline.reserve_budget", side_effect=_capture),
    ):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": MODEL, "messages": [{"role": "user", "content": LONG_PROMPT}], "stream": stream},
            headers=headers,
        )
    return response, reserved


def _row(make_session: Callable[[], Session], *, timeout: float = 3.0) -> UsageLog:
    """The request's usage row, polled because a background log writer commits it."""
    deadline = time.monotonic() + timeout
    while True:
        with make_session() as db:
            row = db.execute(select(UsageLog).where(UsageLog.user_id == USER_ID)).scalar_one_or_none()
            if row is not None:
                db.expunge(row)
                return row
        assert time.monotonic() < deadline, "the usage row was never written"
        time.sleep(0.1)


def _user(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    response = client.get(f"{API_ROOT}/users/{USER_ID}", headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
def test_a_token_priced_answer_without_usage_is_charged_its_estimate(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
) -> None:
    """``estimate`` is the default: the reservation the request held is what it settles at."""
    _price(policy_client, master_key_header, unit="token")
    headers = _user_key(policy_client, master_key_header)

    response, reserved = _chat(policy_client, headers, stream=stream, usage=None)

    assert response.status_code == 200, response.text
    assert len(reserved) == 1
    row = _row(db_session_factory)
    assert row.status == "success"
    assert row.error_message is None
    assert row.cost == reserved[0]
    assert reserved[0] >= Decimal("10000")
    user = _user(policy_client, master_key_header)
    assert user["spend"] == pytest.approx(float(reserved[0]))
    assert user["reserved"] == pytest.approx(0.0)


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
def test_a_token_priced_answer_without_usage_under_fail_is_charged_and_recorded_as_an_error(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
) -> None:
    _price(policy_client, master_key_header, unit="token")
    headers = _user_key(policy_client, master_key_header)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": "fail"}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text

    response, reserved = _chat(policy_client, headers, stream=stream, usage=None)

    assert response.status_code == 200, response.text
    assert len(reserved) == 1
    row = _row(db_session_factory)
    assert row.status == "error"
    assert row.error_message == "completed without usage data"
    # The provider answered in full and the caller got its answer, so no HTTP status classifies the row.
    assert row.status_code is None
    assert row.cost == reserved[0]
    user = _user(policy_client, master_key_header)
    assert user["spend"] == pytest.approx(float(reserved[0]))
    assert user["reserved"] == pytest.approx(0.0)


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
def test_a_token_priced_answer_without_usage_under_allow_free_costs_nothing(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
) -> None:
    _price(policy_client, master_key_header, unit="token")
    headers = _user_key(policy_client, master_key_header)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": "allow_free"}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text

    response, reserved = _chat(policy_client, headers, stream=stream, usage=None)

    assert response.status_code == 200, response.text
    assert len(reserved) == 1
    row = _row(db_session_factory)
    assert row.status == "success"
    # No token was reported, so the row records none.
    assert (row.prompt_tokens, row.completion_tokens, row.total_tokens) == (None, None, None)
    assert not row.cost
    user = _user(policy_client, master_key_header)
    assert user["spend"] == pytest.approx(0.0)
    assert user["reserved"] == pytest.approx(0.0)


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
def test_a_per_request_model_without_usage_is_charged_its_flat_rate_under_every_policy(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
) -> None:
    """A model billed by the request owes it whatever the response reports, so no policy applies."""
    _price(policy_client, master_key_header, unit="request")
    headers = _user_key(policy_client, master_key_header)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": "allow_free"}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text

    response, reserved = _chat(policy_client, headers, stream=stream, usage=None)

    assert response.status_code == 200, response.text
    assert reserved == [FLAT_COST]
    row = _row(db_session_factory)
    assert row.status == "success"
    assert row.cost == FLAT_COST
    assert row.billing_meters == {"requests": 1}
    user = _user(policy_client, master_key_header)
    assert user["spend"] == pytest.approx(0.005)
    assert user["reserved"] == pytest.approx(0.0)


@pytest.mark.parametrize("stream", [False, True], ids=["completion", "stream"])
def test_a_token_priced_answer_with_usage_settles_what_it_reported(
    policy_client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    stream: bool,
) -> None:
    """The policy covers a response that reports nothing; a reported usage is what it settles at."""
    _price(policy_client, master_key_header, unit="token")
    headers = _user_key(policy_client, master_key_header)
    applied = policy_client.patch(
        f"{API_ROOT}/settings", json={"stream_missing_usage_policy": "fail"}, headers=master_key_header
    )
    assert applied.status_code == 200, applied.text

    response, _ = _chat(policy_client, headers, stream=stream, usage=REPORTED_USAGE)

    assert response.status_code == 200, response.text
    row = _row(db_session_factory)
    assert row.status == "success"
    assert row.error_message is None
    assert (row.prompt_tokens, row.completion_tokens) == (12, 34)
    # 12 input tokens at $1,000,000 per million.
    assert row.cost == Decimal("12")
    user = _user(policy_client, master_key_header)
    assert user["spend"] == pytest.approx(12.0)
    assert user["reserved"] == pytest.approx(0.0)
