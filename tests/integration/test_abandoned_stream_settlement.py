"""A stream the client leaves is billed at what the provider charged for it.

Each test runs a live server and a client that closes its connection after the
first content event, while the provider is still writing the answer.
"""

import asyncio
import time
from collections.abc import Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from any_llm.types.completion import ChatCompletionChunk, ChoiceDelta, ChunkChoice, CompletionUsage
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.usage import UsageLog
from gateway.models.users import User

from .conftest import MODEL_NAME


def _chunk(content: str | None, *, finish: str | None = None, usage: CompletionUsage | None = None) -> Any:
    choices = (
        []
        if content is None and finish is None
        else [ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content=content), finish_reason=finish)]
    )
    return ChatCompletionChunk(
        id="chunk-left", object="chat.completion.chunk", created=0, model=MODEL_NAME, choices=choices, usage=usage
    )


def _slow_tail_stream(answer: str, final_usage: CompletionUsage) -> Callable[..., Any]:
    """A provider stream that sends the answer, then its usage only after a pause.

    The pause is the window in which the client leaves having read the answer: a
    real provider sends the usage chunk last, after the text.
    """

    async def _acompletion(**_kwargs: Any) -> Any:
        async def _events() -> Any:
            yield _chunk(answer)
            await asyncio.sleep(3)
            yield _chunk(None, finish="stop")
            yield _chunk(None, usage=final_usage)

        return _events()

    return _acompletion


def _stream_and_hang_up(url: str, key: str, body: dict[str, Any]) -> str:
    """Read the first content event of a streamed completion, then close the connection."""
    received = ""
    with (
        httpx.Client(timeout=10) as http,
        http.stream(
            "POST", f"{url}{API_ROOT}/chat/completions", json=body, headers={API_KEY_HEADER: f"Bearer {key}"}
        ) as response,
    ):
        assert response.status_code == 200, response.read()
        for line in response.iter_lines():
            if line.startswith("data: ") and '"content"' in line:
                received = line
                break
    return received


def _wait_for_row(make_session: Callable[[], Session], user_id: str) -> UsageLog:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with make_session() as db:
            row = db.execute(select(UsageLog).where(UsageLog.user_id == user_id)).scalar_one_or_none()
            if row is not None:
                db.expunge(row)
                return row
        time.sleep(0.2)
    raise AssertionError("no usage row")


def _user_spend(make_session: Callable[[], Session], user_id: str) -> Decimal:
    with make_session() as db:
        return Decimal(str(db.query(User).filter(User.user_id == user_id).one().spend))


def _wait_for_spend(
    make_session: Callable[[], Session], user_id: str, expected: Decimal, *, at_least: bool = False
) -> Decimal:
    """The user's spend once it reaches ``expected`` (or passes it, ``at_least``), or as it stands at the deadline.

    The usage row is committed before the reservation is reconciled, so the row appearing does not mean spend has.
    """
    deadline = time.monotonic() + 10
    spend = _user_spend(make_session, user_id)
    while (spend < expected if at_least else spend != expected) and time.monotonic() < deadline:
        time.sleep(0.2)
        spend = _user_spend(make_session, user_id)
    return spend


def _live_user(client: TestClient, master: dict[str, str], user_id: str) -> str:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": user_id, "budget_id": budget.json()["budget_id"]}, headers=master
    )
    assert user.status_code == 200, user.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": user_id, "user_id": user_id}, headers=master)
    assert key.status_code == 200, key.text
    return str(key.json()["key"])


@pytest.mark.parametrize("policy", ["estimate", "fail", "allow_free"])
def test_hanging_up_before_the_usage_chunk_still_pays_the_per_request_price(
    client: TestClient,
    master_key_header: dict[str, str],
    live_server: Any,
    db_session_factory: Callable[[], Session],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
) -> None:
    """The provider was answering the request when the client left, whatever the missing-usage policy."""
    monkeypatch.setattr(test_config, "stream_missing_usage_policy", policy)
    priced = client.post(
        f"{API_ROOT}/pricing",
        # $0.05 per request (the rate is USD per million requests).
        json={
            "model_key": MODEL_NAME,
            "input_price_per_million": 50_000.0,
            "output_price_per_million": 0.0,
            "unit": "request",
        },
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text
    user_id = f"left-per-request-{policy}"
    key = _live_user(client, master_key_header, user_id)
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=500, total_tokens=510)
    with patch(
        "gateway.api.routes.chat.acompletion",
        new=AsyncMock(side_effect=_slow_tail_stream("the answer", usage)),
    ):
        received = _stream_and_hang_up(
            live_server.url,
            key,
            {"model": MODEL_NAME, "messages": [{"role": "user", "content": "q"}], "stream": True},
        )
        row = _wait_for_row(db_session_factory, user_id)
    assert "the answer" in received
    assert row.stream_cut_by == "client"
    assert _wait_for_spend(db_session_factory, user_id, Decimal("0.05")) == Decimal("0.05")


def _price_per_token(client: TestClient, master: dict[str, str]) -> None:
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": MODEL_NAME, "input_price_per_million": 10.0, "output_price_per_million": 40.0},
        headers=master,
    )
    assert priced.status_code == 200, priced.text


def _catalogued(monkeypatch: pytest.MonkeyPatch, reasoning: bool | None) -> None:
    """Have models.dev describe the model as reasoning or not, or not describe it at all."""
    entry = None if reasoning is None else SimpleNamespace(reasoning=reasoning)
    monkeypatch.setattr("gateway.api.routes._pipeline_settlement.metadata_entry", lambda *_: entry)


def _think_then_answer(read_on: list[bool]) -> Callable[..., Any]:
    """50,000 reasoning tokens before the first visible one, reported only after a pause."""
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=50_001, total_tokens=50_011)

    async def _acompletion(**_kwargs: Any) -> Any:
        async def _events() -> Any:
            yield _chunk("A")
            await asyncio.sleep(3)
            read_on.append(True)
            yield _chunk(None, finish="stop")
            yield _chunk(None, usage=usage)

        return _events()

    return _acompletion


_THINK_HARD = {
    "model": MODEL_NAME,
    "messages": [{"role": "user", "content": "think hard"}],
    "stream": True,
    "max_tokens": 60_000,
}


@pytest.mark.parametrize("reasoning", [True, None], ids=["reasoning", "uncatalogued"])
def test_hanging_up_after_hidden_reasoning_pays_for_the_reasoning(
    client: TestClient,
    master_key_header: dict[str, str],
    live_server: Any,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    reasoning: bool | None,
) -> None:
    """A model that may reason is read on after the hang-up and settled on the provider's own report."""
    _catalogued(monkeypatch, reasoning)
    _price_per_token(client, master_key_header)
    user_id = f"left-after-reasoning-{reasoning}"
    key = _live_user(client, master_key_header, user_id)
    read_on: list[bool] = []
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_think_then_answer(read_on))):
        _stream_and_hang_up(live_server.url, key, _THINK_HARD)
        row = _wait_for_row(db_session_factory, user_id)
    assert read_on == [True]
    assert (row.status, row.stream_cut_by, row.completion_tokens) == ("error", "client", 50_001)
    # $0.0001 of prompt and $2.00004 of output at $40/M, which the provider bills.
    assert _wait_for_spend(db_session_factory, user_id, Decimal("2.00014")) == Decimal("2.00014")


def test_a_reasoning_stream_whose_usage_does_not_arrive_in_time_pays_its_hold(
    client: TestClient,
    master_key_header: dict[str, str],
    live_server: Any,
    db_session_factory: Callable[[], Session],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "stream_abandoned_usage_wait_seconds", 0.5)
    _catalogued(monkeypatch, True)
    _price_per_token(client, master_key_header)
    user_id = "left-reasoning-without-usage"
    key = _live_user(client, master_key_header, user_id)
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_think_then_answer([]))):
        _stream_and_hang_up(live_server.url, key, _THINK_HARD)
        row = _wait_for_row(db_session_factory, user_id)
    # The row records only what the provider reported, which was nothing; the hold is charged beside it.
    assert (row.status, row.stream_cut_by, row.completion_tokens or 0) == ("incomplete", "client", 0)
    # 60,000 output tokens at $40/M, plus the prompt's estimate.
    assert _wait_for_spend(db_session_factory, user_id, Decimal("2.40"), at_least=True) >= Decimal("2.40")


def test_hanging_up_on_a_model_that_does_not_reason_closes_the_stream_and_bills_what_it_streamed(
    client: TestClient,
    master_key_header: dict[str, str],
    live_server: Any,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _catalogued(monkeypatch, False)
    _price_per_token(client, master_key_header)
    user_id = "left-without-reasoning"
    key = _live_user(client, master_key_header, user_id)
    read_on: list[bool] = []
    with patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=_think_then_answer(read_on))):
        _stream_and_hang_up(live_server.url, key, _THINK_HARD)
        row = _wait_for_row(db_session_factory, user_id)
        # Past the provider's pause, so a read on would have got there.
        time.sleep(3.5)
    assert read_on == []
    # The prompt's estimate and the one visible character, never the output limit.
    assert (row.status, row.stream_cut_by, row.completion_tokens) == ("incomplete", "client", 1)
    one_token = Decimal("0.00004")
    spend = _wait_for_spend(db_session_factory, user_id, one_token, at_least=True)
    assert one_token <= spend < Decimal("0.001")
