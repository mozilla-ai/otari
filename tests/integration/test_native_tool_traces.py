"""Provider-neutral native observations through real dispatch and PostgreSQL storage."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.types.completion import ChatCompletionChunk
from any_llm.types.messages import MessageStreamEvent
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.responses import ResponseCompletedEvent, ResponseOutputItemAddedEvent, ResponseOutputItemDoneEvent
from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT, REQUEST_ID_HEADER, TRACE_CONTENT_HEADER, GatewayConfig
from gateway.core.usage import GatewayUsage
from gateway.models.api_keys import APIKey
from gateway.models.routing import RoutingConfig
from gateway.models.tenancy import DashboardSession, Workspace
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.secret_box import generate_secret_key
from gateway.services.traces import NativeToolLimits, NativeToolObservation, _native_tools

from .conftest import declared_test_providers, shared_test_config
from .test_request_traces import _FAILING_ENDPOINTS, _chunks, _completion, _message, _wait_for_spans
from .test_routed_trace_content import _member_key
from .test_routed_trace_content import routed as routed
from .test_trace_read_api import _identity
from .test_web_tools_per_attempt import _events, _fake_web_search_backends, _responses_reply, _Seen


@pytest.fixture(scope="module")
def trace_key() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
        yield


@pytest.fixture(scope="module")
def test_config(postgres_url: str, trace_key: None) -> GatewayConfig:
    config = shared_test_config(postgres_url, declared_test_providers())
    config.trace_content_enabled = True
    config.trace_content_tool_output = True
    config.search_tools = {"fake-search": {"provider": "fake"}}
    config.web_search_default_tool = "fake-search"
    config.routing = RoutingConfig.model_validate(
        {
            "policies": {
                "native-fallback": {
                    "select": [{"default": "gemini:gemini-2.5-flash"}],
                    "on_failure": ["openai:gpt-4o-mini"],
                }
            }
        }
    )
    return config


class _Accumulator:
    def __init__(self, extractor: "_Extractor") -> None:
        self.extractor = extractor
        self.seen = False
        self.identity = "native-fixture"

    def feed(self, event: object) -> None:
        carrier = getattr(event, "message", None) or getattr(event, "response", None) or event
        identity = getattr(carrier, "id", None)
        if isinstance(identity, str):
            self.identity = identity
        self.seen |= (
            getattr(event, "type", None) in ("message_stop", "response.completed")
            or getattr(event, "usage", None) is not None
        )

    def finalize(self) -> Sequence[NativeToolObservation]:
        return self.extractor.observations(self.identity) if self.seen else ()


class _Extractor:
    count = 1

    def __init__(self, provider: str, limits: NativeToolLimits) -> None:
        self.provider = provider
        self.limits = limits

    def observations(self, identity: str = "native-fixture") -> Sequence[NativeToolObservation]:
        return [
            NativeToolObservation(
                f"{identity}-{index}",
                self.provider,
                "web_search",
                index,
                outcome="ok",
                input="private fixture query",
                output="https://fixture.test/result",
            )
            for index in range(self.count)
        ]

    def extract(self, response: object) -> Sequence[NativeToolObservation]:
        identity = getattr(response, "id", None)
        return self.observations(identity) if isinstance(identity, str) else ()

    def accumulator(self) -> _Accumulator:
        return _Accumulator(self)


@pytest.fixture(autouse=True)
def stub_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _native_tools,
        "_FACTORIES",
        {
            provider: (lambda limits, provider=provider: _Extractor(provider, limits))
            for provider in ("gemini", "anthropic", "openai")
        },
    )


def _reply(endpoint: str) -> Any:
    return {"chat": _completion, "messages": _message, "responses": _responses_reply}[endpoint]()


async def _stream(endpoint: str) -> AsyncIterator[Any]:
    if endpoint == "messages":
        async for event in _events("hi"):
            yield event
    elif endpoint == "responses":
        yield ResponseCompletedEvent(type="response.completed", sequence_number=0, response=_responses_reply())
    else:
        for chat_event in _chunks():
            yield chat_event


def _round_streams(endpoint: str, first: Any, last: Any) -> tuple[list[Any], list[Any]]:
    if endpoint == "chat":

        def chunk(reply: Any, *, tool: bool) -> ChatCompletionChunk:
            delta = (
                {"tool_calls": [{"index": 0, **reply.choices[0].message.tool_calls[0].model_dump()}]}
                if tool
                else {"content": "hi"}
            )
            return ChatCompletionChunk.model_validate(
                {
                    "id": reply.id,
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": reply.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls" if tool else "stop"}],
                    "usage": reply.usage.model_dump(),
                }
            )

        return [chunk(first, tool=True)], [chunk(last, tool=False)]
    if endpoint == "responses":
        item = first.output[0].model_copy(update={"id": "gateway-item"})
        return [
            ResponseOutputItemAddedEvent(
                type="response.output_item.added", output_index=0, sequence_number=0, item=item
            ),
            ResponseOutputItemDoneEvent(type="response.output_item.done", output_index=0, sequence_number=1, item=item),
            ResponseCompletedEvent(type="response.completed", sequence_number=2, response=first),
        ], [ResponseCompletedEvent(type="response.completed", sequence_number=3, response=last)]
    adapter: TypeAdapter[Any] = TypeAdapter(MessageStreamEvent)

    def message_events(reply: Any, *, tool: bool) -> list[Any]:
        start = reply.model_dump()
        start.update(content=[], stop_reason=None)
        events: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
        if tool:
            events += [
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "gateway-call", "name": "web_search", "input": {}},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"query":"fixture"}'},
                },
                {"type": "content_block_stop", "index": 0},
            ]
        events += [
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use" if tool else "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
            {"type": "message_stop"},
        ]
        return [adapter.validate_python(event) for event in events]

    return message_events(first, tool=True), message_events(last, tool=False)


@pytest.mark.parametrize("endpoint", ["chat", "messages", "responses"])
@pytest.mark.parametrize("streamed", [False, True])
def test_native_search_references_the_actual_settled_model_span(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    endpoint: str,
    streamed: bool,
) -> None:
    path, target, body = _FAILING_ENDPOINTS[endpoint]

    async def provider(**_: Any) -> Any:
        return _stream(endpoint) if streamed else _reply(endpoint)

    with patch(target, side_effect=provider):
        response = client.post(f"{API_ROOT}/{path}", json={**body, "stream": streamed}, headers=api_key_header)
    assert response.status_code == 200, response.text
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 3)
    [native] = [span for span in spans if span.tool_type == "provider"]
    [model] = [span for span in spans if span.kind == "llm"]
    with db_session_factory() as session:
        [row] = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    assert native.parent_span_id == model.span_id == row.id
    assert native.provider == body["model"].split(":")[0]
    assert all(
        value is None for value in (native.start_time, native.end_time, native.duration_ms, native.cost_snapshot)
    )
    assert model.cost_snapshot == row.cost
    assert native.content_sealed is None
    assert "private fixture" not in repr((native.attributes, native.name, native.error_class, native.tool_call_id))


@pytest.mark.parametrize("request_keeps", [False, True])
@pytest.mark.parametrize("output_keeps", [False, True])
@pytest.mark.parametrize("policy", ["enabled", "deployment-off", "workspace-off", "workspace-output-off"])
def test_native_content_uses_the_existing_request_and_output_controls(
    client: TestClient,
    routed: Any,
    monkeypatch: pytest.MonkeyPatch,
    request_keeps: bool,
    output_keeps: bool,
    policy: str,
) -> None:
    writer, headers, workspace_keeps, config = routed
    monkeypatch.setattr(config, "trace_content_tool_output", output_keeps)
    monkeypatch.setattr(config, "trace_content_enabled", policy != "deployment-off")
    workspace_keeps(policy != "workspace-off", tool_output=policy != "workspace-output-off")
    with patch("gateway.api.routes.chat.acompletion", return_value=_completion()):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json=_FAILING_ENDPOINTS["chat"][2],
            headers=headers | ({TRACE_CONTENT_HEADER: "keep"} if request_keeps else {}),
        )
    assert response.status_code == 200, response.text
    [write] = writer.writes
    [native] = [span for span in write.spans if span.tool_type == "provider"]
    keeps = request_keeps and policy not in ("deployment-off", "workspace-off")
    expected = {"tool.input": "private fixture query"} if keeps else {}
    if keeps and output_keeps and policy != "workspace-output-off":
        expected["tool.output"] = "https://fixture.test/result"
    assert native.content == expected


@pytest.mark.parametrize("evidence_count", [0, 1, 7])
def test_observations_do_not_reconcile_provider_billing_or_budget_counters(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    evidence_count: int,
) -> None:
    budget = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 100, "token_limit": 100000, "request_limit": 100},
        headers=master_key_header,
    )
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "native-accounting", "budget_id": budget.json()["budget_id"]},
        headers=master_key_header,
    )
    assert user.status_code == 200, user.text
    key = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "native-accounting", "user_id": "native-accounting"},
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    pricing = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o-mini",
            "input_price_per_million": 0,
            "output_price_per_million": 0,
            "effective_at": "2020-01-01T00:00:00Z",
        },
        headers=master_key_header,
    )
    assert pricing.status_code == 200, pricing.text
    tool_price = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:web_search",
            "rates": {"text": {"input": {"price": 0.01, "unit": "request"}}},
            "effective_at": "2020-01-01T00:00:00Z",
        },
        headers=master_key_header,
    )
    assert tool_price.status_code == 200, tool_price.text
    config = cast(FastAPI, client.app).state.config
    monkeypatch.setattr(config, "trace_max_spans_per_request", 3)
    monkeypatch.setattr(_Extractor, "count", evidence_count)
    headers = {"Otari-Key": f"Bearer {key.json()['key']}"}
    response_payload = _completion().model_copy(
        update={"usage": GatewayUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, provider_web_searches=2)}
    )
    snapshots = []
    budgets = []
    for enabled in (False, True):
        monkeypatch.setattr(config, "trace_capture_enabled", enabled)
        with patch("gateway.api.routes.chat.acompletion", return_value=response_payload.model_copy(deep=True)):
            response = client.post(
                f"{API_ROOT}/chat/completions",
                json={"model": "openai:gpt-4o-mini", "messages": [{"role": "user", "content": "fixture"}]},
                headers=headers,
            )
        assert response.status_code == 200, response.text
        request_id = response.headers[REQUEST_ID_HEADER]
        if enabled:
            spans = _wait_for_spans(db_session_factory, request_id, 2 + min(evidence_count, 2))
            assert len([span for span in spans if span.tool_type == "provider"]) == min(evidence_count, 2)
        with db_session_factory() as session:
            [row] = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
            snapshots.append(
                (
                    row.cost,
                    row.tool_cost,
                    row.prompt_tokens,
                    row.completion_tokens,
                    row.total_tokens,
                    row.billing_meters,
                    row.pricing_breakdown,
                )
            )
            owner = session.get(User, "native-accounting")
            assert owner is not None
            budgets.append(
                (
                    owner.spend,
                    owner.current_tokens,
                    owner.current_requests,
                    owner.reserved,
                    owner.reserved_tokens,
                    owner.reserved_requests,
                )
            )
    assert snapshots[0] == snapshots[1]
    assert snapshots[0][:2] == (Decimal("0.02"), Decimal("0.02"))
    assert budgets[0] == (Decimal("0.02"), 15, 1, Decimal(0), 0, 0)
    assert budgets[1] == (Decimal("0.04"), 30, 2, Decimal(0), 0, 0)


def test_native_content_is_encrypted_private_shareable_and_erasable(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    headers, workspace_keeps = _member_key(client, master_key_header, db_session_factory)
    workspace_keeps(True)
    with patch("gateway.api.routes.chat.acompletion", return_value=_completion()):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json=_FAILING_ENDPOINTS["chat"][2],
            headers=headers | {TRACE_CONTENT_HEADER: "keep"},
        )
    assert response.status_code == 200, response.text
    trace_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, trace_id, 3)
    [native] = [span for span in spans if span.tool_type == "provider"]
    assert native.content_sealed
    assert "private fixture" not in native.content_sealed
    operator = client.get(f"{API_ROOT}/traces/{trace_id}", headers=master_key_header)
    assert operator.status_code == 200, operator.text
    [hidden] = [span for span in operator.json()["spans"] if span["tool_type"] == "provider"]
    assert hidden["content"] == {} and hidden["content_private"]
    owner_token = "otari-sess-native-owner"
    with db_session_factory() as session:
        key = session.scalars(select(APIKey).where(APIKey.key_name == "routed-content")).one()
        assert key.user_id is not None
        workspace_id = key.workspace_id
        workspace = session.get(Workspace, workspace_id)
        assert workspace is not None
        session.add(
            DashboardSession(
                token_hash=hash_session_token(owner_token),
                user_id=uuid.UUID(key.user_id),
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        session.commit()
        admin_token = _identity(
            session, email="native-admin@example.test", organization_id=workspace.organization_id, role="admin"
        )
    path = f"{API_ROOT}/organizations/me/traces/{trace_id}"

    def detail(token: str) -> dict[str, Any]:
        client.cookies.set(SESSION_COOKIE_NAME, token)
        try:
            read = client.get(path)
            assert read.status_code == 200, read.text
            [tool] = [span for span in read.json()["spans"] if span["tool_type"] == "provider"]
            return cast(dict[str, Any], tool)
        finally:
            client.cookies.clear()

    expected = {"tool.input": "private fixture query", "tool.output": "https://fixture.test/result"}
    assert detail(owner_token)["content"] == expected
    assert detail(admin_token)["content"] == {}
    client.cookies.set(SESSION_COOKIE_NAME, owner_token)
    try:
        shared = client.post(f"{path}/shares", json={"audience": "organization_admins"})
        assert shared.status_code == 201, shared.text
    finally:
        client.cookies.clear()
    assert detail(admin_token)["content"] == expected
    client.cookies.set(SESSION_COOKIE_NAME, owner_token)
    try:
        erased = client.delete(f"{API_ROOT}/workspaces/{workspace_id}/trace-content")
        assert erased.status_code in (200, 204), erased.text
    finally:
        client.cookies.clear()
    assert detail(owner_token)["content"] == {}
    assert detail(admin_token)["content"] == {}


@pytest.mark.parametrize("streamed", [False, True])
def test_fallback_searches_stay_on_their_own_settlement_rows(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    streamed: bool,
) -> None:
    rejected = _completion().model_copy(update={"choices": [], "id": "rejected-search"})
    calls = []

    async def stream_provider(**_: Any) -> Any:
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("fixture failure before evidence")
        return _stream("chat")

    with patch(
        "gateway.api.routes.chat.acompletion", side_effect=stream_provider if streamed else [rejected, _completion()]
    ):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "native-fallback", "stream": streamed, "messages": [{"role": "user", "content": "fixture"}]},
            headers=api_key_header,
        )
    assert response.status_code == 200, response.text
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 4 if streamed else 5)
    tools = [span for span in spans if span.tool_type == "provider"]
    with db_session_factory() as session:
        rows = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    assert len(rows) == 2
    assert len(tools) == (1 if streamed else 2)
    assert {span.parent_span_id for span in tools} == {
        row.id for row in rows if not streamed or row.status == "success"
    }
    for tool in tools:
        [row] = [row for row in rows if row.id == tool.parent_span_id]
        assert tool.provider == row.provider
    assert {row.status for row in rows} == {"absorbed", "success"}


@pytest.mark.parametrize("endpoint", ["chat", "messages", "responses"])
@pytest.mark.parametrize("streamed", [False, True])
def test_hidden_round_searches_share_one_settled_model_span(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    endpoint: str,
    streamed: bool,
) -> None:
    from any_llm.types.completion import ChatCompletionMessageFunctionToolCall
    from any_llm.types.messages import ToolUseBlock
    from openai.types.chat.chat_completion_message_function_tool_call import Function
    from openai.types.responses import ResponseFunctionToolCall

    first = _reply(endpoint)
    first.id = "loop-first"
    last = _reply(endpoint)
    last.id = "loop-last"
    if endpoint == "chat":
        first.choices[0].finish_reason = "tool_calls"
        first.choices[0].message.tool_calls = [
            ChatCompletionMessageFunctionToolCall(
                id="gateway-call",
                type="function",
                function=Function(name="web_search", arguments='{"query":"fixture"}'),
            )
        ]
        target = "gateway.services.mcp_loop.acompletion"
    elif endpoint == "messages":
        first.stop_reason = "tool_use"
        first.content = [
            ToolUseBlock(type="tool_use", id="gateway-call", name="web_search", input={"query": "fixture"})
        ]
        target = "gateway.services.mcp_loop_messages.amessages"
    else:
        first.output = [
            ResponseFunctionToolCall(
                type="function_call", call_id="gateway-call", name="web_search", arguments='{"query":"fixture"}'
            )
        ]
        target = "gateway.services.mcp_loop_responses.aresponses"
    path, _, body = _FAILING_ENDPOINTS[endpoint]
    seen = _Seen()
    if streamed:
        event_rounds = iter(_round_streams(endpoint, first, last))

        async def provider(**_: Any) -> Any:
            async def events() -> AsyncIterator[Any]:
                for event in next(event_rounds):
                    yield event

            return events()

        effect: Any = provider
    else:
        effect = [first, last]
    with (
        patch(target, side_effect=effect),
        patch("gateway.api.routes._pipeline.build_web_search_backends", new=_fake_web_search_backends(seen)),
    ):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={**body, "stream": streamed, "tools": [{"type": "otari_web_search"}]},
            headers=api_key_header,
        )
    assert response.status_code == 200, response.text
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 4)
    tools = [span for span in spans if span.tool_type == "provider"]
    models = [span for span in spans if span.kind == "llm"]
    with db_session_factory() as session:
        rows = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    assert len(models) == len(rows) == 1
    assert [span.parent_span_id for span in tools] == [rows[0].id, rows[0].id]
    assert sorted((span.attributes or {})["otari.tool.ordinal"] for span in tools) == [0, 1]
    assert sorted((span.attributes or {})["otari.tool_loop.round"] for span in tools) == [1, 2]
    assert len(seen.web_backends) == 1
    assert len(seen.web_backends[0].calls) == 1


def test_erasure_generation_refuses_content_from_an_in_flight_native_capture(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    headers, workspace_keeps = _member_key(client, master_key_header, db_session_factory)
    workspace_keeps(True)
    with db_session_factory() as session:
        workspace_id = session.scalars(select(APIKey.workspace_id).where(APIKey.key_name == "routed-content")).one()

    async def provider(**_: Any) -> Any:
        erased = await asyncio.to_thread(
            client.delete, f"{API_ROOT}/workspaces/{workspace_id}/trace-content", headers=master_key_header
        )
        assert erased.status_code in (200, 204), erased.text
        return _completion()

    with patch("gateway.api.routes.chat.acompletion", side_effect=provider):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json=_FAILING_ENDPOINTS["chat"][2],
            headers=headers | {TRACE_CONTENT_HEADER: "keep"},
        )
    assert response.status_code == 200, response.text
    spans = _wait_for_spans(db_session_factory, response.headers[REQUEST_ID_HEADER], 3)
    [native] = [span for span in spans if span.tool_type == "provider"]
    assert native.content_sealed is None
