"""Provider-neutral native observations through real dispatch and PostgreSQL storage."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm.types.completion import ChatCompletionChunk
from any_llm.types.messages import MessageResponse, MessageStreamEvent
from any_llm.types.responses import Response, ResponseStreamEvent
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.responses import ResponseCompletedEvent, ResponseOutputItemAddedEvent, ResponseOutputItemDoneEvent
from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, REQUEST_ID_HEADER, TRACE_CONTENT_HEADER, GatewayConfig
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

_PRODUCTION_FACTORIES = dict(_native_tools._FACTORIES)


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
                },
                "native-openai-fallback": {
                    "select": [{"default": "openai:gpt-4o-mini"}],
                    "on_failure": ["anthropic:claude-3-5-sonnet"],
                },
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


@pytest.fixture
def native_registry(stub_registry: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_tools, "_FACTORIES", _PRODUCTION_FACTORIES)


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
@pytest.mark.parametrize("provider_case", ["stub", "anthropic", "openai", "openai-messages"])
def test_observations_do_not_reconcile_provider_billing_or_budget_counters(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    evidence_count: int,
    provider_case: str,
) -> None:
    native = provider_case == "anthropic"
    provider_name = "anthropic" if native else "openai"
    model_name = "anthropic:claude-3-5-sonnet" if native else "openai:gpt-4o-mini"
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
            "model_key": model_name,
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
            "model_key": f"{provider_name}:web_search",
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
    response_payload: Any = _completion().model_copy(
        update={"usage": GatewayUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, provider_web_searches=2)}
    )
    path, target, request_body = _FAILING_ENDPOINTS["chat"]
    if native:
        monkeypatch.setattr(_native_tools, "_FACTORIES", _PRODUCTION_FACTORIES)
        data = _anthropic_reply("search").model_dump()
        invocation, result = data["content"][:2]
        data["content"] = [
            block
            for index in range(evidence_count)
            for block in (dict(invocation, id=f"search-{index}"), dict(result, tool_use_id=f"search-{index}"))
        ] + [{"type": "text", "text": "hi"}]
        response_payload = MessageResponse.model_validate(data)
        path, target, request_body = _FAILING_ENDPOINTS["messages"]
    elif provider_case in ("openai", "openai-messages"):
        monkeypatch.setattr(_native_tools, "_FACTORIES", _PRODUCTION_FACTORIES)
        data = _openai_reply("search").model_dump()
        invocation = data["output"][0]
        data["output"] = [dict(invocation, id=f"search-{index}") for index in range(evidence_count)] + data["output"][
            1:
        ]
        data["usage"].update(
            input_tokens=10, output_tokens=5, total_tokens=15, tool_usage={"web_search": {"num_requests": 2}}
        )
        response_payload = Response.model_validate(data)
        path, target, request_body = _FAILING_ENDPOINTS["responses"]
        if provider_case == "openai-messages":
            monkeypatch.setitem(config.providers, "openai", {**config.providers["openai"], "messages_api": "responses"})
            path, _, request_body = _FAILING_ENDPOINTS["messages"]
            target = "gateway.services.inference._messages_responses_bridge.aresponses"
    snapshots = []
    budgets = []
    for enabled in (False, True):
        monkeypatch.setattr(config, "trace_capture_enabled", enabled)
        with patch(target, return_value=response_payload.model_copy(deep=True)):
            response = client.post(
                f"{API_ROOT}/{path}",
                json={**request_body, "model": model_name},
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
    if provider_case != "openai-messages":
        assert snapshots[0][:2] == (Decimal("0.02"), Decimal("0.02"))
    baseline_cost = snapshots[0][0]
    assert isinstance(baseline_cost, Decimal)
    assert budgets[0] == (baseline_cost, 15, 1, Decimal(0), 0, 0)
    assert budgets[1] == (baseline_cost * 2, 30, 2, Decimal(0), 0, 0)


@pytest.mark.parametrize("provider_case", ["anthropic", "openai"])
def test_a_trace_read_shows_each_billed_search_its_settled_rate(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    provider_case: str,
) -> None:
    """Anthropic bills each search a node shows; an OpenAI node may be a free page action, so only its line shows."""
    monkeypatch.setattr(_native_tools, "_FACTORIES", _PRODUCTION_FACTORIES)
    model_name = "anthropic:claude-3-5-sonnet" if provider_case == "anthropic" else "openai:gpt-4o-mini"
    for model_key, rates in (
        (model_name, {"input_price_per_million": 0, "output_price_per_million": 0}),
        (f"{provider_case}:web_search", {"rates": {"text": {"input": {"price": 0.01, "unit": "request"}}}}),
    ):
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": model_key, **rates, "effective_at": "2020-01-01T00:00:00Z"},
            headers=master_key_header,
        )
        assert priced.status_code == 200, priced.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "search-charge"}, headers=master_key_header)
    assert key.status_code == 200, key.text
    if provider_case == "anthropic":
        data = _anthropic_reply("search").model_dump()
        invocation, result = data["content"][:2]
        data["content"] = [
            block
            for index in range(2)
            for block in (dict(invocation, id=f"search-{index}"), dict(result, tool_use_id=f"search-{index}"))
        ] + [{"type": "text", "text": "hi"}]
        payload: Any = MessageResponse.model_validate(data)
        path, target, body = _FAILING_ENDPOINTS["messages"]
    else:
        data = _openai_reply("search").model_dump()
        invocation = data["output"][0]
        data["output"] = [dict(invocation, id=f"search-{index}") for index in range(2)] + data["output"][1:]
        data["usage"].update(
            input_tokens=10, output_tokens=5, total_tokens=15, tool_usage={"web_search": {"num_requests": 2}}
        )
        payload = Response.model_validate(data)
        path, target, body = _FAILING_ENDPOINTS["responses"]
    with patch(target, return_value=payload):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={**body, "model": model_name},
            headers={API_KEY_HEADER: f"Bearer {key.json()['key']}"},
        )
    assert response.status_code == 200, response.text
    trace_id = response.headers[REQUEST_ID_HEADER]
    _wait_for_spans(db_session_factory, trace_id, 4)

    read = client.get(f"{API_ROOT}/traces/{trace_id}", headers=master_key_header)

    assert read.status_code == 200, read.text
    spans = read.json()["spans"]
    [model] = [span for span in spans if span["kind"] == "llm"]
    assert model["search_charge_lines"] == [
        {
            "label": f"{provider_case}:web_search",
            "units": 2,
            "cost": pytest.approx(0.02),
            "per": "search",
            "rate_priced": True,
            "estimate": False,
        }
    ]
    expected = (
        {"amount": pytest.approx(0.01), "label": "anthropic:web_search", "basis": "settled_rate"}
        if provider_case == "anthropic"
        else None
    )
    assert [span["search_charge"] for span in spans if span["tool_type"] == "provider"] == [expected, expected]
    assert model["cost"] == pytest.approx(0.02)


@pytest.mark.parametrize("provider_case", ["stub", "openai"])
def test_native_content_is_encrypted_private_shareable_and_erasable(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    provider_case: str,
) -> None:
    headers, workspace_keeps = _member_key(client, master_key_header, db_session_factory)
    workspace_keeps(True)
    path, target, body = _FAILING_ENDPOINTS["chat"]
    payload: Any = _completion()
    expected = {"tool.input": "private fixture query", "tool.output": "https://fixture.test/result"}
    if provider_case == "openai":
        monkeypatch.setattr(_native_tools, "_FACTORIES", _PRODUCTION_FACTORIES)
        config = cast(FastAPI, client.app).state.config
        monkeypatch.setitem(config.providers, "openai", {**config.providers["openai"], "messages_api": "responses"})
        path, _, body = _FAILING_ENDPOINTS["messages"]
        body = {**body, "model": "openai:gpt-4o-mini"}
        target = "gateway.services.inference._messages_responses_bridge.aresponses"
        payload = _openai_reply("private-search")
        expected = {
            "tool.input": json.dumps({"type": "search", "query": "fixture query"}),
            "tool.output": json.dumps([{"title": "Fixture", "url": "https://example.test"}]),
        }
    with patch(target, return_value=payload):
        response = client.post(
            f"{API_ROOT}/{path}",
            json=body,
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


def _anthropic_reply(identity: str, *, gateway: bool = False) -> MessageResponse:
    data = _message().model_dump()
    data.update(id=f"message-{identity}", model="claude-3-5-sonnet")
    content = json.loads((Path(__file__).parents[1] / "fixtures/native_tools/anthropic/response.json").read_text())[
        "content"
    ]
    content[0]["id"] = content[1]["tool_use_id"] = identity
    content.append({"type": "text", "text": "hi"})
    if gateway:
        content.append({"type": "tool_use", "id": "gateway-call", "name": "web_search", "input": {"query": "fixture"}})
        data["stop_reason"] = "tool_use"
    data["content"] = content
    data["usage"]["server_tool_use"] = {"web_search_requests": 2, "web_fetch_requests": 0}
    return MessageResponse.model_validate(data)


def _anthropic_events(reply: MessageResponse) -> list[MessageStreamEvent]:
    adapter: TypeAdapter[MessageStreamEvent] = TypeAdapter(MessageStreamEvent)
    start = reply.model_dump()
    # Anthropic names the container on message_delta, never on message_start.
    start.update(content=[], stop_reason=None, container=None)
    start["usage"]["output_tokens"] = 0
    events: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    for index, block in enumerate(reply.content):
        data = block.model_dump()
        original = dict(data)
        if data["type"] in ("tool_use", "server_tool_use"):
            data["input"] = {}
        elif data["type"] == "text":
            data["text"] = ""
        events.append({"type": "content_block_start", "index": index, "content_block": data})
        if data["type"] in ("tool_use", "server_tool_use"):
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(original["input"])},
                }
            )
        elif data["type"] == "text":
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "text_delta", "text": original["text"]},
                }
            )
        events.append({"type": "content_block_stop", "index": index, "content_block": original})
    events.extend(
        [
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": reply.stop_reason,
                    "stop_sequence": None,
                    "container": reply.container.model_dump() if reply.container is not None else None,
                },
                "usage": {"output_tokens": 5},
            },
            {"type": "message_stop", "message": reply.model_dump()},
        ]
    )
    return [adapter.validate_python(event) for event in events]


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("capture_enabled", [False, True], ids=["without-capture", "with-capture"])
def test_anthropic_messages_capture_covers_direct_calls_and_tool_rounds(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    monkeypatch: pytest.MonkeyPatch,
    streamed: bool,
    loop: bool,
    capture_enabled: bool,
) -> None:
    from gateway.services.tools._web_search._backend import _Searched

    if not capture_enabled:
        monkeypatch.setattr(_native_tools, "_FACTORIES", {})
    replies = [_anthropic_reply("first", gateway=loop)]
    if loop:
        replies.append(_anthropic_reply("last"))
    rounds = iter(replies)
    calls: list[dict[str, Any]] = []

    async def provider(**kwargs: Any) -> Any:
        calls.append(kwargs)
        reply = next(rounds)
        if streamed:

            async def events() -> AsyncIterator[Any]:
                for event in _anthropic_events(reply):
                    yield event

            return events()
        return reply

    target = "gateway.services.mcp_loop_messages.amessages" if loop else _FAILING_ENDPOINTS["messages"][1]
    path, _, body = _FAILING_ENDPOINTS["messages"]
    body = {**body, "model": "anthropic:claude-3-5-sonnet", "stream": streamed}
    if loop:
        body["tools"] = [{"type": "otari_web_search"}]
    gateway_calls: list[dict[str, Any]] = []

    async def search(_self: Any, arguments: dict[str, Any]) -> _Searched:
        gateway_calls.append(arguments)
        return _Searched("fixture gateway result", Decimal(0))

    with (
        patch(target, side_effect=provider),
        patch("gateway.services.tools._web_search._backend.WebSearchBackend._call", new=search),
    ):
        response = client.post(f"{API_ROOT}/{path}", json=body, headers=api_key_header)
    assert response.status_code == 200, response.text
    spans = _wait_for_spans(db_session_factory, response.headers[REQUEST_ID_HEADER], 2)
    native = [span for span in spans if span.tool_type == "provider"]
    assert len(native) == ((2 if loop else 1) if capture_enabled else 0)
    with db_session_factory() as session:
        [row] = list(
            session.scalars(select(UsageLog).where(UsageLog.request_group_id == response.headers[REQUEST_ID_HEADER]))
        )
    assert all(span.parent_span_id == row.id and span.provider == "anthropic" for span in native)
    assert len(calls) == (2 if loop else 1)
    assert sorted((span.attributes or {})["otari.tool.ordinal"] for span in native) == list(range(len(native)))
    if loop:
        assert len(gateway_calls) == 1
        if capture_enabled:
            assert sorted((span.attributes or {})["otari.tool_loop.round"] for span in native) == [1, 2]
        assert len([span for span in spans if span.kind == "tool" and span.tool_type != "provider"]) == 1


_ANTHROPIC_SEARCH = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 2,
    "allowed_domains": ["example.com"],
}


def _anthropic_chat(reply: MessageResponse, *, streamed: bool) -> Any:
    """``reply`` as any-llm's Anthropic provider hands it to a Chat Completions caller."""
    from anthropic.lib.streaming import MessageStreamEvent as AnthropicStreamEvent
    from anthropic.types import Message
    from any_llm.providers.anthropic import AnthropicProvider
    from any_llm.providers.anthropic.utils import _convert_response

    if not streamed:
        return _convert_response(Message.model_validate(reply.model_dump()))
    # The parsed events the Anthropic SDK's stream helper yields to any-llm.
    adapter: TypeAdapter[Any] = TypeAdapter(AnthropicStreamEvent)
    # One block state per stream, as the provider keeps it.
    open_blocks: dict[int, Any] = {}

    async def chunks() -> AsyncIterator[Any]:
        for event in _anthropic_events(reply):
            yield AnthropicProvider._convert_completion_chunk_response(
                adapter.validate_python(event.model_dump()), model_id=reply.model, open_blocks=open_blocks
            )

    return chunks()


def _settlement(row: UsageLog) -> tuple[Any, ...]:
    return (
        row.status,
        row.provider,
        row.model,
        row.cost,
        row.tool_cost,
        row.prompt_tokens,
        row.completion_tokens,
        row.total_tokens,
        row.billing_meters,
        row.pricing_breakdown,
    )


def _stable(value: Any) -> Any:
    if isinstance(value, list):
        return [_stable(item) for item in value]
    if isinstance(value, dict):
        return {key: _stable(item) for key, item in value.items() if key not in ("created_at", "created")}
    return value


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
def test_anthropic_chat_and_bridge_capture_searches_without_changing_the_answer_or_settlement(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    streamed: bool,
) -> None:
    from anthropic.resources.messages import AsyncMessages
    from anthropic.types import Message

    from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE
    from gateway.services.pricing_service import configure_default_pricing

    configure_default_pricing(True)
    config = cast(FastAPI, client.app).state.config
    answers = []
    settlements = []
    native_spans = []
    calls: list[dict[str, Any]] = []

    async def create(_self: Any, **kwargs: Any) -> Message:
        calls.append(kwargs)
        return Message.model_validate(_anthropic_reply("fixture").model_dump())

    @asynccontextmanager
    async def stream_messages(_self: Any, **kwargs: Any) -> AsyncIterator[AsyncIterator[MessageStreamEvent]]:
        calls.append(kwargs)

        async def events() -> AsyncIterator[MessageStreamEvent]:
            for event in _anthropic_events(_anthropic_reply("fixture")):
                yield event

        yield events()

    path, _, body = _FAILING_ENDPOINTS[endpoint]
    for enabled in (False, True):
        monkeypatch.setattr(config, "trace_capture_enabled", enabled)
        identities = iter(range(100))
        with (
            patch.object(AsyncMessages, "create", new=create),
            patch.object(AsyncMessages, "stream", new=stream_messages),
            patch("gateway.api.routes._pipeline.build_web_search_backends") as gateway_search,
            patch(
                "gateway.services.inference._responses_bridge._new_id",
                side_effect=lambda prefix: f"{prefix}_fixture_{next(identities)}",
            ),
        ):
            response = client.post(
                f"{API_ROOT}/{path}",
                json={
                    **body,
                    "model": "anthropic:claude-3-5-sonnet",
                    "stream": streamed,
                    "tools": [_ANTHROPIC_SEARCH],
                },
                headers={**api_key_header, "Otari-Web-Search": "provider"},
            )
        assert response.status_code == 200, response.text
        gateway_search.assert_not_called()
        assert calls[-1]["tools"] == [_ANTHROPIC_SEARCH]
        if streamed:
            assert ("response.completed" if endpoint == "responses" else "data: [DONE]") in response.text
        request_id = response.headers[REQUEST_ID_HEADER]
        if streamed:
            answers.append(
                [
                    _stable(json.loads(line[6:])) if line.startswith("data: ") and line != "data: [DONE]" else line
                    for line in response.text.splitlines()
                ]
            )
        else:
            answers.append(_stable(response.json()))
        with db_session_factory() as session:
            [row] = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
            settlements.append(_settlement(row))
            assert (row.billing_meters or {})[TOOL_METER_NAMESPACE]["web_search"]["billed"] == 2
            [search_charge] = [
                line for line in row.pricing_breakdown or [] if line.get("label") == "anthropic:web_search"
            ]
            assert search_charge["units"] == 2
            assert Decimal(str(search_charge["cost"])) == Decimal("0.02")
            assert row.tool_cost == Decimal("0.02")
            assert row.cost is not None and row.cost >= row.tool_cost
        if enabled:
            spans = _wait_for_spans(db_session_factory, request_id, 2)
            native_spans = [span for span in spans if span.tool_type == "provider"]
            assert [(span.parent_span_id, span.provider) for span in native_spans] == [(row.id, "anthropic")]
            assert (native_spans[0].attributes or {})["otari.tool.ordinal"] == 0
    assert len(calls) == 2
    assert answers[0] == answers[1]
    assert settlements[0] == settlements[1]
    assert len(native_spans) == 1


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
def test_anthropic_chat_and_bridge_continue_after_a_round_with_gateway_and_native_searches(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    endpoint: str,
    streamed: bool,
) -> None:
    from gateway.services.tools._web_search._backend import _Searched

    rounds = iter([_anthropic_reply("first", gateway=True), _anthropic_reply("last")])
    calls: list[dict[str, Any]] = []

    async def provider(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return _anthropic_chat(next(rounds), streamed=streamed)

    target = (
        "gateway.services.mcp_loop.acompletion"
        if endpoint == "chat"
        else "gateway.services.inference._responses_bridge.acompletion"
    )
    path, _, body = _FAILING_ENDPOINTS[endpoint]
    gateway_calls: list[dict[str, Any]] = []

    async def search(_self: Any, arguments: dict[str, Any]) -> _Searched:
        gateway_calls.append(arguments)
        return _Searched("fixture gateway result", Decimal(0))

    with (
        patch(target, side_effect=provider),
        patch("gateway.services.tools._web_search._backend.WebSearchBackend._call", new=search),
    ):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={
                **body,
                "model": "anthropic:claude-3-5-sonnet",
                "stream": streamed,
                "tools": [_ANTHROPIC_SEARCH, {"type": "otari_web_search"}],
            },
            headers={**api_key_header, "Otari-Web-Search": "provider"},
        )
    assert response.status_code == 200, response.text
    assert len(calls) == 2
    assert all(_ANTHROPIC_SEARCH in call["tools"] for call in calls)
    assert gateway_calls == [{"query": "fixture"}]
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 4)
    native = [span for span in spans if span.tool_type == "provider"]
    with db_session_factory() as session:
        [row] = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    assert all(span.parent_span_id == row.id and span.provider == "anthropic" for span in native)
    assert sorted((span.attributes or {})["otari.tool.ordinal"] for span in native) == [0, 1]
    assert sorted((span.attributes or {})["otari.tool_loop.round"] for span in native) == [1, 2]
    assert len([span for span in spans if span.kind == "tool" and span.tool_type != "provider"]) == 1


def _openai_reply(identity: str, *, gateway: bool = False) -> Response:
    data = _responses_reply().model_dump()
    native = json.loads((Path(__file__).parents[1] / "fixtures/native_tools/openai/response.json").read_text())[
        "output"
    ][0]
    native["id"] = identity
    output = [native]
    if gateway:
        output.append(
            {
                "type": "function_call",
                "id": "gateway-item",
                "call_id": "gateway-call",
                "name": "web_search",
                "arguments": '{"query":"fixture"}',
                "status": "completed",
            }
        )
    else:
        output.append(
            {
                "type": "message",
                "id": f"message-{identity}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        )
    return Response.model_validate({**data, "id": f"response-{identity}", "model": "gpt-4o-mini", "output": output})


def _openai_events(reply: Response) -> list[ResponseStreamEvent]:
    adapter: TypeAdapter[ResponseStreamEvent] = TypeAdapter(ResponseStreamEvent)
    created = reply.model_dump()
    created.update(output=[], usage=None, status="in_progress")
    events: list[dict[str, Any]] = [{"type": "response.created", "sequence_number": 0, "response": created}]
    for index, item in enumerate(reply.output):
        data = item.model_dump()
        events.append(
            {
                "type": "response.output_item.added",
                "sequence_number": len(events),
                "output_index": index,
                "item": {**data, "status": "in_progress"},
            }
        )
        events.append(
            {"type": "response.output_item.done", "sequence_number": len(events), "output_index": index, "item": data}
        )
    events.append({"type": "response.completed", "sequence_number": len(events), "response": reply.model_dump()})
    return [adapter.validate_python(event) for event in events]


@pytest.mark.parametrize("endpoint", ["responses", "messages"])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("loop", [False, True])
def test_openai_original_evidence_survives_routes_and_gateway_conversion(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    streamed: bool,
    loop: bool,
) -> None:
    from gateway.services.tools._web_search._backend import _Searched

    config = cast(FastAPI, client.app).state.config
    monkeypatch.setitem(config.providers, "openai", {**config.providers["openai"], "messages_api": "responses"})
    replies = iter([_openai_reply("first-search", gateway=loop), _openai_reply("last-search")])
    calls: list[dict[str, Any]] = []
    gateway_calls: list[dict[str, Any]] = []

    async def provider(**kwargs: Any) -> Any:
        calls.append(kwargs)
        reply = next(replies)
        if streamed:

            async def events() -> AsyncIterator[ResponseStreamEvent]:
                for event in _openai_events(reply):
                    yield event

            return events()
        return reply

    async def search(_self: Any, arguments: dict[str, Any]) -> _Searched:
        gateway_calls.append(arguments)
        return _Searched("fixture gateway result", Decimal(0))

    path, target, body = _FAILING_ENDPOINTS[endpoint]
    if endpoint == "messages":
        target = "gateway.services.inference._messages_responses_bridge.aresponses"
    elif loop:
        target = "gateway.services.mcp_loop_responses.aresponses"
    body = {**body, "model": "openai:gpt-4o-mini", "stream": streamed}
    if loop:
        body["tools"] = [{"type": "otari_web_search"}]
    with (
        patch(target, side_effect=provider),
        patch("gateway.services.tools._web_search._backend.WebSearchBackend._call", new=search),
    ):
        response = client.post(f"{API_ROOT}/{path}", json=body, headers=api_key_header)
    assert response.status_code == 200, response.text
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 3)
    native = [span for span in spans if span.tool_type == "provider"]
    with db_session_factory() as session:
        [row] = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    assert len(native) == (2 if loop else 1)
    assert all(span.parent_span_id == row.id and span.provider == "openai" for span in native)
    assert sorted((span.attributes or {})["otari.tool.ordinal"] for span in native) == list(range(len(native)))
    assert all(
        span.start_time is None and span.end_time is None and span.duration_ms is None and span.cost_snapshot is None
        for span in native
    )
    assert all("fixture query" not in repr(span.attributes) and span.content_sealed is None for span in native)
    assert len(calls) == (2 if loop else 1)
    assert all(
        "native_capture" not in kwargs and "web_search_call.action.sources" not in (kwargs.get("include") or [])
        for kwargs in calls
    )
    if loop:
        assert len(gateway_calls) == 1
        assert sorted((span.attributes or {})["otari.tool_loop.round"] for span in native) == [1, 2]
        assert len([span for span in spans if span.kind == "tool" and span.tool_type != "provider"]) == 1


@pytest.mark.parametrize("streamed", [False, True])
def test_owned_endpoint_searches_use_the_endpoints_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    monkeypatch: pytest.MonkeyPatch,
    streamed: bool,
) -> None:
    """An owned endpoint's name selects no extractor, so capture keys on the provider it resolves to."""
    monkeypatch.setattr(cast(FastAPI, client.app).state.config, "provider_endpoints_enabled", True)
    assert client.post(f"{API_ROOT}/users", json={"user_id": "owner"}, headers=master_key_header).status_code in (
        200,
        201,
    )
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "owner", "user_id": "owner"}, headers=master_key_header)
    assert key.status_code == 200, key.text
    created = client.post(
        f"{API_ROOT}/provider-endpoints",
        json={"name": "my-openai", "provider": "openai", "api_base": "https://1.1.1.1/v1", "user_id": "owner"},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text
    reply = _openai_reply("owned-search")

    async def provider(**_kwargs: Any) -> Any:
        if streamed:

            async def events() -> AsyncIterator[ResponseStreamEvent]:
                for event in _openai_events(reply):
                    yield event

            return events()
        return reply

    path, target, body = _FAILING_ENDPOINTS["responses"]
    with patch(target, side_effect=provider):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={**body, "model": "my-openai:gpt-4o-mini", "stream": streamed},
            headers={API_KEY_HEADER: f"Bearer {key.json()['key']}"},
        )
    assert response.status_code == 200, response.text
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 3)
    with db_session_factory() as session:
        [row] = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    [native] = [span for span in spans if span.tool_type == "provider"]
    assert row.provider == "my-openai"
    assert native.parent_span_id == row.id and native.provider == "openai"


@pytest.mark.parametrize("endpoint", ["responses", "messages"])
@pytest.mark.parametrize("completed", [False, True])
def test_openai_interrupted_searches_keep_their_actual_failure_parent(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    completed: bool,
) -> None:
    from .test_web_tools_per_attempt import _unavailable

    config = cast(FastAPI, client.app).state.config
    monkeypatch.setitem(config.providers, "openai", {**config.providers["openai"], "messages_api": "responses"})

    async def events() -> AsyncIterator[ResponseStreamEvent]:
        reply = _openai_reply("interrupted")
        for event in _openai_events(reply):
            yield event
            if event.type == ("response.output_item.done" if completed else "response.output_item.added"):
                raise _unavailable()

    async def provider(**_: Any) -> Any:
        return events()

    path, target, body = _FAILING_ENDPOINTS[endpoint]
    if endpoint == "messages":
        target = "gateway.services.inference._messages_responses_bridge.aresponses"
    with patch(target, side_effect=provider):
        response = client.post(
            f"{API_ROOT}/{path}", json={**body, "model": "openai:gpt-4o-mini", "stream": True}, headers=api_key_header
        )
    assert response.status_code == 200, response.text
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 3)
    with db_session_factory() as session:
        [row] = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    [native] = [span for span in spans if span.tool_type == "provider"]
    assert native.parent_span_id == row.id
    assert native.outcome == ("ok" if completed else "unknown")
    assert native.cost_snapshot is None and native.duration_ms is None


def test_openai_bridge_failure_keeps_its_search_on_the_absorbed_row(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from .test_web_tools_per_attempt import _unavailable

    config = cast(FastAPI, client.app).state.config
    monkeypatch.setitem(config.providers, "openai", {**config.providers["openai"], "messages_api": "responses"})
    monkeypatch.setattr(config, "streaming_first_chunk_hold_ms", 1000)

    async def rejected_events() -> AsyncIterator[ResponseStreamEvent]:
        item = _openai_reply("failed-search").output[0]
        yield ResponseOutputItemDoneEvent(
            type="response.output_item.done", output_index=0, sequence_number=0, item=item
        )
        raise _unavailable()

    async def rejected(**_: Any) -> Any:
        return rejected_events()

    async def winner(**_: Any) -> Any:
        async def events() -> AsyncIterator[MessageStreamEvent]:
            for event in _anthropic_events(_anthropic_reply("winner-search")):
                yield event

        return events()

    with (
        patch("gateway.services.inference._messages_responses_bridge.aresponses", side_effect=rejected),
        patch("gateway.api.routes.messages.amessages", side_effect=winner),
    ):
        response = client.post(
            f"{API_ROOT}/messages",
            json={
                "model": "native-openai-fallback",
                "messages": [{"role": "user", "content": "fixture"}],
                "max_tokens": 64,
                "stream": True,
            },
            headers=api_key_header,
        )
    assert response.status_code == 200, response.text
    request_id = response.headers[REQUEST_ID_HEADER]
    spans = _wait_for_spans(db_session_factory, request_id, 5)
    with db_session_factory() as session:
        rows = list(session.scalars(select(UsageLog).where(UsageLog.request_group_id == request_id)))
    native = [span for span in spans if span.tool_type == "provider"]
    assert len(rows) == len(native) == 2
    assert {(row.provider, row.status) for row in rows} == {("openai", "absorbed"), ("anthropic", "success")}
    for span in native:
        [row] = [row for row in rows if row.id == span.parent_span_id]
        assert span.provider == row.provider
        assert span.outcome == "ok"


@pytest.mark.parametrize("streamed", [False, True])
def test_replayed_anthropic_native_history_creates_no_new_search_or_client_tool(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    streamed: bool,
) -> None:
    original = _anthropic_reply("native-history")
    text_only = _message().model_copy(update={"model": "claude-3-5-sonnet"})
    replies = iter([original, text_only])

    async def provider(**_: Any) -> Any:
        reply = next(replies)
        if streamed:

            async def events() -> AsyncIterator[MessageStreamEvent]:
                for event in _anthropic_events(reply):
                    yield event

            return events()
        return reply

    body = {**_FAILING_ENDPOINTS["messages"][2], "stream": streamed}
    with patch("gateway.api.routes.messages.amessages", side_effect=provider):
        first = client.post(f"{API_ROOT}/messages", json=body, headers=api_key_header)
        assert first.status_code == 200, first.text
        spans = _wait_for_spans(db_session_factory, first.headers[REQUEST_ID_HEADER], 3)
        assert len([span for span in spans if span.tool_type == "provider"]) == 1
        replay = [
            *body["messages"],
            {"role": "assistant", "content": [block.model_dump() for block in original.content]},
            {"role": "user", "content": "Continue"},
        ]
        second = client.post(f"{API_ROOT}/messages", json={**body, "messages": replay}, headers=api_key_header)
    assert second.status_code == 200, second.text
    spans = _wait_for_spans(db_session_factory, second.headers[REQUEST_ID_HEADER], 2)
    assert not [span for span in spans if span.kind == "tool"]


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


def _anthropic_fetch_reply() -> MessageResponse:
    data = _message().model_dump()
    data.update(id="message-fetch", model="claude-3-5-sonnet")
    content = json.loads(
        (Path(__file__).parents[1] / "fixtures/native_tools/anthropic/web_fetch_response.json").read_text()
    )["content"]
    data["content"] = [*content, {"type": "text", "text": "hi"}]
    data["usage"]["server_tool_use"] = {"web_search_requests": 0, "web_fetch_requests": 1}
    return MessageResponse.model_validate(data)


@pytest.mark.parametrize("streamed", [False, True])
def test_anthropic_messages_fetch_is_one_provider_node_with_no_search_charge(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    streamed: bool,
) -> None:
    model_name = "anthropic:claude-3-5-sonnet"
    for model_key, rates in (
        (model_name, {"input_price_per_million": 0, "output_price_per_million": 0}),
        ("anthropic:web_search", {"rates": {"text": {"input": {"price": 0.01, "unit": "request"}}}}),
    ):
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": model_key, **rates, "effective_at": "2020-01-01T00:00:00Z"},
            headers=master_key_header,
        )
        assert priced.status_code == 200, priced.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "fetch-node"}, headers=master_key_header)
    assert key.status_code == 200, key.text
    reply = _anthropic_fetch_reply()

    async def provider(**_: Any) -> Any:
        if streamed:

            async def events() -> AsyncIterator[Any]:
                for event in _anthropic_events(reply):
                    yield event

            return events()
        return reply

    path, target, body = _FAILING_ENDPOINTS["messages"]
    with patch(target, side_effect=provider):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={**body, "model": model_name, "stream": streamed},
            headers={API_KEY_HEADER: f"Bearer {key.json()['key']}"},
        )
    assert response.status_code == 200, response.text
    trace_id = response.headers[REQUEST_ID_HEADER]
    _wait_for_spans(db_session_factory, trace_id, 2)

    read = client.get(f"{API_ROOT}/traces/{trace_id}", headers=master_key_header)

    assert read.status_code == 200, read.text
    spans = read.json()["spans"]
    [model] = [span for span in spans if span["kind"] == "llm"]
    [fetch] = [span for span in spans if span["tool_type"] == "provider"]
    assert (fetch["tool_name"], fetch["provider"], fetch["outcome"], fetch["parent_span_id"]) == (
        "web_fetch",
        "anthropic",
        "ok",
        model["span_id"],
    )
    assert fetch["search_charge"] is None
    assert model["search_charge_lines"] == []
    assert "discard-this-fixture" not in read.text


def _anthropic_code_reply() -> MessageResponse:
    data = _message().model_dump()
    data.update(id="message-code", model="claude-3-5-sonnet")
    fixtures = Path(__file__).parents[1] / "fixtures/native_tools/anthropic"
    content = [
        block
        for name in ("code_execution_response.json", "text_editor_code_execution_response.json")
        for block in json.loads((fixtures / name).read_text())["content"]
    ]
    data["content"] = [*content, {"type": "text", "text": "hi"}]
    data["container"] = {"id": "container_fixture", "expires_at": "2026-12-16T14:00:00Z"}
    return MessageResponse.model_validate(data)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("session_rate", [0.004, 0.0])
def test_anthropic_messages_code_execution_is_a_provider_node_per_run_with_no_charge(
    session_rate: float,
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    streamed: bool,
) -> None:
    model_name = "anthropic:claude-3-5-sonnet"
    for model_key, rates in (
        (model_name, {"input_price_per_million": 0, "output_price_per_million": 0}),
        ("anthropic:code_execution", {"rates": {"text": {"input": {"price": session_rate, "unit": "request"}}}}),
    ):
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": model_key, **rates, "effective_at": "2020-01-01T00:00:00Z"},
            headers=master_key_header,
        )
        assert priced.status_code == 200, priced.text
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "code-node"}, headers=master_key_header)
    assert key.status_code == 200, key.text
    reply = _anthropic_code_reply()

    async def provider(**_: Any) -> Any:
        if streamed:

            async def events() -> AsyncIterator[Any]:
                for event in _anthropic_events(reply):
                    yield event

            return events()
        return reply

    path, target, body = _FAILING_ENDPOINTS["messages"]
    with patch(target, side_effect=provider):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={**body, "model": model_name, "stream": streamed},
            headers={API_KEY_HEADER: f"Bearer {key.json()['key']}"},
        )
    assert response.status_code == 200, response.text
    trace_id = response.headers[REQUEST_ID_HEADER]
    _wait_for_spans(db_session_factory, trace_id, 5)

    read = client.get(f"{API_ROOT}/traces/{trace_id}", headers=master_key_header)

    assert read.status_code == 200, read.text
    spans = read.json()["spans"]
    [model] = [span for span in spans if span["kind"] == "llm"]
    runs = [span for span in spans if span["tool_type"] == "provider"]
    assert sorted((span["tool_name"], span["outcome"]) for span in runs) == [
        ("bash_code_execution", "ok"),
        *[("text_editor_code_execution", "ok")] * 3,
    ]
    assert all(span["provider"] == "anthropic" and span["parent_span_id"] == model["span_id"] for span in runs)
    # The container session is billed once, on the model request, never shared out over the runs.
    assert all(span["search_charge"] is None for span in runs)
    assert model["search_charge_lines"] == [
        {
            "label": "anthropic:code_execution",
            "units": 1,
            "cost": pytest.approx(session_rate),
            "per": "session",
            "rate_priced": True,
            "estimate": True,
        }
    ]
    assert "discard-this-fixture" not in read.text


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("executor", ["auto", "provider"])
def test_responses_forwards_anthropic_code_execution_and_traces_each_run_once(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    streamed: bool,
    executor: str,
) -> None:
    from anthropic.resources.messages import AsyncMessages
    from anthropic.types import Message

    from gateway.services.pricing_service import configure_default_pricing

    configure_default_pricing(True)
    tool = {"type": "code_execution_20250825", "name": "code_execution"}
    reply = _anthropic_code_reply()
    calls: list[dict[str, Any]] = []

    async def create(_self: Any, **kwargs: Any) -> Message:
        calls.append(kwargs)
        return Message.model_validate(reply.model_dump())

    @asynccontextmanager
    async def stream_messages(_self: Any, **kwargs: Any) -> AsyncIterator[AsyncIterator[MessageStreamEvent]]:
        calls.append(kwargs)

        async def events() -> AsyncIterator[MessageStreamEvent]:
            for event in _anthropic_events(reply):
                yield event

        yield events()

    path, _, body = _FAILING_ENDPOINTS["responses"]
    with (
        patch.object(AsyncMessages, "create", new=create),
        patch.object(AsyncMessages, "stream", new=stream_messages),
    ):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={**body, "model": "anthropic:claude-3-5-sonnet", "stream": streamed, "tools": [tool]},
            headers={**api_key_header, "Otari-Code-Execution": executor},
        )
    assert response.status_code == 200, response.text
    assert [call["tools"] for call in calls] == [[tool]]
    if streamed:
        assert "response.completed" in response.text
    else:
        assert response.json()["output"][0]["content"][0]["text"] == "hi"
    assert "function_call" not in response.text
    spans = _wait_for_spans(db_session_factory, response.headers[REQUEST_ID_HEADER], 5)
    [model] = [span for span in spans if span.kind == "llm"]
    runs = [span for span in spans if span.tool_type == "provider"]
    assert sorted(span.tool_name or "" for span in runs) == ["bash_code_execution", *["text_editor_code_execution"] * 3]
    assert all(span.parent_span_id == model.span_id and span.provider == "anthropic" for span in runs)


def _openai_code_reply() -> Response:
    data = _responses_reply().model_dump()
    [native] = json.loads(
        (Path(__file__).parents[1] / "fixtures/native_tools/openai/code_interpreter_response.json").read_text()
    )["output"]
    message = {
        "type": "message",
        "id": "message-code",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "hi", "annotations": []}],
    }
    return Response.model_validate({**data, "id": "response-code", "model": "gpt-4o-mini", "output": [native, message]})


@pytest.mark.parametrize("streamed", [False, True])
def test_openai_code_interpreter_is_one_provider_node_on_responses(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    native_registry: None,
    streamed: bool,
) -> None:
    reply = _openai_code_reply()

    async def provider(**_: Any) -> Any:
        if streamed:

            async def events() -> AsyncIterator[ResponseStreamEvent]:
                for event in _openai_events(reply):
                    yield event

            return events()
        return reply

    path, target, body = _FAILING_ENDPOINTS["responses"]
    with patch(target, side_effect=provider):
        response = client.post(
            f"{API_ROOT}/{path}",
            json={**body, "model": "openai:gpt-4o-mini", "stream": streamed},
            headers=api_key_header,
        )
    assert response.status_code == 200, response.text
    trace_id = response.headers[REQUEST_ID_HEADER]
    _wait_for_spans(db_session_factory, trace_id, 3)

    read = client.get(f"{API_ROOT}/traces/{trace_id}", headers=master_key_header)

    assert read.status_code == 200, read.text
    spans = read.json()["spans"]
    [model] = [span for span in spans if span["kind"] == "llm"]
    [run] = [span for span in spans if span["tool_type"] == "provider"]
    assert (run["tool_name"], run["provider"], run["outcome"], run["parent_span_id"]) == (
        "code_interpreter",
        "openai",
        "ok",
        model["span_id"],
    )
    assert run["search_charge"] is None
    assert "discard-this-fixture" not in read.text
