"""Route-level tests for the /api/v1/responses endpoint wiring.

Mirror of :mod:`tests.integration.test_messages_route_dispatch` for the OpenAI
Responses API surface: tool extraction, mutual-exclusivity validation,
per-backend dispatch, and error mapping (plain HTTPException with a ``detail``
string — the Responses API doesn't use the Anthropic-style error envelope).
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import AnyLLMError
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk
from any_llm.types.responses import Response, ResponseStreamEvent
from fastapi.testclient import TestClient
from openai.types.responses import (
    ResponseCompactionItem,
    ResponseCompletedEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseTextDeltaEvent,
    ResponseUsage,
)
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails
from sqlalchemy.orm import Session

from gateway.core.config import (
    API_KEY_HEADER,
    API_ROOT,
    ATTEMPT_COUNT_HEADER,
    DEPLOYMENT_PAID_HEADER,
    FALLBACK_HEADER,
    GatewayConfig,
)
from gateway.models.usage import UsageLog
from gateway.models.users import User

from .conftest import ALL_KEY_SCOPES, serve_search_tools

_MODEL = "openai:gpt-4o-mini"


def _response(*, output: list[Any] | None = None, status: str = "completed") -> Response:
    return Response(
        id="resp_test",
        created_at=0.0,
        model="fake",
        object="response",
        status=cast(Any, status),
        output=output or [],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        usage=ResponseUsage(
            input_tokens=5,
            input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
            output_tokens=2,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=7,
        ),
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata=None,
        temperature=None,
        top_p=None,
    )


# ---------- plain aresponses (no gateway tools) ----------


def test_no_tools_falls_through_to_plain_aresponses(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _MODEL, "input": "hi"},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    # No tools in the upstream kwargs since none were requested.
    assert "tools" not in captured
    assert "context_management" not in captured


def test_context_management_and_compaction_output_pass_through(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    context_management = [{"type": "compaction", "compact_threshold": 200_000}]
    compaction = ResponseCompactionItem(
        id="cmp_direct",
        type="compaction",
        encrypted_content="opaque-direct",
    )
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response(output=[compaction])

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "hi",
                "context_management": context_management,
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert captured["context_management"] == context_management
    assert resp.json()["output"] == [
        {
            "id": "cmp_direct",
            "encrypted_content": "opaque-direct",
            "type": "compaction",
        }
    ]


def test_bare_string_input_not_corrupted_by_normalization(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """A bare-string ``input`` must reach the provider verbatim.

    The normalizer used to iterate ``input`` as a sequence, rewriting a plain
    string into a list of one-character items. Regression guard: the string
    survives unchanged.
    """
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    prompt = "What is the capital of France?"
    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _MODEL, "input": prompt},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert captured["input_data"] == prompt


def test_codex_metadata_is_forwarded_to_openai_provider(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """Codex metadata reaches OpenAI through its supported raw-body extension."""
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "client_metadata": {"session_id": "session_123"},
                "input": [
                    {
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": "Be concise."}],
                        "internal_chat_message_metadata_passthrough": {"turn_id": "turn_123"},
                    },
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Hello"}],
                        "internal_chat_message_metadata_passthrough": {"turn_id": "turn_124"},
                    },
                ],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert captured["extra_body"] == {
        "client_metadata": {"session_id": "session_123"},
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Be concise."}],
                "internal_chat_message_metadata_passthrough": {"turn_id": "turn_123"},
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Hello"}],
                "internal_chat_message_metadata_passthrough": {"turn_id": "turn_124"},
            },
        ],
    }
    assert captured["input_data"] == [
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "Be concise."}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Hello"}],
        },
    ]


def test_client_cannot_smuggle_codex_extra_body(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """Only the route may construct the raw OpenAI request-body handoff."""
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "safe input",
                "_codex_extra_body": {"input": "unvalidated input", "model": "unapproved-model"},
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert captured["input_data"] == "safe input"
    assert "extra_body" not in captured


def test_gateway_internal_fields_are_stripped_from_upstream_kwargs(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """``mcp_servers`` / ``tools_header`` / ``max_tool_iterations`` are
    gateway-only knobs. They must not be forwarded to ``aresponses``.
    """
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "hi",
                "tools_header": "Tools available:",
                "max_tool_iterations": 3,
                "mcp_servers": [],
                "mcp_server_ids": [],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    for field in ("mcp_servers", "mcp_server_ids", "tools_header", "max_tool_iterations"):
        assert field not in captured, f"gateway-internal field {field!r} leaked to upstream"


def test_client_cannot_smuggle_sdk_request_options(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """The provider SDK's per-request headers and query string stay the gateway's to set."""
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "hi",
                "extra_headers": {"OpenAI-Project": "proj_other"},
                "extra_query": {"api-version": "preview"},
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert "extra_headers" not in captured
    assert "extra_query" not in captured


def test_user_supplied_chat_shape_tools_get_flattened_to_responses_shape(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """Callers may pass tools in OpenAI Chat-Completions nested shape; they
    must be flattened to the Responses API's flat shape before forwarding.
    """
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "do it",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "description": "look stuff up",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    forwarded_tools = captured.get("tools")
    assert forwarded_tools is not None
    assert forwarded_tools[0]["type"] == "function"
    assert forwarded_tools[0]["name"] == "lookup"
    assert forwarded_tools[0]["parameters"] == {"type": "object", "properties": {}}
    # No nested function key — that's Chat-Completions shape, not Responses.
    assert "function" not in forwarded_tools[0]


# ---------- gateway tool dispatch ----------


def test_mcp_servers_dispatches_through_responses_tool_loop(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    seen: dict[str, Any] = {}

    async def fake_loop(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> Response:
        seen["completion_kwargs"] = completion_kwargs
        seen["pool"] = pool
        seen["max_iterations"] = max_iterations
        return _response()

    plain_aresponses_called = False

    async def fake_aresponses(**_kwargs: Any) -> Response:
        nonlocal plain_aresponses_called
        plain_aresponses_called = True
        return _response()

    with (
        patch("gateway.api.routes.responses.responses_tool_loop", new=fake_loop),
        patch("gateway.api.routes.responses.aresponses", new=fake_aresponses),
        patch(
            "gateway.services.mcp_client.MCPClientPool.__aenter__",
            new=AsyncMock(return_value=AsyncMock(purpose_hints=lambda: [])),
        ),
        patch("gateway.services.mcp_client.MCPClientPool.__aexit__", new=AsyncMock(return_value=None)),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "hi",
                "mcp_servers": [{"name": "test", "url": "http://93.184.216.34/mcp"}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert "completion_kwargs" in seen, "responses_tool_loop was not invoked"
    assert plain_aresponses_called is False


def test_code_execution_dispatches_through_sandbox_backend(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")

    pool_seen: list[Any] = []

    async def fake_loop(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> Response:
        pool_seen.append(pool)
        return _response()

    fake_backend = AsyncMock()
    fake_backend.purpose_hints = lambda: []

    with (
        patch("gateway.api.routes.responses.responses_tool_loop", new=fake_loop),
        patch(
            "gateway.api.routes._pipeline.SandboxBackend",
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=fake_backend),
                __aexit__=AsyncMock(return_value=None),
            ),
        ),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "compute",
                "tools": [{"type": "otari_code_execution"}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert pool_seen == [fake_backend]


@pytest.mark.parametrize("tool_type", ["otari_web_search", "otari_web_fetch"])
def test_managed_web_tool_dispatches_through_the_gateways_web_backend(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    test_config: GatewayConfig,
    tool_type: str,
    serve_search_on_fake: Callable[..., None],
) -> None:
    monkeypatch.setattr(test_config, "web_fetch_enabled", True)
    serve_search_on_fake()

    pool_seen: list[Any] = []

    async def fake_loop(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> Response:
        pool_seen.append(pool)
        return _response()

    search_backend, fetch_backend = AsyncMock(), AsyncMock()
    search_backend.purpose_hints = fetch_backend.purpose_hints = lambda: []

    def opened(backend: Any) -> Any:
        return AsyncMock(__aenter__=AsyncMock(return_value=backend), __aexit__=AsyncMock(return_value=None))

    with (
        patch("gateway.api.routes.responses.responses_tool_loop", new=fake_loop),
        patch(
            "gateway.api.routes._pipeline.build_web_search_backends",
            new=lambda _config, search, **_kwargs: [opened(search_backend if search is not None else fetch_backend)],
        ),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "search",
                "tools": [{"type": tool_type}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    # The search runs on its instance's backend, and a fetch alone on the fetch backend.
    served = search_backend if tool_type == "otari_web_search" else fetch_backend
    assert pool_seen == [served]


def test_web_search_max_uses_reaches_the_responses_tool_loop(
    client: TestClient,
    api_key_header: dict[str, str],
    serve_search_on_fake: Callable[..., None],
) -> None:
    """The cap the caller declared arrives at this format's loop, by value.

    Counterpart to
    ``test_messages_route_dispatch.test_intercept_routes_provider_keywords_to_the_gateway_backend``:
    the adapter's ``use_budget`` plumbing is only reachable through the route,
    so the unit tests that call the loop functions directly cannot cover it.
    """
    serve_search_on_fake()

    budgets_seen: list[Any] = []

    async def fake_loop(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        use_budget: Any = None,
        native_tools: frozenset[str] = frozenset(),
        native_capture: Any = None,
        **_extra: Any,
    ) -> Response:
        budgets_seen.append(use_budget)
        return _response()

    fake_backend = AsyncMock()
    fake_backend.purpose_hints = lambda: []

    fake_builder_result = AsyncMock(
        __aenter__=AsyncMock(return_value=fake_backend),
        __aexit__=AsyncMock(return_value=None),
    )

    with (
        patch("gateway.api.routes.responses.responses_tool_loop", new=fake_loop),
        patch("gateway.api.routes._pipeline.build_web_search_backends", return_value=[fake_builder_result]),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "search",
                "tools": [{"type": "otari_web_search", "max_uses": 2}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    budget = budgets_seen[0]
    assert budget is not None, "the cap never reached the loop"
    # Arrived by value, not just as "some budget": spending it exactly twice exhausts it.
    budget.record("web_search", "results")
    assert not budget.exhausted("web_search")
    budget.record("web_search", "results")
    assert budget.exhausted("web_search")


def test_invalid_web_search_max_uses_is_rejected_by_this_format(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    test_config: GatewayConfig,
) -> None:
    """A malformed cap is a 400 in this format's own envelope, not an uncapped request."""
    serve_search_tools(
        monkeypatch, test_config, {"searxng": {"provider": "searxng", "api_base": "http://127.0.0.1:9999/search"}}
    )

    resp = client.post(
        f"{API_ROOT}/responses",
        json={
            "model": _MODEL,
            "input": "search",
            "tools": [{"type": "otari_web_search", "max_uses": -1}],
        },
        headers=api_key_header,
    )

    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == "web_search max_uses must be a non-negative integer"


# ---------- provider-named keyword passthrough ----------


@pytest.mark.parametrize("tool_type", ["code_execution", "code_interpreter", "code_execution_20250825"])
def test_provider_code_execution_passes_through_to_upstream(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tool_type: str,
) -> None:
    """Provider-named code-execution keywords are NOT intercepted by the
    gateway. They stay in ``tools[]`` and reach ``aresponses`` so the provider
    runs the code server-side — even when no gateway sandbox is configured.
    """
    monkeypatch.delenv("OTARI_SANDBOX_URL", raising=False)
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _MODEL, "input": "compute", "tools": [{"type": tool_type}]},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    forwarded = captured.get("tools")
    assert forwarded is not None, "provider-named tool was dropped instead of forwarded"
    assert {t["type"] for t in forwarded} == {tool_type}


@pytest.mark.parametrize(
    "tool_type",
    ["web_search", "web_search_20250305", "web_fetch_20250910", "web_fetch_20260209"],
)
def test_provider_web_tool_passes_through_to_upstream(
    client: TestClient,
    api_key_header: dict[str, str],
    tool_type: str,
) -> None:
    """Provider-native web declarations pass through to the provider."""
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> Response:
        captured.update(kwargs)
        return _response()

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _MODEL, "input": "search", "tools": [{"type": tool_type}]},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    forwarded = captured.get("tools")
    assert forwarded is not None, "provider-named tool was dropped instead of forwarded"
    assert {t["type"] for t in forwarded} == {tool_type}


# ---------- validation errors ----------


def test_code_execution_without_sandbox_env_returns_400(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTARI_SANDBOX_URL", raising=False)
    resp = client.post(
        f"{API_ROOT}/responses",
        json={
            "model": _MODEL,
            "input": "hi",
            "tools": [{"type": "otari_code_execution"}],
        },
        headers=api_key_header,
    )
    assert resp.status_code == 400
    assert "OTARI_SANDBOX_URL" in resp.json()["detail"]


# ---------- gateway-side runtime errors ----------


def test_max_tool_iterations_exceeded_returns_422(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")

    from gateway.services.mcp_loop_responses import MaxToolIterationsExceeded

    async def fake_loop(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> Response:
        raise MaxToolIterationsExceeded(f"Exceeded max_tool_iterations={max_iterations}")

    fake_backend = AsyncMock()
    fake_backend.purpose_hints = lambda: []

    with (
        patch("gateway.api.routes.responses.responses_tool_loop", new=fake_loop),
        patch(
            "gateway.api.routes._pipeline.SandboxBackend",
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=fake_backend),
                __aexit__=AsyncMock(return_value=None),
            ),
        ),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "go",
                "tools": [{"type": "otari_code_execution"}],
                "max_tool_iterations": 1,
            },
            headers=api_key_header,
        )

    assert resp.status_code == 422
    assert "max_tool_iterations" in resp.json()["detail"]


@pytest.mark.parametrize("unavailable", [False, True])
def test_sandbox_unreachable_returns_502(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    unavailable: bool,
) -> None:
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")

    from gateway.services.sandbox_backend import SandboxNotReachableError, SandboxUnavailableError

    with patch(
        "gateway.api.routes._pipeline.SandboxBackend",
        return_value=AsyncMock(
            __aenter__=AsyncMock(
                side_effect=SandboxUnavailableError("15") if unavailable else SandboxNotReachableError("boom")
            )
        ),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "go",
                "tools": [{"type": "otari_code_execution"}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == (503 if unavailable else 502)
    assert resp.headers.get("Retry-After") == ("15" if unavailable else None)
    assert ("sandbox temporarily unavailable" if unavailable else "sandbox unreachable") in resp.json()["detail"]


# ---------- streaming dispatch ----------


def _stream_text_event(delta: str) -> ResponseTextDeltaEvent:
    return ResponseTextDeltaEvent(
        type="response.output_text.delta",
        item_id="msg_1",
        output_index=0,
        content_index=0,
        delta=delta,
        sequence_number=0,
        logprobs=[],
    )


def _stream_completed_event() -> ResponseCompletedEvent:
    return ResponseCompletedEvent(
        type="response.completed",
        response=_response(),
        sequence_number=0,
    )


async def _stream_iter(*events: ResponseStreamEvent) -> AsyncIterator[ResponseStreamEvent]:
    for event in events:
        yield event


def test_stream_no_tools_returns_sse_response(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """``stream: true`` with no gateway tools wraps the upstream stream in an
    SSE response. The route should NOT call the tool loop — this is the plain
    ``aresponses(stream=True)`` path.

    ``aresponses`` is a coroutine that returns the stream, so the fake is an
    ``async def`` returning an async iterator. The tool loop is an async
    generator, so its fake must use ``yield`` (and is a separate shape).
    """

    async def fake_aresponses(**_kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        return _stream_iter(_stream_text_event("hi"), _stream_completed_event())

    tool_loop_called = False

    async def fake_loop_stream(**_kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        nonlocal tool_loop_called
        tool_loop_called = True
        # Match the async-generator shape of responses_tool_loop_stream. The
        # yield is unreachable but tells Python this is an async generator
        # (not an async function returning an iterator) — that's what the
        # route's ``async for`` expects.
        return
        yield  # noqa: F811 — needed to flag this as an async generator

    with (
        patch("gateway.api.routes.responses.aresponses", new=fake_aresponses),
        patch("gateway.api.routes.responses.responses_tool_loop_stream", new=fake_loop_stream),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _MODEL, "input": "hi", "stream": True},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert tool_loop_called is False


def test_stream_context_management_and_compaction_events_pass_through(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    context_management = [{"type": "compaction", "compact_threshold": 200_000}]
    compaction = ResponseCompactionItem(
        id="cmp_stream",
        type="compaction",
        encrypted_content="opaque-stream",
    )
    captured: dict[str, Any] = {}

    async def fake_aresponses(**kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        captured.update(kwargs)
        return _stream_iter(
            ResponseOutputItemAddedEvent(
                type="response.output_item.added",
                item=compaction,
                output_index=0,
                sequence_number=0,
            ),
            ResponseOutputItemDoneEvent(
                type="response.output_item.done",
                item=compaction,
                output_index=0,
                sequence_number=1,
            ),
            ResponseCompletedEvent(
                type="response.completed",
                response=_response(output=[compaction]),
                sequence_number=2,
            ),
        )

    with patch("gateway.api.routes.responses.aresponses", new=fake_aresponses):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "hi",
                "stream": True,
                "context_management": context_management,
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert captured["context_management"] == context_management
    payloads = [json.loads(line.removeprefix("data: ")) for line in resp.iter_lines() if line.startswith("data: {")]
    compactions = [payload for payload in payloads if payload.get("item", {}).get("type") == "compaction"]
    assert [payload["type"] for payload in compactions] == [
        "response.output_item.added",
        "response.output_item.done",
    ]
    assert all(payload["item"]["encrypted_content"] == "opaque-stream" for payload in compactions)
    completed = next(payload for payload in payloads if payload["type"] == "response.completed")
    assert completed["response"]["output"][0]["type"] == "compaction"


def test_stream_mcp_servers_dispatches_through_tool_loop_stream(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """``stream: true`` with ``mcp_servers`` routes through
    ``responses_tool_loop_stream`` rather than calling ``aresponses`` directly.
    Catches regressions where the streaming dispatch silently falls through.
    """
    seen: dict[str, Any] = {}

    async def fake_loop_stream(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        rounds: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> AsyncIterator[ResponseStreamEvent]:
        seen["pool"] = pool
        seen["max_iterations"] = max_iterations
        yield _stream_completed_event()

    plain_aresponses_called = False

    async def fake_aresponses(**_kwargs: Any) -> AsyncIterator[ResponseStreamEvent]:
        nonlocal plain_aresponses_called
        plain_aresponses_called = True
        return _stream_iter()

    with (
        patch("gateway.api.routes.responses.responses_tool_loop_stream", new=fake_loop_stream),
        patch("gateway.api.routes.responses.aresponses", new=fake_aresponses),
        patch(
            "gateway.services.mcp_client.MCPClientPool.__aenter__",
            new=AsyncMock(return_value=AsyncMock(purpose_hints=lambda: [])),
        ),
        patch("gateway.services.mcp_client.MCPClientPool.__aexit__", new=AsyncMock(return_value=None)),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "hi",
                "stream": True,
                "mcp_servers": [{"name": "test", "url": "http://93.184.216.34/mcp"}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert seen.get("pool") is not None, "responses_tool_loop_stream was not invoked"
    assert plain_aresponses_called is False


def _assert_stream_ended_cleanly(resp: Any) -> None:
    assert resp.status_code == 200, resp.text
    lines = [line for line in resp.text.splitlines() if line]
    assert "event: error" not in lines, resp.text
    assert lines[-1] == "data: [DONE]", resp.text
    assert any('"response.completed"' in line for line in lines), resp.text


def test_stream_mcp_pool_close_failure_does_not_cut_off_the_stream(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    async def fake_loop_stream(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        rounds: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> AsyncIterator[ResponseStreamEvent]:
        yield _stream_completed_event()

    with (
        patch("gateway.api.routes.responses.responses_tool_loop_stream", new=fake_loop_stream),
        patch(
            "gateway.services.mcp_client.MCPClientPool.__aenter__",
            new=AsyncMock(return_value=AsyncMock(purpose_hints=lambda: [])),
        ),
        patch(
            "gateway.services.mcp_client.MCPClientPool.__aexit__",
            new=AsyncMock(side_effect=RuntimeError("the MCP server hung up")),
        ),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "hi",
                "stream": True,
                "mcp_servers": [{"name": "test", "url": "http://93.184.216.34/mcp"}],
            },
            headers=api_key_header,
        )

    _assert_stream_ended_cleanly(resp)


def test_stream_sandbox_close_failure_does_not_cut_off_the_stream(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")

    async def fake_loop_stream(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        rounds: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> AsyncIterator[ResponseStreamEvent]:
        yield _stream_completed_event()

    fake_backend = AsyncMock()
    fake_backend.purpose_hints = lambda: []
    fake_backend.__aenter__ = AsyncMock(return_value=fake_backend)
    fake_backend.__aexit__ = AsyncMock(side_effect=RuntimeError("the sandbox hung up"))

    with (
        patch("gateway.api.routes.responses.responses_tool_loop_stream", new=fake_loop_stream),
        patch("gateway.api.routes._pipeline.SandboxBackend", return_value=fake_backend),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _MODEL, "input": "compute", "stream": True, "tools": [{"type": "otari_code_execution"}]},
            headers=api_key_header,
        )

    _assert_stream_ended_cleanly(resp)


def test_stream_code_execution_dispatches_through_sandbox(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``stream: true`` with ``otari_code_execution`` opens the sandbox backend
    and feeds it to ``responses_tool_loop_stream``.

    Note: the streaming path uses the ``sandbox_backend`` instance itself
    (not the value ``__aenter__`` returns) for ``purpose_hints()`` and as
    the ``pool`` argument — matching how real ``SandboxBackend.__aenter__``
    returns ``self``. The fake here mirrors that by having ``__aenter__``
    return the same outer mock and exposing ``purpose_hints`` on it.
    """
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")

    pool_seen: list[Any] = []

    async def fake_loop_stream(
        *,
        completion_kwargs: Any,
        pool: Any,
        max_iterations: int,
        native_tools: frozenset[str] = frozenset(),
        use_budget: Any = None,
        rounds: Any = None,
        native_capture: Any = None,
        **_extra: Any,
    ) -> AsyncIterator[ResponseStreamEvent]:
        pool_seen.append(pool)
        yield _stream_completed_event()

    fake_backend = AsyncMock()
    fake_backend.purpose_hints = lambda: []
    fake_backend.__aenter__ = AsyncMock(return_value=fake_backend)
    fake_backend.__aexit__ = AsyncMock(return_value=None)

    with (
        patch("gateway.api.routes.responses.responses_tool_loop_stream", new=fake_loop_stream),
        patch("gateway.api.routes._pipeline.SandboxBackend", return_value=fake_backend),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "compute",
                "stream": True,
                "tools": [{"type": "otari_code_execution"}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert pool_seen == [fake_backend], "tool loop didn't receive the SandboxBackend"


@pytest.mark.parametrize("unavailable", [False, True])
def test_stream_sandbox_unreachable_returns_502(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    unavailable: bool,
) -> None:
    """Regression test for the eager-open error mapping bug: when the
    streaming sandbox eager-open fails, the route must return a 502 with the
    documented detail rather than a 500 (which is what would happen if the
    streaming dispatch wasn't wrapped in the error-mapping try/except).
    """
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")

    from gateway.services.sandbox_backend import SandboxNotReachableError, SandboxUnavailableError

    with patch(
        "gateway.api.routes._pipeline.SandboxBackend",
        return_value=AsyncMock(
            __aenter__=AsyncMock(
                side_effect=SandboxUnavailableError("15") if unavailable else SandboxNotReachableError("boom")
            )
        ),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": _MODEL,
                "input": "go",
                "stream": True,
                "tools": [{"type": "otari_code_execution"}],
            },
            headers=api_key_header,
        )

    assert resp.status_code == (503 if unavailable else 502)
    assert resp.headers.get("Retry-After") == ("15" if unavailable else None)
    assert ("sandbox temporarily unavailable" if unavailable else "sandbox unreachable") in resp.json()["detail"]


# ---------- provider-support guard ----------


class _NoTextGeneration:
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION = False


def test_provider_without_responses_or_chat_support_returns_400(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider that can serve neither API is refused before dispatch, tool path included."""
    real = AnyLLM.get_provider_class

    def get_provider_class(provider: Any) -> Any:
        return _NoTextGeneration if LLMProvider(provider) == LLMProvider.ANTHROPIC else real(provider)

    monkeypatch.setattr(AnyLLM, "get_provider_class", get_provider_class)
    resp = client.post(
        f"{API_ROOT}/responses",
        json={"model": "anthropic:claude-3-5-sonnet-20241022", "input": "hi"},
        headers=api_key_header,
    )
    assert resp.status_code == 400
    assert "does not support the Responses API" in resp.json()["detail"]


# ---------- providers without a Responses API ----------

_BRIDGED_MODEL = "mistral:mistral-small-latest"
_ACOMPLETION = "gateway.services.inference._responses_bridge.acompletion"
_CHAT_USAGE = {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}


def _chat_chunk(
    delta: dict[str, Any] | None, finish_reason: str | None = None, usage: Any = None
) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "cmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "mistral-small-latest",
            "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            "usage": usage,
        }
    )


def test_provider_without_responses_api_is_served_as_a_chat_completion(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> ChatCompletion:
        captured.update(kwargs)
        return ChatCompletion.model_validate(
            {
                "id": "cmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mistral-small-latest",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Bonjour"}, "finish_reason": "stop"}
                ],
                "usage": _CHAT_USAGE,
            }
        )

    native = AsyncMock()
    with patch(_ACOMPLETION, new=fake_acompletion), patch("gateway.api.routes.responses.aresponses", new=native):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _BRIDGED_MODEL, "instructions": "Answer in French.", "input": "hello", "store": True},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    native.assert_not_called()
    assert captured["model"] == "mistral-small-latest"
    assert captured["messages"] == [
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "hello"},
    ]
    assert "store" not in captured
    body = resp.json()
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["output"][0]["content"][0]["text"] == "Bonjour"
    assert body["usage"]["input_tokens"] == 9
    assert body["usage"]["output_tokens"] == 4


def test_provider_without_responses_api_streams_responses_events(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    async def chunks() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in (
            _chat_chunk({"role": "assistant", "content": "Bon"}),
            _chat_chunk({"content": "jour"}, finish_reason="stop"),
            _chat_chunk(None, usage=_CHAT_USAGE),
        ):
            yield chunk

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        assert kwargs["stream"] is True
        return chunks()

    with patch(_ACOMPLETION, new=fake_acompletion):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _BRIDGED_MODEL, "input": "hello", "stream": True},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    events = [line.removeprefix("event: ") for line in resp.text.splitlines() if line.startswith("event: ")]
    assert events[0] == "response.created"
    assert "response.output_text.delta" in events
    assert events[-1] == "response.completed"
    completed = json.loads(
        next(
            line.removeprefix("data: ")
            for line in reversed(resp.text.splitlines())
            if line.startswith("data: ") and '"response.completed"' in line
        )
    )
    assert completed["response"]["output"][0]["content"][0]["text"] == "Bonjour"
    assert completed["response"]["usage"]["total_tokens"] == 13


def test_a_cut_bridged_stream_bills_the_usage_its_provider_already_sent(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """The provider reported a cached prompt and then stopped short of a finish_reason."""
    reported = {
        "prompt_tokens": 100_000,
        "completion_tokens": 5,
        "total_tokens": 100_005,
        "prompt_tokens_details": {"cached_tokens": 99_000},
    }

    async def chunks() -> AsyncIterator[ChatCompletionChunk]:
        yield _chat_chunk({"role": "assistant", "content": "partial"}, usage=reported)

    async def fake_acompletion(**_kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return chunks()

    with patch(_ACOMPLETION, new=fake_acompletion):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _BRIDGED_MODEL, "input": "hello", "stream": True},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert "response.completed" not in resp.text
    rows: list[UsageLog] = []
    for _ in range(50):
        rows, _spend, _reserved = _usage_rows_and_holds(db_session)
        if rows:
            break
        time.sleep(0.1)
    (row,) = rows
    assert row.status == "error"
    assert row.stream_cut_by == "provider"
    assert (row.prompt_tokens, row.completion_tokens) == (100_000, 5)
    assert row.cache_read_tokens == 99_000


def test_provider_without_responses_api_refuses_server_state(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    acompletion = AsyncMock()
    with patch(_ACOMPLETION, new=acompletion):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _BRIDGED_MODEL, "input": "hello", "previous_response_id": "resp_1"},
            headers=api_key_header,
        )

    assert resp.status_code == 400, resp.text
    assert "previous_response_id" in resp.json()["detail"]
    acompletion.assert_not_called()


def test_anthropic_bridge_rejects_allowed_tools_before_dispatch(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    lookup = {"type": "function", "name": "lookup"}
    with patch(_ACOMPLETION, new_callable=AsyncMock) as completion:
        resp = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": "anthropic:claude-3-5-sonnet-20241022",
                "input": "hello",
                "tools": [lookup],
                "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [lookup]},
            },
            headers=api_key_header,
        )
    completion.assert_not_called()
    assert resp.status_code == 400, resp.text
    assert "tool_choice" in resp.json()["detail"]


# ---------- a native Responses API that refuses the model ----------

_NATIVE_MODEL = "openai:gpt-4o-mini"
_NATIVE_REFUSAL = "This model does not support Responses API"
# 9 input tokens at $1/M plus 4 output tokens at $2/M.
_EXPECTED_COST = Decimal("0.000017")


def _chat_completion() -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "cmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "google/gemma-3-27b-it",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK 42"}, "finish_reason": "stop"}],
            "usage": _CHAT_USAGE,
        }
    )


def _usage_rows_and_holds(db_session: Session) -> tuple[list[UsageLog], Decimal, Decimal]:
    db_session.rollback()
    rows = list(db_session.query(UsageLog).all())
    users = db_session.query(User).all()
    return rows, sum((u.spend for u in users), Decimal(0)), sum((u.reserved for u in users), Decimal(0))


@pytest.fixture
def priced_native_model(client: TestClient, master_key_header: dict[str, str]) -> None:
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": _NATIVE_MODEL, "input_price_per_million": 1.0, "output_price_per_million": 2.0},
        headers=master_key_header,
    )
    assert resp.status_code == 200, resp.text


@pytest.fixture
def budgeted_key_header(client: TestClient, master_key_header: dict[str, str]) -> dict[str, str]:
    """A key for a user with a budget, so a request holds a reservation against it."""
    budget = client.post(
        f"{API_ROOT}/budgets", json={"max_budget": 100.0, "budget_duration_sec": 86400}, headers=master_key_header
    )
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "budgeted-user", "budget_id": budget.json()["budget_id"]},
        headers=master_key_header,
    )
    assert user.status_code == 200, user.text
    key = client.post(
        f"{API_ROOT}/keys",
        json={"scopes": ALL_KEY_SCOPES, "key_name": "budgeted", "user_id": "budgeted-user"},
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    return {API_KEY_HEADER: f"Bearer {key.json()['key']}"}


@pytest.mark.parametrize("stream", [False, True])
def test_native_refusal_of_the_model_is_served_as_chat_on_the_same_attempt(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session: Session,
    priced_native_model: None,
    stream: bool,
) -> None:
    async def refusing_native(**_: Any) -> Any:
        raise AnyLLMError(_NATIVE_REFUSAL, provider_name="openai", status_code=400)

    async def chunks() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in (
            _chat_chunk({"role": "assistant", "content": "OK 42"}, finish_reason="stop"),
            _chat_chunk(None, usage=_CHAT_USAGE),
        ):
            yield chunk

    async def fake_acompletion(**kwargs: Any) -> Any:
        return chunks() if kwargs.get("stream") else _chat_completion()

    with (
        patch("gateway.api.routes.responses.aresponses", new=refusing_native),
        patch(_ACOMPLETION, new=fake_acompletion),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _NATIVE_MODEL, "input": "Reply with exactly: OK 42", "stream": stream},
            headers=api_key_header,
        )

    assert resp.status_code == 200, resp.text
    assert resp.headers[ATTEMPT_COUNT_HEADER] == "1"
    assert resp.headers[FALLBACK_HEADER] == "false"
    assert resp.headers[DEPLOYMENT_PAID_HEADER] == "false"
    assert resp.headers["Otari-Provider"] == "openai"
    assert "OK 42" in resp.text

    rows: list[UsageLog] = []
    spend = reserved = Decimal(0)
    for _ in range(50):
        rows, spend, reserved = _usage_rows_and_holds(db_session)
        if rows:
            break
        time.sleep(0.1)
    assert len(rows) == 1
    assert rows[0].status == "success"
    assert rows[0].provider == "openai"
    assert Decimal(str(rows[0].cost)) == _EXPECTED_COST
    assert spend == _EXPECTED_COST
    assert reserved == 0


@pytest.mark.parametrize("stream", [False, True])
def test_native_400_naming_a_field_is_not_served_as_chat(
    client: TestClient,
    budgeted_key_header: dict[str, str],
    db_session: Session,
    priced_native_model: None,
    stream: bool,
) -> None:
    held_at_dispatch: list[Decimal] = []

    async def refusing_native(**_: Any) -> Any:
        held_at_dispatch.append(_usage_rows_and_holds(db_session)[2])
        raise AnyLLMError(_NATIVE_REFUSAL, provider_name="openai", status_code=400, param="max_output_tokens")

    acompletion = AsyncMock()
    with (
        patch("gateway.api.routes.responses.aresponses", new=refusing_native),
        patch(_ACOMPLETION, new=acompletion),
    ):
        resp = client.post(
            f"{API_ROOT}/responses",
            json={"model": _NATIVE_MODEL, "input": "hi", "stream": stream},
            headers=budgeted_key_header,
        )

    acompletion.assert_not_called()
    assert resp.status_code == 400, resp.text
    # A hold existed, so reading none afterwards means it was released.
    assert held_at_dispatch and held_at_dispatch[0] > 0
    spend = reserved = Decimal(0)
    for _ in range(50):
        _, spend, reserved = _usage_rows_and_holds(db_session)
        if reserved == 0:
            break
        time.sleep(0.1)
    assert spend == 0
    assert reserved == 0


@pytest.mark.parametrize("live", [True, False])
def test_codex_search_on_a_streamed_chat_completion(
    client: TestClient, api_key_header: dict[str, str], serve_search_on_fake: Callable[..., None], live: bool
) -> None:
    serve_search_on_fake({"hits": [{"url": "https://example.com/", "title": "Search result"}]}, extract=False)
    calls: list[dict[str, Any]] = []

    async def chunks() -> AsyncIterator[ChatCompletionChunk]:
        if live and len(calls) == 1:
            function = {"name": "web_search", "arguments": '{"query":"otari"}'}
            call = {"index": 0, "id": "call_search", "type": "function", "function": function}
            yield _chat_chunk({"role": "assistant", "tool_calls": [call]}, "tool_calls")
        else:
            yield _chat_chunk({"role": "assistant", "content": "Hello"}, "stop")
        yield _chat_chunk(None, usage=_CHAT_USAGE)

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        calls.append(kwargs)
        return chunks()

    lookup = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    with patch(_ACOMPLETION, new=fake_acompletion):
        response = client.post(
            f"{API_ROOT}/responses",
            headers={**api_key_header, "originator": "codex_exec"},
            json={
                "model": _BRIDGED_MODEL,
                "input": "hello",
                "stream": True,
                "tool_choice": "auto",
                "tools": [
                    {"type": "namespace", "name": "crm", "description": "Contacts", "tools": [lookup]},
                    {"type": "web_search", "external_web_access": live},
                ],
            },
        )

    assert response.status_code == 200, response.text
    assert "response.completed" in response.text
    names = {tool["function"]["name"] for tool in calls[0]["tools"]}
    assert "crm__lookup" in names
    assert ("web_search" in names) is live
    assert ("web_search_call" in response.text) is live
    assert len(calls) == (2 if live else 1)
    if live:
        assert "Search result" in calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize("omit", [False, True])
def test_codex_plan_effort_on_bridged_stream(
    client: TestClient,
    api_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    omit: bool,
) -> None:
    monkeypatch.setitem(test_config.providers["mistral"], "reasoning", {"effort": "high"})
    captured: dict[str, Any] = {}

    async def chunks() -> AsyncIterator[ChatCompletionChunk]:
        yield _chat_chunk({"role": "assistant", "content": "Plan"}, finish_reason="stop")
        yield _chat_chunk(None, usage=_CHAT_USAGE)

    async def fake_acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        captured.update(kwargs)
        return chunks()

    headers = {**api_key_header, "originator": "codex_exec"}
    if omit:
        headers["Otari-Omit-Reasoning-Effort"] = "true"
    with patch(_ACOMPLETION, new=fake_acompletion):
        response = client.post(
            f"{API_ROOT}/responses",
            json={"model": _BRIDGED_MODEL, "input": "Plan", "stream": True, "reasoning": {"effort": "medium"}},
            headers=headers,
        )

    assert response.status_code == 200 and "response.completed" in response.text
    if omit:
        assert "reasoning_effort" not in captured and "reasoning" not in captured
    else:
        assert captured["reasoning_effort"] == "medium"


@pytest.mark.parametrize("summary", [None, "auto"])
def test_omit_effort_preserves_other_native_reasoning_options(
    client: TestClient, api_key_header: dict[str, str], summary: str | None
) -> None:
    reasoning = {"effort": "medium"}
    if summary:
        reasoning["summary"] = summary
    provider = AsyncMock(return_value=_response())
    with patch("gateway.api.routes.responses.aresponses", new=provider):
        response = client.post(
            f"{API_ROOT}/responses",
            json={"model": _MODEL, "input": "Plan", "reasoning": reasoning},
            headers={**api_key_header, "Otari-Omit-Reasoning-Effort": "true"},
        )
    assert response.status_code == 200, response.text
    assert provider.await_args is not None
    kwargs = provider.await_args.kwargs
    if summary:
        assert kwargs["reasoning"] == {"summary": summary}
    else:
        assert "reasoning" not in kwargs


def test_omit_effort_applies_after_provider_defaults_without_changing_them(
    client: TestClient, api_key_header: dict[str, str], test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = {
        "reasoning": {"effort": "high", "summary": "auto"},
        "reasoning_effort": "high",
        "extra_body": {"reasoning_effort": "medium", "reasoning": {"effort": "low"}, "top_k": 5},
    }
    monkeypatch.setitem(test_config.providers, "openai", {**test_config.providers["openai"], **defaults})
    provider = AsyncMock(return_value=_response())
    with patch("gateway.api.routes.responses.aresponses", new=provider):
        for headers in ({**api_key_header, "Otari-Omit-Reasoning-Effort": "true"}, api_key_header):
            response = client.post(f"{API_ROOT}/responses", json={"model": _MODEL, "input": "Plan"}, headers=headers)
            assert response.status_code == 200, response.text
    omitted, normal = [call.kwargs for call in provider.await_args_list]
    assert "reasoning_effort" not in omitted
    assert omitted["reasoning"] == {"summary": "auto"}
    assert omitted["extra_body"] == {"top_k": 5}
    assert normal["reasoning"] == {"effort": "high", "summary": "auto"}
    assert normal["reasoning_effort"] == "high"
    assert normal["extra_body"]["reasoning"] == {"effort": "low"}
    assert normal["extra_body"]["reasoning_effort"] == "medium"
