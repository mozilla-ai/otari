"""Settlement-parity tests for the shared request pipeline.

The pipeline consolidation (issues #100 / #101) requires that the streaming
reservation-settlement callbacks are defined in exactly one place and wired
identically for every format. These tests pin that contract:

* every adapter (chat / messages / responses) gets all four settlement
  callbacks;
* the callbacks settle the budget reservation correctly (reconcile on usage,
  policy ladder on missing usage, refund on error and on client disconnect);
* a pre-stream dispatch failure refunds the reservation for every format.
"""

import asyncio
import contextlib
import dataclasses
import importlib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import anyio
import httpx
import pytest
from any_llm import LLMProvider
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    CompletionUsage,
)
from fastapi import HTTPException, Response
from sqlalchemy import exc as sqlalchemy_exc
from sqlalchemy.exc import SQLAlchemyError

import gateway.api.routes._pipeline as pipeline
import gateway.api.routes._pipeline_settlement as pipeline_settlement
import gateway.streaming as streaming
from _unavailable_model_support import RecordingListener, background_tasks_done, reporter_with_null_listener
from gateway.api.deps import ToolPorts
from gateway.api.routes import chat, messages, responses
from gateway.api.routes._guardrails import RequestGuardrails
from gateway.api.routes._pipeline import (
    DeclaredTools,
    LoggedUsage,
    RequestContext,
    ToolBackends,
    ToolContext,
    build_streaming_response,
    log_absorbed_attempt,
    log_exhausted_plan,
    log_skipped_attempt,
    log_usage,
    prepare_gateway_tools,
    release_reservation,
    run_non_stream,
    run_single_attempt_stream,
)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import GatewayUsage, cache_read_tokens_of
from gateway.exceptions import TenancyValidationError
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.exceptions.tools_exceptions import (
    McpConnectionUnavailableError,
    WebAccessToolNotAuthorizedError,
    WebSearchNotEnabledError,
    WorkspaceMcpServerNotFoundError,
)
from gateway.models.guardrails import GuardrailConfig
from gateway.models.mcp import McpServerConfig, ResolvedMcpServer
from gateway.models.pricing import ModelPricing, PriceSource
from gateway.models.tools import ResolvedCodeExecutionPolicy, ResolvedWebSearchConfig, WebTool
from gateway.models.usage import PRICING_REFERENCE_MAX_LENGTH, UsageLog
from gateway.ports.billing_port import InsufficientFundsError
from gateway.rate_limit import RateLimitInfo
from gateway.services._tool_loop import _carry_answered_stream
from gateway.services.budgets import (
    AbandonedStreamRow,
    ApplicableBudget,
    BudgetService,
    EstimateInputs,
    MissingUsageSettlement,
    RequestSize,
    ReservationHandle,
    estimate_output_tokens,
    settle_abandoned_stream,
    settle_cut_stream,
)
from gateway.services.budgets._reservations import missing_usage_settlement as budgets_missing_usage_settlement
from gateway.services.catalog import ModelLimits
from gateway.services.guardrails import GuardrailResult, GuardrailVerdict
from gateway.services.inference import (
    DeploymentCharge,
    UnavailableModel,
    UnavailableModelReporter,
    UpstreamFailure,
    aresponses_via_chat_completions,
)
from gateway.services.inference._messages_responses_bridge import ResponsesStreamFailedError
from gateway.services.log_writer import _llm_call
from gateway.services.mcp_loop import AnsweredRounds, LoopRounds
from gateway.services.pricing import NO_FACTS
from gateway.services.pricing_service import ResolvedPricing
from gateway.services.routing import CompiledPlan
from gateway.services.sandbox_backend import SandboxNotReachableError
from gateway.services.tenancy.workspace_mcp_server_service import RequestMcpServers
from gateway.services.tool_usage import ToolUsageTally
from gateway.services.tools._mcp_admission import (
    MCP_SERVER_NAME_COLLIDES_WITH_STORED_DETAIL,
    MCP_SERVER_NAMES_NOT_UNIQUE_DETAIL,
    duplicate_mcp_server_name_detail,
)
from gateway.services.tools._web_admission import WEB_FETCH_NOT_ENABLED_DETAIL, WorkspaceWebExecutors
from gateway.services.traces import RequestTrace, SessionRef
from gateway.types.attempt import Attempt

ADAPTERS = [
    pytest.param(chat._ADAPTER, id="chat"),
    pytest.param(messages._ADAPTER, id="messages"),
    pytest.param(responses._ADAPTER, id="responses"),
]


def _tool_ctx(**overrides: Any) -> ToolContext:
    defaults: dict[str, Any] = {
        "config": GatewayConfig(),
        "mcp_server_configs": None,
        "use_sandbox": False,
        "sandbox_tool_entry": None,
        "code_execution_port": None,
        "remaining_user_tools": None,
        "max_tool_iterations": 10,
        "tools_header": None,
    }
    defaults.update(overrides)
    return ToolContext(**defaults)


# The preamble resolves the organization from the workspace on every standalone
# request, so a context without one is a shape production never builds; the
# organization-guardrail resolve refuses it (fail closed) rather than skipping
# the mandates. Defaulted here so these tests keep exercising the refusals they
# are about instead of that one.
_ORGANIZATION_ID = uuid.UUID("99999999-9999-9999-9999-999999999999")


_ResolveMany = Callable[[uuid.UUID, list[uuid.UUID]], Awaitable[list[McpServerConfig]]]


async def _resolves_to_nothing(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
    """Resolve to no servers, for a case that is not about stored servers."""
    return []


class _Servers:
    """Servers whose plural resolve does what a case needs.

    The singular resolve answers that it reaches nothing, which is a real answer
    rather than a refusal to have one.
    """

    def __init__(self, resolve_many: _ResolveMany) -> None:
        self._resolve_many = resolve_many

    async def resolve_for_request(
        self, workspace_id: uuid.UUID, server_ids: list[uuid.UUID], access: Any, *, attach: bool
    ) -> RequestMcpServers:
        return RequestMcpServers(servers=await self._resolve_many(workspace_id, server_ids))

    async def any_attached(self, workspace_id: uuid.UUID) -> bool:
        return False

    async def resolve_one(
        self, workspace_id: uuid.UUID, server_id: uuid.UUID, access: object = None
    ) -> ResolvedMcpServer | None:
        return None


class _Policy:
    """A policy that answers every resolve with ``policy``, and records each workspace it was asked about."""

    def __init__(self, policy: ResolvedWebSearchConfig | None = None) -> None:
        self._policy = policy
        self.asked: list[uuid.UUID] = []

    async def resolve(
        self, workspace_id: uuid.UUID, requested_tools: Sequence[WebTool]
    ) -> ResolvedWebSearchConfig | None:
        self.asked.append(workspace_id)
        return self._policy

    async def executors(self, workspace_id: uuid.UUID) -> WorkspaceWebExecutors:
        return None, None


def _ctx(
    config: GatewayConfig,
    *,
    db: Any,
    log_writer: Any = None,
    reservation: ReservationHandle | None = None,
    rate_limit_info: RateLimitInfo | None = None,
    workspace_id: uuid.UUID | None = None,
    organization_id: uuid.UUID | None = _ORGANIZATION_ID,
    uow: UnitOfWork | None = None,
) -> RequestContext:
    return RequestContext(
        unavailable_model_reporter=reporter_with_null_listener(),
        config=config,
        db=db,
        uow=uow if uow is not None else cast(Any, AsyncMock()),
        log_writer=log_writer,
        api_key_id="key-1",
        user_id="user-1",
        rate_limit_info=rate_limit_info,
        reservation=reservation,
        started_at=time.monotonic(),
        workspace_id=workspace_id or uuid.uuid4(),
        organization_id=organization_id,
    )


# ---------------------------------------------------------------------------
# Callback wiring parity across formats and paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_all_settlement_callbacks_wired_for_every_format(
    monkeypatch: pytest.MonkeyPatch,
    adapter: Any,
) -> None:
    """Every streaming response, regardless of format, must wire on_complete /
    on_error / on_no_usage / on_incomplete / on_first_chunk. Every streaming path
    builds through ``build_streaming_response``, so asserting here covers them uniformly.
    """
    captured: dict[str, Any] = {}

    def fake_streaming_generator(**kwargs: Any) -> AsyncIterator[str]:
        captured.update(kwargs)

        async def _gen() -> AsyncIterator[str]:
            yield "data: {}\n\n"

        return _gen()

    monkeypatch.setattr(pipeline, "streaming_generator", fake_streaming_generator)

    async def _empty() -> AsyncIterator[Any]:
        return
        yield  # unreachable; makes this a generator

    build_streaming_response(
        report_refusal=lambda _exc: None,
        adapter=adapter,
        stream=_empty(),
        provider=LLMProvider.OPENAI,
        model="m",
        config=GatewayConfig(),
        db=cast(Any, object()),
        log_writer=cast(Any, object()),
        api_key_id=None,
        user_id=None,
        rate_limit_info=None,
        reservation=None,
    )

    for callback_name in ("on_complete", "on_error", "on_no_usage", "on_incomplete", "on_first_chunk"):
        assert callable(captured.get(callback_name)), f"{callback_name} not wired"
    assert captured["fmt"] is adapter.stream_format


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    ("interval_ms", "expected_seconds"),
    [(15000, 15.0), (2500, 2.5), (0, 0.0)],
    ids=["default", "custom", "disabled"],
)
def test_keepalive_interval_wired_from_config_for_every_format(
    monkeypatch: pytest.MonkeyPatch,
    adapter: Any,
    interval_ms: int,
    expected_seconds: float,
) -> None:
    """The transport keepalive interval reaches the generator for every format.

    Without this the config field is inert and a slow time-to-first-token still
    writes nothing downstream until an intermediary severs the connection.
    """
    captured: dict[str, Any] = {}

    def fake_streaming_generator(**kwargs: Any) -> AsyncIterator[str]:
        captured.update(kwargs)

        async def _gen() -> AsyncIterator[str]:
            yield "data: {}\n\n"

        return _gen()

    monkeypatch.setattr(pipeline, "streaming_generator", fake_streaming_generator)

    async def _empty() -> AsyncIterator[Any]:
        return
        yield  # unreachable; makes this a generator

    build_streaming_response(
        report_refusal=lambda _exc: None,
        adapter=adapter,
        stream=_empty(),
        provider=LLMProvider.OPENAI,
        model="m",
        config=GatewayConfig(streaming_keepalive_interval_ms=interval_ms),
        db=cast(Any, object()),
        log_writer=cast(Any, object()),
        api_key_id=None,
        user_id=None,
        rate_limit_info=None,
        reservation=None,
    )

    assert captured["keepalive_interval_seconds"] == expected_seconds


# ---------------------------------------------------------------------------
# Settlement behavior (shared callback bodies, exercised via the chat format)
# ---------------------------------------------------------------------------


class _Settlement:
    """Records which settlement primitives the callbacks invoked."""

    def __init__(
        self,
        pricing_source: PriceSource | None = "deployment",
        *,
        per_request: bool = False,
        broken: bool = False,
        row_cost: Decimal = Decimal("0.25"),
        missing_usage_estimate: Decimal = Decimal("0.5"),
        tool_cost: Decimal = Decimal(0),
        priced: bool = True,
        reasoning: bool | None = False,
    ) -> None:
        self.pricing_source = pricing_source
        # What models.dev says of the model's reasoning, or None where it does not describe the model.
        self.reasoning = reasoning
        self.per_request = per_request
        # What a row with usage costs; zero is a free model's row.
        self.row_cost = row_cost
        # What the request's own rate and size price it at, which is what an answer without usage settles at.
        self.missing_usage_estimate = missing_usage_estimate
        # What the gateway tool calls on the row cost, recorded on the row beside the model's own charge.
        self.tool_cost = tool_cost
        # Whether the request's rate is one the settlement priced, or a lookup that found no rate at all.
        self.priced = priced
        # Every usage write raises, as one whose rate lookup failed does.
        self.broken = broken
        self.reconciled: list[float] = []
        self.settled_tokens: list[int] = []
        self.refunded = 0
        self.logged: list[dict[str, Any]] = []
        # The amounts the missing-usage settlement charged under each policy, in the order asked.
        self.settlements: list[Decimal | None] = []
        # The request size each settlement was priced from, so a candidate's own output limit is visible.
        self.settlement_sizes: list[Any] = []

    def prices(self) -> Any:
        """A rate whose per-token reading prices each prompt token at a dollar."""
        resolved = SimpleNamespace(source="deployment")
        resolved.pricing = ModelPricing(
            model_key="openai:gpt-4",
            effective_at=datetime.now(UTC),
            input_price_per_million=_RATE_PER_MILLION,
            output_price_per_million=Decimal(0),
        )
        return resolved

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_record_usage(**kwargs: Any) -> LoggedUsage:
            self.logged.append(kwargs)
            if self.broken:
                raise RuntimeError("rate lookup failed")
            logged = settled(kwargs)
            # No tool ran separately, so a deployment-paid row is charged its whole cost, as record_usage reports it.
            return logged._replace(deployment_paid_cost=logged.cost if kwargs.get("deployment_paid") else None)

        def settled(kwargs: dict[str, Any]) -> LoggedUsage:
            usage = kwargs.get("usage_override")
            cost_override = kwargs.get("cost_override")
            row_tools = self.tool_cost or None
            if cost_override is not None:
                return LoggedUsage(Decimal(str(cost_override)) + self.tool_cost, None, tool_cost=row_tools)
            at_least = kwargs.get("at_least")
            if at_least is not None and self.priced:
                measured = self.row_cost if usage else Decimal(0)
                floor = at_least.estimate(self.prices().pricing)
                return LoggedUsage(max(measured, floor), self.pricing_source if measured >= floor else None)
            if self.per_request and (kwargs.get("error") is None or kwargs.get("stream_cut_by") == "client"):
                return LoggedUsage(Decimal("0.005"), self.pricing_source)
            return LoggedUsage(self.row_cost, self.pricing_source) if usage else LoggedUsage(None, None)

        async def fake_log_usage(**kwargs: Any) -> Decimal | None:
            return (await fake_record_usage(**kwargs)).cost

        async def fake_reconcile(db: Any, handle: Any, actual_cost: float, *, actual_tokens: int = 0) -> None:
            self.reconciled.append(actual_cost)
            self.settled_tokens.append(actual_tokens)

        async def fake_refund(db: Any, handle: Any) -> None:
            self.refunded += 1

        async def fake_bills_per_request(db: Any, **kwargs: Any) -> bool:
            return self.per_request

        async def fake_missing_usage_settlement(
            _service: Any,
            policy: str,
            *,
            instance: Any,
            model: str,
            estimate_inputs: Any,
            price_of: Any,
        ) -> MissingUsageSettlement:
            # The amount the request's own size and rate price it at, as the service decides it.
            pricing = await price_of(instance, model) if estimate_inputs is not None else None
            settlement = budgets_missing_usage_settlement(
                policy,
                pricing=pricing,
                size=(
                    RequestSize(
                        prompt_chars=estimate_inputs.prompt_chars,
                        max_output_tokens=estimate_inputs.max_output_tokens,
                        default_output_tokens=estimate_inputs.default_output_tokens,
                        model_output_limit=estimate_inputs.model_output_limit,
                    )
                    if estimate_inputs is not None
                    else None
                ),
                cache_write_ttl=estimate_inputs.cache_write_ttl if estimate_inputs is not None else None,
                facts=estimate_inputs.facts if estimate_inputs is not None else NO_FACTS,
            )
            self.settlements.append(settlement.cost_override)
            self.settlement_sizes.append(estimate_inputs)
            return settlement

        monkeypatch.setattr(BudgetService, "missing_usage_settlement", fake_missing_usage_settlement)

        settlement_fake = self

        class _Prices:
            """The request's rates, as ``RequestPrices`` answers them for the model these cases bill."""

            async def resolve(self, db: Any, provider: Any, model: str, *, deployment_paid: bool = False) -> Any:
                return settlement_fake.prices() if settlement_fake.priced else None

        def fake_get_request_prices(db: Any, organization_id: Any) -> Any:
            return _Prices()

        monkeypatch.setattr(pipeline, "get_request_prices", fake_get_request_prices)

        monkeypatch.setattr(pipeline, "bills_per_request", fake_bills_per_request)
        monkeypatch.setattr(
            pipeline_settlement,
            "metadata_entry",
            lambda *_: None if self.reasoning is None else SimpleNamespace(reasoning=self.reasoning),
        )
        monkeypatch.setattr(pipeline, "log_usage", fake_log_usage)
        monkeypatch.setattr(pipeline, "record_usage", fake_record_usage)
        monkeypatch.setattr(pipeline, "reconcile_reservation", fake_reconcile)
        monkeypatch.setattr(pipeline, "refund_reservation", fake_refund)


def _chunk(usage: CompletionUsage | None = None) -> ChatCompletionChunk:
    """A chunk that finishes its choice, so a stream of these is complete."""
    return ChatCompletionChunk(
        id="c1",
        choices=[ChunkChoice(delta=ChoiceDelta(), finish_reason="stop", index=0)],
        created=0,
        model="m",
        object="chat.completion.chunk",
        usage=usage,
    )


def _reservation(estimate: Decimal = Decimal("0.5")) -> ReservationHandle:
    return ReservationHandle(
        user_id="user-1", estimate=estimate, reserved=True, strategy="for_update", scope_ceilings=()
    )


# $1,000,000 per million input tokens, so a prompt token costs a dollar.
_RATE_PER_MILLION = Decimal(1_000_000)
# The request's size as admission priced it: 10,000 prompt tokens, and no output limit, so the deployment's default
# stands. At ``_RATE_PER_MILLION`` this is a ten-thousand-dollar request, far from any rounding noise.
_SIZE = EstimateInputs(prompt_chars=40_000, max_output_tokens=None, default_output_tokens=10)
_ESTIMATE = Decimal("10000.000000")


def _build(
    stream: AsyncIterator[ChatCompletionChunk],
    config: GatewayConfig,
    *,
    workspace_id: uuid.UUID | None = None,
    started_at: float | None = None,
    tool_tally: ToolUsageTally | None = None,
    request_id: str | None = None,
    deployment_charge: DeploymentCharge | None = None,
    db: Any = None,
    source_label: str | None = None,
    provider: Any = LLMProvider.OPENAI,
    provider_type: str | None = None,
    prompt_chars: int | None = None,
    loop_rounds: LoopRounds | None = None,
    reservation: ReservationHandle | None = None,
    estimate_inputs: EstimateInputs | None = _SIZE,
    organization_id: uuid.UUID | None = _ORGANIZATION_ID,
    prices: Any = None,
    uow: Any = None,
    adapter: Any = chat._ADAPTER,
    client_left: asyncio.Event | None = None,
) -> Any:
    return build_streaming_response(
        report_refusal=lambda _exc: None,
        adapter=adapter,
        stream=stream,
        provider=provider,
        model="gpt-4",
        config=config,
        db=cast(Any, db if db is not None else object()),
        log_writer=cast(Any, object()),
        api_key_id="key-1",
        user_id="user-1",
        rate_limit_info=None,
        reservation=reservation if reservation is not None else _reservation(),
        workspace_id=workspace_id,
        organization_id=organization_id,
        provider_type=provider_type,
        started_at=started_at,
        tool_tally=tool_tally,
        request_id=request_id,
        deployment_charge=deployment_charge,
        source_label=source_label,
        prompt_chars=prompt_chars,
        loop_rounds=loop_rounds,
        estimate_inputs=estimate_inputs,
        prices=prices,
        uow=uow if uow is not None else cast(Any, AsyncMock()),
        client_left=client_left,
    )


async def _drain(response: Any) -> list[str]:
    return [chunk async for chunk in response.body_iterator]


@pytest.mark.asyncio
async def test_stream_with_usage_reconciles_actual_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    await _drain(_build(stream(), GatewayConfig()))

    assert settlement.reconciled == [0.25]
    # The provider's own total, so a token ceiling settles at what was used
    # rather than at the estimate the request was admitted on.
    assert settlement.settled_tokens == [15]
    assert settlement.refunded == 0


def _usage_payload(frames: list[str]) -> dict[str, Any]:
    """The ``usage`` object of the one streamed chat frame that carries it."""
    payloads = [json.loads(frame.removeprefix("data: ")) for frame in frames if frame.startswith("data: {")]
    usages = [payload["usage"] for payload in payloads if payload.get("usage")]
    assert len(usages) == 1
    return cast(dict[str, Any], usages[0])


@pytest.mark.asyncio
async def test_stream_carries_priced_cost_on_terminal_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        yield _chunk(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    frames = await _drain(_build(stream(), GatewayConfig()))

    usage = _usage_payload(frames)
    assert usage["cost_usd"] == "0.250000"
    assert usage["pricing_source"] == "deployment"
    # Settlement runs before the terminal suffix, so the done marker still ends the stream.
    assert frames[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_stream_omits_cost_when_the_model_is_unpriced(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement(pricing_source=None)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    frames = await _drain(_build(stream(), GatewayConfig()))

    usage = _usage_payload(frames)
    assert "cost_usd" not in usage
    assert "pricing_source" not in usage
    assert settlement.reconciled == [0.25]


@pytest.mark.asyncio
async def test_stream_without_usage_allow_free_refunds(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    await _drain(_build(stream(), GatewayConfig(stream_missing_usage_policy="allow_free")))

    assert settlement.refunded == 1
    assert settlement.reconciled == []


@pytest.mark.asyncio
async def test_stream_without_usage_estimate_policy_charges_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    await _drain(_build(stream(), GatewayConfig(stream_missing_usage_policy="estimate")))

    # The request's own estimate, priced from its size and rate, not the hold it happened to take.
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.refunded == 0


@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_stream_without_usage_refunds_when_the_row_cannot_be_written(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """The estimate's row resolves a rate first; a failure there must not leave the hold to the sweeper."""
    settlement = _Settlement(broken=True)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    await _drain(_build(stream(), GatewayConfig(stream_missing_usage_policy=cast(Any, policy))))

    assert settlement.refunded == 1
    assert settlement.reconciled == []


@pytest.mark.parametrize("policy", ["allow_free", "estimate", "fail"])
@pytest.mark.asyncio
async def test_stream_without_usage_of_a_per_request_model_charges_its_price(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """The missing-usage policy is for token pricing; a model priced per request owes its flat rate."""
    settlement = _Settlement(per_request=True)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    await _drain(_build(stream(), GatewayConfig(stream_missing_usage_policy=cast(Any, policy))))

    assert settlement.reconciled == [Decimal("0.005")]
    assert settlement.refunded == 0
    (logged,) = settlement.logged
    assert logged.get("error") is None
    assert logged.get("cost_override") is None


@pytest.mark.asyncio
async def test_stream_error_refunds(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        raise RuntimeError("upstream broke")

    await _drain(_build(stream(), GatewayConfig()))

    assert settlement.refunded == 1
    assert settlement.reconciled == []


@pytest.mark.asyncio
async def test_client_disconnect_refunds(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        yield _chunk()

    response = _build(stream(), GatewayConfig())
    iterator = response.body_iterator
    await iterator.__anext__()
    # Closing the generator mid-stream simulates a client disconnect.
    await iterator.aclose()

    assert settlement.refunded == 1
    assert settlement.reconciled == []


@pytest.mark.parametrize("policy", ["allow_free", "estimate", "fail"])
@pytest.mark.asyncio
async def test_client_disconnect_on_a_per_request_model_charges_its_price(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """The provider was answering the request when the client left, so its flat rate is owed with no usage."""
    settlement = _Settlement(per_request=True)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        yield _chunk()

    iterator = _build(stream(), GatewayConfig(stream_missing_usage_policy=cast(Any, policy))).body_iterator
    await iterator.__anext__()
    await iterator.aclose()

    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal("0.005")]
    (logged,) = settlement.logged
    assert logged["stream_cut_by"] == "client"


@pytest.mark.parametrize("reasoning", [True, None], ids=["reasoning", "uncatalogued"])
@pytest.mark.asyncio
async def test_a_model_that_may_reason_is_read_on_for_its_usage_after_the_client_leaves(
    monkeypatch: pytest.MonkeyPatch, reasoning: bool | None
) -> None:
    """Reasoning the provider bills but never streams is settled on the usage it reports last."""
    settlement = _Settlement(reasoning=reasoning)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _text_chunk("A")
        yield _chunk(_ANSWERED)

    client_left = asyncio.Event()
    iterator = _build(stream(), GatewayConfig(), client_left=client_left).body_iterator
    await iterator.__anext__()
    assert not client_left.is_set()
    await iterator.aclose()

    # The stream's own file copying stops for what is read on.
    assert client_left.is_set()
    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (120, 30)
    assert (logged["incomplete"], logged["stream_cut_by"]) == (False, "client")
    assert settlement.reconciled == [Decimal("0.25")]


@pytest.mark.asyncio
async def test_a_model_that_may_reason_settles_at_its_hold_without_its_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement(reasoning=True)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _text_chunk("A")
        yield _chunk(_ANSWERED)

    config = GatewayConfig(stream_abandoned_usage_wait_seconds=0)
    iterator = _build(stream(), config).body_iterator
    await iterator.__anext__()
    await iterator.aclose()

    (logged,) = settlement.logged
    # Nothing the provider reported is made up: the hold is priced beside the usage, at the row's own rate.
    assert logged["usage_override"] is None
    assert logged["at_least"].held_prompt_chars() == 40_000
    assert (logged["incomplete"], logged["error"]) == (True, None)
    # The prompt and output limit of _SIZE: 40,000 characters at a dollar a token, and the default 10 output tokens.
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.settled_tokens == [10_010]


@pytest.mark.asyncio
async def test_a_model_that_does_not_reason_is_closed_at_once_and_billed_what_it_streamed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement(reasoning=False)
    settlement.install(monkeypatch)
    read_on = False

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        nonlocal read_on
        yield _text_chunk("abcd" * 2)
        read_on = True
        yield _chunk(_ANSWERED)

    iterator = _build(stream(), GatewayConfig(), prompt_chars=40).body_iterator
    await iterator.__anext__()
    await iterator.aclose()

    assert not read_on
    (logged,) = settlement.logged
    usage = logged["usage_override"]
    # The request's 40 characters and the 8 streamed, at four characters a token.
    assert (usage.prompt_tokens, usage.completion_tokens) == (10, 2)
    assert logged["incomplete"] is True


@pytest.mark.asyncio
async def test_a_failed_stream_the_client_leaves_during_its_error_event_is_not_charged_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The upstream failed first, so the call stays a failure and owes no per-request rate."""
    settlement = _Settlement(per_request=True)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _text_chunk("partial")
        raise RuntimeError("upstream broke")

    iterator = _build(stream(), GatewayConfig()).body_iterator
    await iterator.__anext__()
    error_event = await iterator.__anext__()
    assert "error" in error_event
    await iterator.aclose()

    assert settlement.reconciled == []
    assert settlement.refunded == 1
    (logged,) = settlement.logged
    assert logged["stream_cut_by"] != "client"
    assert logged["error"] is not None


@pytest.mark.asyncio
async def test_client_disconnect_with_tool_work_records_ttft(monkeypatch: pytest.MonkeyPatch) -> None:
    """_on_incomplete only reaches log_usage when there is tool work to bill
    for (a non-empty tool_tally). That is also the one settlement path this
    PR's own coverage missed: it should still record ttft_ms from the same
    on_first_chunk mark every other path uses.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    tally = ToolUsageTally()
    tally.record_result("search", "ok")

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        yield _chunk()

    response = _build(
        stream(),
        GatewayConfig(),
        started_at=time.monotonic(),
        tool_tally=tally,
    )
    iterator = response.body_iterator
    await iterator.__anext__()
    # Closing the generator mid-stream simulates a client disconnect.
    await iterator.aclose()

    assert len(settlement.logged) == 1
    logged = settlement.logged[0]
    assert logged["ttft_ms"] is not None
    assert logged["ttft_ms"] >= 0
    assert logged["ttft_ms"] <= logged["latency_ms"]


_PARTIAL_USAGE = CompletionUsage(prompt_tokens=120, completion_tokens=0, total_tokens=120)


@pytest.mark.asyncio
async def test_stream_error_after_reported_usage_bills_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream that dies after the provider reported tokens still owes for them.

    Refunding would record a request the provider charged for as free, and the
    caller, who never received a cost, could not recover it by request id.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(_PARTIAL_USAGE)
        raise RuntimeError("upstream broke")

    await _drain(_build(stream(), GatewayConfig(), request_id="req-1"))

    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal("0.25")]
    assert settlement.settled_tokens == [120]
    (logged,) = settlement.logged
    assert logged["usage_override"].prompt_tokens == 120
    assert logged["error"] == "upstream broke"
    assert logged["request_id"] == "req-1"


_ANSWERED = CompletionUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150)


@pytest.mark.asyncio
@pytest.mark.parametrize("cost", [Decimal("0.25"), Decimal(0)], ids=["priced", "free"])
@pytest.mark.parametrize("failed", ["non-streaming", "before-the-stream", "mid-stream"])
async def test_a_failed_tool_loop_bills_the_rounds_the_provider_answered(
    monkeypatch: pytest.MonkeyPatch, failed: str, cost: Decimal
) -> None:
    """A tool loop whose later round fails still owes for the rounds before it, as a broken stream does.

    A round that only ran the gateway's tools sends the client nothing, so the failure can
    land before the stream starts. Mid-stream, an Anthropic round's message_start has
    already reported its input, which must not hide the output the round went on to bill.
    A free model's rounds still count against a token ceiling.
    """
    settlement = _Settlement(row_cost=cost)
    settlement.install(monkeypatch)
    failure = RuntimeError("context length exceeded")
    granted: list[int] = []

    if failed == "non-streaming":
        AnsweredRounds(result=_completion(usage=_ANSWERED)).attach(failure)
        with pytest.raises(HTTPException):
            await _run_non_stream(monkeypatch, error=failure, reservation=_reservation())
    elif failed == "before-the-stream":
        AnsweredRounds(events=(_chunk(_ANSWERED),)).attach(failure)

        class _Grant:
            async def admit_model(self, *_args: Any, **_kwargs: Any) -> None:
                return None

            async def settle(self, tokens: int) -> None:
                granted.append(tokens)

        async def failing_provider(**kwargs: Any) -> Any:
            raise failure

        ctx = _ctx(GatewayConfig(), db=object(), log_writer=object(), reservation=_reservation())
        ctx.rate_limit_grant = cast(Any, _Grant())
        monkeypatch.setattr(chat, "acompletion", failing_provider)
        with pytest.raises(HTTPException):
            await run_single_attempt_stream(
                adapter=chat._ADAPTER,
                ctx=ctx,
                tool_ctx=_tool_ctx(),
                call_kwargs={"model": "openai:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                provider=LLMProvider.OPENAI,
                model="gpt-4",
            )
    else:
        AnsweredRounds(events=(_chunk(_ANSWERED),)).attach(failure)

        async def broken() -> AsyncIterator[ChatCompletionChunk]:
            yield _chunk(_PARTIAL_USAGE)
            raise failure

        await _drain(_build(broken(), GatewayConfig()))

    assert settlement.refunded == 0
    assert settlement.reconciled == [cost]
    assert settlement.settled_tokens == [150]
    # The per-minute token limit settles them too, where the request holds a grant.
    assert granted == ([150] if failed == "before-the-stream" else [])
    (logged,) = settlement.logged
    billed = logged["usage_override"]
    assert (billed.prompt_tokens, billed.completion_tokens) == (120, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ended_by",
    [HTTPException(status_code=403, detail="Budget exceeded"), SandboxNotReachableError("sandbox down")],
    ids=["refusal", "unreachable-sandbox"],
)
@pytest.mark.parametrize("failed", ["non-streaming", "before-the-stream"])
async def test_a_tool_loop_ended_by_the_gateway_bills_the_rounds_the_provider_answered(
    monkeypatch: pytest.MonkeyPatch, failed: str, ended_by: Exception
) -> None:
    """A refusal of the gateway's own, or a sandbox it cannot reach, can end a loop the provider already answered.

    Those rounds were billed upstream, so they are recorded and settled as a provider failure's are.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    AnsweredRounds(result=_completion(usage=_ANSWERED)).attach(ended_by)

    with pytest.raises(HTTPException):
        if failed == "non-streaming":
            await _run_non_stream(monkeypatch, error=ended_by, reservation=_reservation())
        else:

            async def failing_provider(**kwargs: Any) -> Any:
                raise ended_by

            monkeypatch.setattr(chat, "acompletion", failing_provider)
            await run_single_attempt_stream(
                adapter=chat._ADAPTER,
                ctx=_ctx(GatewayConfig(), db=object(), log_writer=object(), reservation=_reservation()),
                tool_ctx=_tool_ctx(),
                call_kwargs={"model": "openai:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                provider=LLMProvider.OPENAI,
                model="gpt-4",
            )

    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal("0.25")]
    (logged,) = settlement.logged
    billed = logged["usage_override"]
    assert (billed.prompt_tokens, billed.completion_tokens) == (120, 30)


@pytest.mark.asyncio
async def test_a_refusal_before_any_round_is_answered_is_refunded_with_no_row(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    with pytest.raises(HTTPException):
        await _run_non_stream(
            monkeypatch, error=HTTPException(status_code=403, detail="Budget exceeded"), reservation=_reservation()
        )

    assert settlement.refunded == 1
    assert settlement.logged == []


class _AnsweredStrategy:
    """Renders kept rounds as the terminal chunk a finished loop would forward."""

    @staticmethod
    def terminal_events(state: Any, acc: Any) -> list[ChatCompletionChunk]:
        return [_chunk(_ANSWERED)]


@pytest.mark.asyncio
async def test_a_client_leaving_a_tool_loop_owes_the_rounds_it_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round the loop continued past forwards no usage, and a client leaving raises nothing to carry it on."""
    settlement = _Settlement()
    settlement.install(monkeypatch)
    rounds = LoopRounds()
    rounds.keep(cast(Any, _AnsweredStrategy()), (object(), object()))

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        yield _chunk()

    iterator = _build(stream(), GatewayConfig(), loop_rounds=rounds).body_iterator
    await iterator.__anext__()
    await iterator.aclose()

    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal("0.25")]
    (logged,) = settlement.logged
    billed = logged["usage_override"]
    assert (billed.prompt_tokens, billed.completion_tokens) == (120, 30)


def test_a_new_run_of_the_loop_forgets_the_rounds_of_the_last() -> None:
    """A fallover candidate's rounds were settled with its own failure, so the candidate that served starts empty."""
    rounds = LoopRounds()
    rounds.keep(cast(Any, _AnsweredStrategy()), (object(), object()))

    rounds.start()

    assert rounds.answered() is None


class _FoldingStrategy:
    """Folds the earlier rounds' prompt into the round it renders, as the chat loop's usage carrier does."""

    @staticmethod
    def terminal_events(state: dict[str, int], acc: dict[str, int]) -> list[ChatCompletionChunk]:
        state["prompt"] += acc["prompt"]
        prompt = state["prompt"]
        return [_chunk(CompletionUsage(prompt_tokens=prompt, completion_tokens=0, total_tokens=prompt))]


def test_the_rounds_read_the_same_however_often_they_are_rendered() -> None:
    """A failure renders the kept rounds onto its exception, and a client leaving after it reads them again."""
    strategy = cast(Any, _FoldingStrategy())
    answered = ({"prompt": 20}, {"prompt": 10})
    rounds = LoopRounds()
    rounds.keep(strategy, answered)
    failure = RuntimeError("round three failed")

    _carry_answered_stream(failure, strategy, answered)

    carried = AnsweredRounds.of(failure)
    assert carried is not None
    first, second = rounds.answered(), rounds.answered()
    assert first is not None and second is not None
    assert [event.usage.prompt_tokens for event in (*carried.events, *first.events, *second.events)] == [30, 30, 30]


class _RollbackDb:
    def __init__(self) -> None:
        self.rolled_back = 0

    async def rollback(self) -> None:
        self.rolled_back += 1


@pytest.mark.asyncio
async def test_an_answer_whose_settlement_fails_is_still_billed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The provider answered and was paid; a failure writing its row must not record it as free."""
    settlement = _Settlement()
    settlement.install(monkeypatch)
    writes = 0
    record = pipeline.record_usage

    async def first_write_fails(**kwargs: Any) -> Any:
        nonlocal writes
        writes += 1
        if writes == 1:
            raise RuntimeError("row write failed")
        return await record(**kwargs)

    monkeypatch.setattr(pipeline, "record_usage", first_write_fails)
    db = _RollbackDb()

    with pytest.raises(HTTPException):
        await _run_non_stream(monkeypatch, result=_completion(usage=_ANSWERED), reservation=_reservation(), db=db)

    assert db.rolled_back == 1
    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal("0.25")]
    billed = settlement.logged[-1]["usage_override"]
    assert (billed.prompt_tokens, billed.completion_tokens) == (120, 30)


@pytest.mark.asyncio
async def test_an_answer_whose_settlement_fails_after_its_row_is_written_is_charged_on_that_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The writer already has the answer's priced row, which cannot be retracted, so no second one is written."""
    settlement = _Settlement()
    settlement.install(monkeypatch)
    attempts = 0

    async def first_settlement_fails(db: Any, handle: Any, actual_cost: float, *, actual_tokens: int = 0) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement commit failed")
        settlement.reconciled.append(actual_cost)
        settlement.settled_tokens.append(actual_tokens)

    monkeypatch.setattr(pipeline, "reconcile_reservation", first_settlement_fails)
    db = _RollbackDb()

    with pytest.raises(HTTPException):
        await _run_non_stream(monkeypatch, result=_completion(usage=_ANSWERED), reservation=_reservation(), db=db)

    assert db.rolled_back == 1
    assert len(settlement.logged) == 1
    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal("0.25")]
    assert settlement.settled_tokens == [150]


@pytest.mark.asyncio
@pytest.mark.parametrize("cost", [Decimal("0.25"), Decimal(0)], ids=["priced", "free"])
@pytest.mark.parametrize("deployment_paid", [False, True], ids=["own-credential", "deployment-paid"])
async def test_a_locked_plan_settles_the_tokens_of_the_rounds_the_provider_answered(
    monkeypatch: pytest.MonkeyPatch, cost: Decimal, deployment_paid: bool
) -> None:
    """A tool loop that answered locks its plan, so a later failure exhausts it: its rounds settle as on one model."""
    from gateway.services.routing import CompiledPlan
    from gateway.types.attempt import Attempt

    settlement = _Settlement(row_cost=cost)
    settlement.install(monkeypatch)
    granted: list[int] = []
    charged: list[Decimal | None] = []

    class _Grant:
        async def settle(self, tokens: int) -> None:
            granted.append(tokens)

    class _Charge:
        async def settle(self, amount: Decimal | None, **_kwargs: Any) -> None:
            charged.append(amount)

    ctx = _ctx(GatewayConfig(), db=SimpleNamespace(begin_nested=None), log_writer=object(), reservation=_reservation())
    ctx.rate_limit_grant = cast(Any, _Grant())
    ctx.prices = cast(Any, object())
    if deployment_paid:
        ctx.deployment_charge = cast(Any, _Charge())
    ctx.plan = CompiledPlan("policy", [Attempt(1, "openai", LLMProvider.OPENAI, "gpt-4")])
    failure = RuntimeError("context length exceeded")
    AnsweredRounds(result=_completion(usage=_ANSWERED)).attach(failure)
    exhausted = HTTPException(status_code=400, detail="context length exceeded")
    exhausted.__cause__ = failure

    await log_exhausted_plan(ctx, chat._ADAPTER, exhausted)
    await release_reservation(ctx)

    assert settlement.reconciled == [cost]
    assert settlement.settled_tokens == [150]
    assert granted == [150]
    (logged,) = settlement.logged
    assert logged["prices"] is ctx.prices
    assert logged["deployment_paid"] is deployment_paid
    assert charged == ([cost] if deployment_paid else [])


@pytest.mark.asyncio
async def test_client_disconnect_after_reported_usage_bills_it(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(_PARTIAL_USAGE)
        yield _chunk()

    response = _build(stream(), GatewayConfig(), request_id="req-1")
    iterator = response.body_iterator
    await iterator.__anext__()
    await iterator.aclose()

    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal("0.25")]
    (logged,) = settlement.logged
    assert logged["usage_override"].prompt_tokens == 120
    assert logged["request_id"] == "req-1"


def test_estimate_output_tokens_rounds_chars_over_four_up() -> None:
    assert [estimate_output_tokens(n) for n in (-5, 0, 1, 4, 5, 400)] == [0, 0, 1, 1, 2, 100]


def test_streamed_text_chars_reads_chat_deltas_and_responses_text_events() -> None:
    event = SimpleNamespace(type="response.output_text.delta", delta="abc")
    other = SimpleNamespace(type="response.created")
    assert [pipeline._streamed_text_chars(c) for c in (_text_chunk("abcd"), _chunk(), event, other)] == [4, 0, 3, 0]


def test_streamed_text_chars_reads_a_messages_text_and_tool_input_delta() -> None:
    text = SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="abcd"))
    tool = SimpleNamespace(
        type="content_block_delta", delta=SimpleNamespace(type="input_json_delta", partial_json="{}")
    )
    start = SimpleNamespace(type="message_start")
    no_delta = SimpleNamespace(type="content_block_delta")
    assert [pipeline._streamed_text_chars(c) for c in (text, tool, start, no_delta)] == [4, 2, 0, 0]


def test_streamed_text_chars_counts_tool_call_arguments_and_reasoning() -> None:
    """Both are output the provider bills, so an interrupted stream that carried them owes for them."""
    call = SimpleNamespace(function=SimpleNamespace(arguments="abcd"))
    chat_call = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[call]))])
    chat_reasoning = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(reasoning=SimpleNamespace(content="abc")))]
    )
    thinking = SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="thinking_delta", thinking="ab"))
    arguments = SimpleNamespace(type="response.function_call_arguments.delta", delta="abcde")
    reasoning = SimpleNamespace(type="response.reasoning_text.delta", delta="a")
    events = (chat_call, chat_reasoning, thinking, arguments, reasoning)
    assert [pipeline._streamed_text_chars(c) for c in events] == [4, 3, 2, 5, 1]


def test_streamed_text_chars_counts_every_choice() -> None:
    call = SimpleNamespace(function=SimpleNamespace(arguments="abcd"))
    chunk = SimpleNamespace(
        choices=[
            SimpleNamespace(delta=SimpleNamespace(content=None)),
            SimpleNamespace(delta=SimpleNamespace(content="ab", tool_calls=[call])),
        ]
    )
    assert pipeline._streamed_text_chars(chunk) == 6


def test_streamed_text_chars_tolerates_a_chunk_without_a_delta() -> None:
    chunk = SimpleNamespace(choices=[SimpleNamespace(delta=None)])
    assert pipeline._streamed_text_chars(chunk) == 0


def _text_chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="c1",
        choices=[ChunkChoice(delta=ChoiceDelta(content=text), index=0)],
        created=0,
        model="m",
        object="chat.completion.chunk",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("policy", "rows"), [("estimate", 1), ("allow_free", 0)])
async def test_abandoned_stream_before_usage_writes_an_incomplete_estimated_row(
    monkeypatch: pytest.MonkeyPatch, policy: str, rows: int
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        for _ in range(10):
            await asyncio.sleep(0.01)
            yield _text_chunk("abcd" * 2)
        yield _chunk(_PARTIAL_USAGE)

    response = _build(stream(), GatewayConfig(stream_missing_usage_policy=policy), prompt_chars=40, request_id="req-1")
    seen = 0

    async def consume() -> None:
        nonlocal seen
        async for _ in response.body_iterator:
            seen += 1

    # A client disconnect cancels the response's scope, which is what the task group's cancel does here.
    async with anyio.create_task_group() as tg:
        tg.start_soon(consume)
        while seen < 3:
            await asyncio.sleep(0.001)
        tg.cancel_scope.cancel()

    assert len(settlement.logged) == rows
    if rows:
        (logged,) = settlement.logged
        usage = logged["usage_override"]
        assert (usage.prompt_tokens, usage.completion_tokens) == (10, 6)
        assert logged["incomplete"] is True
        assert logged["error"] is None
        assert logged["stream_cut_by"] == "client"
        assert settlement.settled_tokens == [16]
    else:
        assert settlement.refunded == 1


async def _cut_stream(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[ChatCompletionChunk],
    exc: BaseException,
    *,
    policy: str = "estimate",
    prompt_chars: int | None = 40,
) -> _Settlement:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in chunks:
            yield chunk
        raise exc

    await _drain(
        _build(stream(), GatewayConfig(stream_missing_usage_policy=policy), prompt_chars=prompt_chars, request_id="r1")
    )
    return settlement


_TWO_TEXT_CHUNKS = [_text_chunk("abcd" * 2), _text_chunk("abcd" * 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cut",
    [
        streaming.IncompleteStreamError(2),
        httpx.RemoteProtocolError("peer closed connection"),
        ResponsesStreamFailedError("response.failed", "server_error"),
    ],
    ids=["ended-without-completing", "connection-dropped", "responses-stream-failed"],
)
async def test_a_provider_cut_before_usage_writes_an_estimated_error_row(
    monkeypatch: pytest.MonkeyPatch, cut: BaseException
) -> None:
    settlement = await _cut_stream(monkeypatch, _TWO_TEXT_CHUNKS, cut)

    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10, 4, 14)
    assert not logged.get("incomplete")
    assert logged["stream_cut_by"] == "provider"
    assert logged["error"]
    assert settlement.refunded == 0
    assert settlement.settled_tokens == [14]


@pytest.mark.asyncio
async def test_a_provider_cut_bills_the_tool_call_arguments_already_streamed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent writing a file through a tool call is cut after 4,000 characters of its arguments."""
    from any_llm.types.completion import ChoiceDeltaToolCall, ChoiceDeltaToolCallFunction

    call = ChoiceDeltaToolCall(index=0, function=ChoiceDeltaToolCallFunction(arguments="x" * 1000))
    chunk = _text_chunk("").model_copy(update={"choices": [ChunkChoice(delta=ChoiceDelta(tool_calls=[call]), index=0)]})

    settlement = await _cut_stream(monkeypatch, [chunk] * 4, streaming.IncompleteStreamError(4))

    (logged,) = settlement.logged
    assert logged["usage_override"].completion_tokens == 1000


@pytest.mark.asyncio
async def test_a_provider_cut_estimates_only_what_was_streamed_to_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    short = await _cut_stream(monkeypatch, [_text_chunk("abcd")], streaming.IncompleteStreamError(1))
    long = await _cut_stream(monkeypatch, [_text_chunk("abcd" * 50)], streaming.IncompleteStreamError(1))

    assert short.logged[0]["usage_override"].completion_tokens == 1
    assert long.logged[0]["usage_override"].completion_tokens == 50


@pytest.mark.asyncio
async def test_a_provider_cut_after_the_prompt_was_reported_bills_the_streamed_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anthropic reports the prompt in message_start and the output only at the end."""
    started = CompletionUsage(prompt_tokens=120, completion_tokens=1, total_tokens=121)
    chunks = [_text_chunk("").model_copy(update={"usage": started}), _text_chunk("abcd" * 100)]

    settlement = await _cut_stream(monkeypatch, chunks, streaming.IncompleteStreamError(2))

    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (120, 100, 220)
    assert not logged.get("incomplete")
    assert logged["stream_cut_by"] == "provider"


@pytest.mark.asyncio
async def test_a_provider_cut_after_the_final_usage_report_bills_what_the_provider_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The streamed text would estimate 525 tokens, above the 500 the provider reported at the end."""
    reported = CompletionUsage(prompt_tokens=120, completion_tokens=500, total_tokens=620)
    chunks = [_text_chunk("abcd" * 525), _chunk(reported).model_copy(update={"choices": []})]

    settlement = await _cut_stream(monkeypatch, chunks, streaming.IncompleteStreamError(2))

    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (120, 500, 620)
    assert not logged.get("incomplete")
    assert logged["stream_cut_by"] == "provider"


def test_usage_is_final_on_the_event_that_ends_it_and_not_on_the_one_that_starts_it() -> None:
    from test_inline_cost_adapters import _message_delta, _message_start

    usage_only = _chunk(CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)).model_copy(
        update={"choices": []}
    )
    midstream = _text_chunk("hi").model_copy(
        update={"usage": CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)}
    )

    assert pipeline._is_final_usage(usage_only) is True
    assert pipeline._is_final_usage(_chunk()) is True
    assert pipeline._is_final_usage(midstream) is False
    assert pipeline._is_final_usage(_message_delta()) is True
    assert pipeline._is_final_usage(_message_start()) is False
    assert pipeline._is_final_usage(SimpleNamespace(type="response.completed")) is True
    assert pipeline._is_final_usage(SimpleNamespace(type="response.created")) is False


# Running usage on a chunk that has not finished, as a provider that reports usage on every chunk sends it.
_BRIDGED_CUT_USAGE = {
    "prompt_tokens": 100_000,
    "completion_tokens": 5,
    "total_tokens": 100_005,
    "prompt_tokens_details": {"cached_tokens": 99_000},
}


def _bridged_chunk(text: str, usage: Any = None) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "cmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "mistral-small-latest",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
            "usage": usage,
        }
    )


async def _bridged_cut_stream(text: str, usage: dict[str, Any] = _BRIDGED_CUT_USAGE) -> AsyncIterator[Any]:
    """A Responses stream bridged to chat completions, whose provider reports usage and then stops short."""

    async def chunks() -> AsyncIterator[ChatCompletionChunk]:
        yield _bridged_chunk(text, usage=usage)
        # Long enough for a keepalive to go out, so the read runs in the keepalive's own task.
        await asyncio.sleep(0.05)

    async def fake_acompletion(**_kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        return chunks()

    with patch("gateway.services.inference._responses_bridge.acompletion", new=fake_acompletion):
        stream = await aresponses_via_chat_completions(
            provider=LLMProvider.MISTRAL, model="mistral-small-latest", api_key="sk", input_data="hi", stream=True
        )
    return cast(AsyncIterator[Any], stream)


async def _settle_bridged_cut(
    monkeypatch: pytest.MonkeyPatch, stream: AsyncIterator[Any], policy: str = "estimate"
) -> tuple[_Settlement, list[str]]:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    config = GatewayConfig(stream_missing_usage_policy=policy, streaming_keepalive_interval_ms=10)
    frames = await _drain(_build(stream, config, prompt_chars=40, adapter=responses._ADAPTER))
    return settlement, frames


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["estimate", "fail", "allow_free"])
async def test_a_cut_bridged_responses_stream_bills_the_usage_the_provider_already_sent(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """A provider without a Responses API reported a 100,000-token cached prompt before its stream was cut.

    No event the client saw carried that usage, so without it the row would bill an estimate of a
    40-character prompt, or nothing at all.
    """
    settlement, frames = await _settle_bridged_cut(monkeypatch, await _bridged_cut_stream("partial"), policy)

    assert any(frame.startswith(": keepalive") for frame in frames)
    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (100_000, 5, 100_005)
    assert cache_read_tokens_of(usage) == 99_000
    assert logged["stream_cut_by"] == "provider"
    assert logged["error"]
    assert settlement.settled_tokens == [100_005]


@pytest.mark.asyncio
async def test_a_cut_bridged_responses_stream_tops_up_only_the_output_the_report_does_not_cover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 200 characters streamed estimate 50 output tokens, more than the 5 reported: the output is raised to 50.

    The reported prompt stands, and is not estimated again on top of what the provider counted.
    """
    settlement, _ = await _settle_bridged_cut(monkeypatch, await _bridged_cut_stream("abcd" * 50))

    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (100_000, 50, 100_050)
    assert cache_read_tokens_of(usage) == 99_000


@pytest.mark.asyncio
async def test_a_cut_bridged_tool_loop_round_adds_to_the_rounds_it_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loop answered 10 in and 5 out before a round that reported 20 in and 7 out was cut: it owes 30 and 12."""

    async def answered_round(**_kwargs: Any) -> ChatCompletion:
        return _completion(usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    with patch("gateway.services.inference._responses_bridge.acompletion", new=answered_round):
        answered = await aresponses_via_chat_completions(
            provider=LLMProvider.MISTRAL, model="mistral-small-latest", api_key="sk", input_data="hi"
        )
    cut_round = await _bridged_cut_stream("partial", {"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27})

    async def loop() -> AsyncIterator[Any]:
        try:
            async for event in cut_round:
                yield event
        except Exception as exc:
            AnsweredRounds(result=answered).attach(exc)
            raise

    settlement, _ = await _settle_bridged_cut(monkeypatch, loop(), "fail")

    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (30, 12, 42)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "exc", "policy", "prompt_chars"),
    [
        (_TWO_TEXT_CHUNKS, streaming.IncompleteStreamError(2), "allow_free", 40),
        (_TWO_TEXT_CHUNKS, streaming.IncompleteStreamError(2), "fail", 40),
    ],
    ids=["allow_free", "fail"],
)
async def test_a_provider_cut_that_owes_no_estimate_is_still_attributed_to_the_provider(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[ChatCompletionChunk],
    exc: BaseException,
    policy: str,
    prompt_chars: int | None,
) -> None:
    settlement = await _cut_stream(monkeypatch, chunks, exc, policy=policy, prompt_chars=prompt_chars)

    (logged,) = settlement.logged
    assert not logged.get("incomplete")
    assert logged["stream_cut_by"] == "provider"
    assert logged["usage_override"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "exc"),
    [
        (_TWO_TEXT_CHUNKS, HTTPException(status_code=422, detail="tool loop cap")),
        (_TWO_TEXT_CHUNKS, RuntimeError("chunk formatting failed")),
        ([], httpx.RemoteProtocolError("dropped before any chunk")),
    ],
    ids=["gateway-refusal", "gateway-bug", "stream-never-started"],
)
async def test_a_failure_that_is_not_a_provider_cut_is_not_attributed_or_estimated(
    monkeypatch: pytest.MonkeyPatch, chunks: list[ChatCompletionChunk], exc: BaseException
) -> None:
    settlement = await _cut_stream(monkeypatch, chunks, exc)

    (logged,) = settlement.logged
    assert not logged.get("incomplete")
    assert logged["stream_cut_by"] is None
    assert logged["usage_override"] is None


@pytest.mark.asyncio
async def test_a_provider_cut_of_unknown_request_size_still_bills_the_streamed_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool loop passes no request size; the output the client received is still owed."""
    settlement = await _cut_stream(monkeypatch, _TWO_TEXT_CHUNKS, streaming.IncompleteStreamError(2), prompt_chars=None)

    (logged,) = settlement.logged
    usage = logged["usage_override"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (0, 4, 4)
    assert logged["stream_cut_by"] == "provider"


@pytest.mark.asyncio
async def test_a_free_models_cut_settles_its_tokens_instead_of_refunding(monkeypatch: pytest.MonkeyPatch) -> None:
    """A row that costs nothing still has tokens for the token ceiling to count."""
    settlement = _Settlement(row_cost=Decimal(0))
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in _TWO_TEXT_CHUNKS:
            yield chunk
        raise streaming.IncompleteStreamError(2)

    await _drain(_build(stream(), GatewayConfig(stream_missing_usage_policy="estimate"), prompt_chars=40))

    assert settlement.refunded == 0
    assert settlement.reconciled == [Decimal(0)]
    assert settlement.settled_tokens == [14]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [TimeoutError("tool call timed out"), sqlalchemy_exc.TimeoutError("QueuePool limit reached")],
    ids=["asyncio-timeout", "database-pool-timeout"],
)
async def test_a_gateway_side_timeout_is_not_a_provider_cut(
    monkeypatch: pytest.MonkeyPatch, exc: BaseException
) -> None:
    settlement = await _cut_stream(monkeypatch, _TWO_TEXT_CHUNKS, exc)

    (logged,) = settlement.logged
    assert logged["stream_cut_by"] is None
    assert logged["usage_override"] is None


@pytest.mark.asyncio
async def test_a_provider_read_timeout_is_a_provider_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = await _cut_stream(monkeypatch, _TWO_TEXT_CHUNKS, httpx.ReadTimeout("provider went quiet"))

    (logged,) = settlement.logged
    assert logged["stream_cut_by"] == "provider"
    assert logged["usage_override"] is not None


def test_a_provider_cut_row_is_an_error_and_a_client_abandon_is_incomplete() -> None:
    assert pipeline._row_status(error="dropped", attribution=None) == "error"
    assert pipeline._row_status(error=None, attribution=None, incomplete=True) == "incomplete"


def test_settle_cut_stream_never_raises_the_reported_output() -> None:
    reported = CompletionUsage(prompt_tokens=10, completion_tokens=9, total_tokens=19)

    def settle(streamed_chars: int, usage: CompletionUsage | None, *, final: bool = False) -> Any:
        return settle_cut_stream(
            policy="estimate",
            prompt_chars=40,
            streamed_chars=streamed_chars,
            reported_usage=usage,
            usage_is_final=final,
        )

    assert settle(8, reported) is None
    assert settle(400, reported, final=True) is None
    usage = settle(400, reported)
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10, 100, 110)
    unreported_prompt = CompletionUsage(prompt_tokens=0, completion_tokens=1, total_tokens=1)
    usage = settle(400, unreported_prompt)
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10, 100, 110)


def test_settle_cut_stream_estimates_an_unreported_prompt_even_when_the_output_is_covered() -> None:
    """A provider that counts output per chunk and the prompt only at the end has not reported the prompt."""
    output_only = CompletionUsage(prompt_tokens=0, completion_tokens=50, total_tokens=50)

    usage = settle_cut_stream(
        policy="estimate", prompt_chars=40, streamed_chars=8, reported_usage=output_only, usage_is_final=False
    )

    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10, 50, 60)


def test_settle_cut_stream_keeps_a_prompt_served_entirely_from_the_cache() -> None:
    """Anthropic reports input_tokens=0 when cache reads cover the prompt; those are billed on their own."""
    cached = GatewayUsage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        cache_read_tokens=50_000,
        cache_tokens_in_prompt=False,
    )

    usage = settle_cut_stream(
        policy="estimate", prompt_chars=200_000, streamed_chars=400, reported_usage=cached, usage_is_final=False
    )

    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (0, 100, 100)
    assert cache_read_tokens_of(usage) == 50_000


@pytest.mark.asyncio
async def test_completed_stream_row_carries_the_request_id(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(_PARTIAL_USAGE)

    await _drain(_build(stream(), GatewayConfig(), request_id="req-1"))

    (logged,) = settlement.logged
    assert logged["request_id"] == "req-1"


@pytest.mark.asyncio
async def test_completed_stream_row_carries_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(_PARTIAL_USAGE)

    await _drain(_build(stream(), GatewayConfig(), source_label="s-abc"))

    (logged,) = settlement.logged
    assert logged["source_label"] == "s-abc"


def _no_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful row resolves its model's rate even without usage, in case it is priced per request."""

    async def organization_for_workspace_id(db: Any, workspace_id: uuid.UUID | None) -> None:
        return None

    async def resolve_model_pricing(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(pipeline, "organization_for_workspace_id", organization_for_workspace_id)
    monkeypatch.setattr(pipeline, "resolve_model_pricing", resolve_model_pricing)


class _FakeLogWriter:
    def __init__(self) -> None:
        self.put_rows: list[Any] = []

    async def put(self, row: Any) -> bool:
        self.put_rows.append(row)
        return True


@pytest.mark.asyncio
async def test_log_usage_skips_the_workspace_lookup_when_given_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole point of threading ``workspace_id`` through: a caller that
    already resolved it must not pay ``workspace_for_key_id``'s own lookup a
    second time. For a master-key request (``api_key_id=None``) that lookup is
    the un-memoized ``default_workspace_id`` query the preamble already paid.
    """
    lookups = 0

    async def counting_workspace_for_key_id(db: Any, api_key_id: str | None) -> uuid.UUID:
        nonlocal lookups
        lookups += 1
        return uuid.uuid4()

    monkeypatch.setattr(pipeline, "workspace_for_key_id", counting_workspace_for_key_id)
    _no_pricing(monkeypatch)
    workspace_id = uuid.uuid4()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, _FakeLogWriter()),
        api_key_id=None,
        model="gpt-4",
        provider="openai",
        endpoint="/v1/chat/completions",
        workspace_id=workspace_id,
    )

    assert lookups == 0


@pytest.mark.asyncio
async def test_log_usage_stores_the_request_id_as_the_group_of_an_unrouted_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrouted row has no attribution, and is findable by ``Otari-Request-ID`` all the same."""
    _no_pricing(monkeypatch)
    writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model="gpt-4",
        provider="openai",
        endpoint="/v1/chat/completions",
        workspace_id=uuid.uuid4(),
        request_id="req-1",
    )

    (row,) = writer.put_rows
    assert row.request_group_id == "req-1"
    assert row.policy_name is None


def test_a_usage_row_names_its_session_by_the_trace_id_it_is_traced_under() -> None:
    session = SessionRef(source="client", key="chat-42")
    workspace_id = uuid.uuid4()

    assert pipeline._session_trace_id(session, workspace_id, "user-1", "key-1") == session.trace_id(
        workspace_id, "user-1", "key-1"
    )
    assert pipeline._session_trace_id(None, workspace_id, "user-1", "key-1") is None


@pytest.mark.asyncio
async def test_log_usage_stores_the_session_as_the_source_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gateway row names its session, so usage groups by the sessions the Sessions page lists."""
    _no_pricing(monkeypatch)
    writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model="gpt-4",
        provider="openai",
        endpoint="/v1/chat/completions",
        workspace_id=uuid.uuid4(),
        source_label="s-abc",
    )

    (row,) = writer.put_rows
    assert row.source_label == "s-abc"


@pytest.mark.parametrize("paid", [False, True])
@pytest.mark.asyncio
async def test_log_usage_stores_whether_the_deployment_paid(monkeypatch: pytest.MonkeyPatch, paid: bool) -> None:
    _no_pricing(monkeypatch)
    writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model="gpt-4",
        provider="openai",
        endpoint="/v1/chat/completions",
        workspace_id=uuid.uuid4(),
        deployment_paid=paid,
    )

    (row,) = writer.put_rows
    assert row.deployment_paid is paid


@pytest.mark.asyncio
async def test_log_usage_still_resolves_the_workspace_when_not_given_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback stays intact for the callers that have no context to draw
    ``workspace_id`` from (a rejection logged before one exists, the vision
    side-call)."""
    lookups = 0
    resolved = uuid.uuid4()

    async def counting_workspace_for_key_id(db: Any, api_key_id: str | None) -> uuid.UUID:
        nonlocal lookups
        lookups += 1
        return resolved

    monkeypatch.setattr(pipeline, "workspace_for_key_id", counting_workspace_for_key_id)
    _no_pricing(monkeypatch)
    log_writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, log_writer),
        api_key_id=None,
        model="gpt-4",
        provider="openai",
        endpoint="/v1/chat/completions",
    )

    assert lookups == 1
    assert log_writer.put_rows[0].workspace_id == resolved


def _stub_pricing(monkeypatch: pytest.MonkeyPatch, resolved: ResolvedPricing | None) -> None:
    async def workspace_for_key_id(db: Any, api_key_id: str | None) -> uuid.UUID:
        return uuid.uuid4()

    async def organization_for_workspace_id(db: Any, workspace_id: uuid.UUID | None) -> None:
        return None

    async def resolve_model_pricing(*args: Any, **kwargs: Any) -> ResolvedPricing | None:
        return resolved

    monkeypatch.setattr(pipeline, "workspace_for_key_id", workspace_for_key_id)
    monkeypatch.setattr(pipeline, "organization_for_workspace_id", organization_for_workspace_id)
    monkeypatch.setattr(pipeline, "resolve_model_pricing", resolve_model_pricing)
    monkeypatch.setattr(pipeline, "_unpriced_warned_at", {})


async def _settle(model: str) -> Any:
    writer = _FakeLogWriter()
    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model=model,
        provider="gemini",
        endpoint="/v1/chat/completions",
        usage_override=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    return writer.put_rows[0]


async def _settle_without_usage(unit: str, cost_override: Decimal) -> Any:
    """A row written with a fixed amount and no usage, as the missing-usage estimate policy writes it."""
    writer = _FakeLogWriter()
    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model="gpt-4",
        provider="openai",
        endpoint="/v1/chat/completions",
        cost_override=cost_override,
    )
    return writer.put_rows[0]


@pytest.mark.asyncio
async def test_an_estimate_settles_a_stream_without_usage_only_at_a_rate_with_a_completion_meter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rate(unit: str) -> ResolvedPricing:
        pricing = ModelPricing(
            model_key="openai:gpt-4", input_price_per_million=Decimal(1), output_price_per_million=Decimal(1), unit=unit
        )
        return ResolvedPricing(pricing, "deployment", "openai:gpt-4")

    _stub_pricing(monkeypatch, rate("token"))
    assert (await _settle_without_usage("token", Decimal("0.5"))).cost == Decimal("0.5")

    # The rate held nothing, so the row keeps no cost rather than a zero that reads as priced.
    _stub_pricing(monkeypatch, rate("second"))
    assert (await _settle_without_usage("second", Decimal(0))).cost is None

    # An unpriced model records the zero its estimate was, as it always has.
    _stub_pricing(monkeypatch, None)
    assert (await _settle_without_usage("token", Decimal(0))).cost == Decimal(0)


@pytest.fixture
def gateway_caplog(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """``caplog`` attached to the gateway logger, which does not propagate to root."""
    gateway_logger = logging.getLogger("gateway")
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        yield caplog
    finally:
        gateway_logger.removeHandler(caplog.handler)


def _unpriced_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "No pricing configured" in r.getMessage()]


@pytest.mark.asyncio
async def test_unpriced_settlement_warns_once_per_model(
    monkeypatch: pytest.MonkeyPatch, gateway_caplog: pytest.LogCaptureFixture
) -> None:
    """An unpriced model is logged once per interval, not once per request (#1625)."""
    _stub_pricing(monkeypatch, None)

    row = await _settle("gemini-3.7-flash")
    await _settle("gemini-3.7-flash")
    await _settle("gemini-3.8-flash")

    assert row.cost is None
    warnings = _unpriced_warnings(gateway_caplog)
    assert len(warnings) == 2
    assert "'gemini:gemini-3.7-flash'" in warnings[0]
    assert "'gemini:gemini-3.8-flash'" in warnings[1]


@pytest.mark.asyncio
async def test_unpriced_settlement_warns_again_after_the_interval(
    monkeypatch: pytest.MonkeyPatch, gateway_caplog: pytest.LogCaptureFixture
) -> None:
    _stub_pricing(monkeypatch, None)

    await _settle("gemini-3.7-flash")
    await _settle("gemini-3.7-flash")
    assert len(_unpriced_warnings(gateway_caplog)) == 1

    # Backdate the last warning past the interval rather than patching the clock,
    # which the event loop reads too.
    pipeline._unpriced_warned_at["gemini:gemini-3.7-flash"] -= pipeline.UNPRICED_WARNING_INTERVAL_S
    await _settle("gemini-3.7-flash")

    assert len(_unpriced_warnings(gateway_caplog)) == 2


def test_unpriced_warning_map_at_capacity_drops_expired_entries_first(
    monkeypatch: pytest.MonkeyPatch, gateway_caplog: pytest.LogCaptureFixture
) -> None:
    """A full map keeps live suppressions, so a recently warned model stays quiet."""
    now = time.monotonic()
    cap = pipeline._UNPRICED_WARNING_MAX_MODELS
    warned = {f"p:expired-{i}": now - pipeline.UNPRICED_WARNING_INTERVAL_S - 1 for i in range(cap - 1)}
    warned["p:recent"] = now
    monkeypatch.setattr(pipeline, "_unpriced_warned_at", warned)

    pipeline._warn_unpriced_model("p:new")
    pipeline._warn_unpriced_model("p:recent")

    assert set(pipeline._unpriced_warned_at) == {"p:recent", "p:new"}
    warnings = _unpriced_warnings(gateway_caplog)
    assert len(warnings) == 1
    assert "'p:new'" in warnings[0]


def test_unpriced_warning_map_at_capacity_evicts_only_the_oldest(
    monkeypatch: pytest.MonkeyPatch, gateway_caplog: pytest.LogCaptureFixture
) -> None:
    now = time.monotonic()
    cap = pipeline._UNPRICED_WARNING_MAX_MODELS
    warned = {f"p:live-{i}": now - i for i in range(cap)}
    monkeypatch.setattr(pipeline, "_unpriced_warned_at", warned)
    oldest = f"p:live-{cap - 1}"

    pipeline._warn_unpriced_model("p:new")
    pipeline._warn_unpriced_model("p:live-0")

    assert len(pipeline._unpriced_warned_at) == cap
    assert oldest not in pipeline._unpriced_warned_at
    assert "p:new" in pipeline._unpriced_warned_at
    assert len(_unpriced_warnings(gateway_caplog)) == 1


@pytest.mark.asyncio
async def test_priced_settlement_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, gateway_caplog: pytest.LogCaptureFixture
) -> None:
    pricing = ModelPricing(
        model_key="gemini:gemini-2.5-flash", input_price_per_million=1.0, output_price_per_million=2.0
    )
    _stub_pricing(monkeypatch, ResolvedPricing(pricing, "deployment"))

    row = await _settle("gemini-2.5-flash")

    assert row.cost is not None
    assert _unpriced_warnings(gateway_caplog) == []


def _deployment_rate() -> ResolvedPricing:
    pricing = ModelPricing(
        model_key="gemini:gemini-2.5-flash", input_price_per_million=1.0, output_price_per_million=2.0
    )
    return ResolvedPricing(pricing, "deployment", "gemini:gemini-2.5-flash", datetime(2026, 9, 1, tzinfo=UTC))


@pytest.mark.asyncio
async def test_priced_settlement_records_its_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    """The row names the rate that priced it, so it can say why it costs what it does (#782)."""
    _stub_pricing(monkeypatch, _deployment_rate())

    row = await _settle("gemini-2.5-flash")

    assert row.cost is not None
    assert row.pricing_source == "deployment"
    assert row.pricing_reference == "gemini:gemini-2.5-flash"
    assert row.pricing_effective_at == datetime(2026, 9, 1, tzinfo=UTC)
    assert row.pricing_version is None
    assert row.calculated_at == row.timestamp


@pytest.mark.asyncio
async def test_unpriced_settlement_records_no_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_pricing(monkeypatch, None)

    row = await _settle("gemini-3.7-flash")

    assert row.cost is None
    assert (row.pricing_source, row.pricing_reference, row.pricing_effective_at, row.calculated_at) == (
        None,
        None,
        None,
        None,
    )


@pytest.mark.asyncio
async def test_cost_override_settlement_names_no_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed amount billed in place of the rate is not that rate's work."""
    _stub_pricing(monkeypatch, _deployment_rate())
    writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model="gemini-2.5-flash",
        provider="gemini",
        endpoint="/v1/chat/completions",
        usage_override=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        cost_override=Decimal("0.5"),
    )

    row = writer.put_rows[0]
    assert row.cost == Decimal("0.5")
    assert (row.pricing_source, row.pricing_reference, row.pricing_effective_at) == (None, None, None)
    assert row.calculated_at == row.timestamp


@pytest.mark.asyncio
async def test_unreported_cache_reads_are_stored_null_for_traces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Billing treats an omitted cache count as zero, but the trace must not claim the provider reported zero."""
    _stub_pricing(monkeypatch, _deployment_rate())
    writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model="gemini-2.5-flash",
        provider="gemini",
        endpoint="/v1/chat/completions",
        usage_override=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        cost_override=Decimal("0.5"),
    )

    row = writer.put_rows[0]
    assert row.cache_read_tokens is None
    assert row.cost == Decimal("0.5")


# OpenRouter's usage on the first row of mozilla-ai/otari#3029: 78 in (48 cached), 25 out.
_OPENROUTER_USAGE = {
    "prompt_tokens": 78,
    "completion_tokens": 25,
    "total_tokens": 103,
    "prompt_tokens_details": {"cached_tokens": 48},
    "cost": 0.00001015,
    "is_byok": False,
    "cost_details": {"upstream_inference_cost": 0.00001015},
}


def _openrouter_rate(*, origin: str | None, source: PriceSource = "organization") -> ResolvedPricing:
    pricing = ModelPricing(
        model_key="openrouter:openai/gpt-oss-120b",
        input_price_per_million=Decimal("0.15"),
        output_price_per_million=Decimal("0.60"),
        cache_read_price_per_million=Decimal("0.075"),
        origin=origin,
    )
    return ResolvedPricing(pricing, source, "row-id", datetime(2026, 9, 1, tzinfo=UTC))


async def _settle_openrouter(
    usage: dict[str, Any] | None, *, provider: str = "openrouter", at_least: EstimateInputs | None = None
) -> tuple[Any, LoggedUsage]:
    writer = _FakeLogWriter()
    logged = await pipeline.record_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id=None,
        model="openai/gpt-oss-120b",
        provider=provider,
        endpoint="/v1/chat/completions",
        usage_override=CompletionUsage.model_validate(usage) if usage is not None else None,
        at_least=at_least,
        incomplete=at_least is not None,
        stream_cut_by="client" if at_least is not None else None,
    )
    return writer.put_rows[0], logged


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [0, 48])
async def test_gateway_span_includes_rates_even_for_unused_cache_meters(
    monkeypatch: pytest.MonkeyPatch, cached: int
) -> None:
    _stub_pricing(monkeypatch, _openrouter_rate(origin=None))
    row, _ = await _settle_openrouter({**_OPENROUTER_USAGE, "prompt_tokens_details": {"cached_tokens": cached}})
    trace = RequestTrace(
        request_id="req-1",
        workspace_id=uuid.uuid4(),
        user_id=None,
        api_key_id=None,
        endpoint=row.endpoint,
        started_at=row.timestamp,
        max_spans=10,
    )
    trace.record_llm_call(_llm_call(row))

    [span] = trace.spans
    assert {key: value for key, value in span.attributes.items() if key.startswith("otari.llm.rate.")} == {
        "otari.llm.rate.input": "0.15",
        "otari.llm.rate.output": "0.6",
        "otari.llm.rate.cache_read": "0.075",
        "otari.llm.rate.cache_write": "0.15",
    }


# 10,000 prompt tokens and 1,000 output: $0.0015 + $0.0006 at the seeded OpenRouter rate.
_LEFT_HOLD = EstimateInputs(prompt_chars=40_000, max_output_tokens=1_000, default_output_tokens=10)


@pytest.mark.asyncio
async def test_a_stream_left_before_its_final_usage_is_charged_at_least_its_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cost OpenRouter stated for the rounds it answered does not settle the round in flight at nothing."""
    _stub_pricing(monkeypatch, _openrouter_rate(origin="seed"))

    row, logged = await _settle_openrouter(_OPENROUTER_USAGE, at_least=_LEFT_HOLD)
    assert row.cost == Decimal("0.002100")
    assert (logged.pricing_source, row.pricing_source, row.pricing_breakdown) == (None, None, None)
    # The row keeps the tokens the provider reported, not the hold's.
    assert (row.prompt_tokens, row.completion_tokens) == (78, 25)

    nothing_reported, _ = await _settle_openrouter(None, at_least=_LEFT_HOLD)
    assert nothing_reported.cost == Decimal("0.002100")

    stored = dataclasses.replace(_LEFT_HOLD, prompt_chars=40, stored_context_tokens=20_000)
    continued, _ = await _settle_openrouter(None, at_least=stored)
    # A continued turn holds its stored context: 20,000 prompt tokens.
    assert continued.cost == Decimal("0.003600")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolved",
    [pytest.param(_openrouter_rate(origin="seed"), id="seeded"), pytest.param(None, id="unpriced")],
)
async def test_a_stated_cost_above_the_hold_settles_a_stream_left_before_its_final_usage(
    monkeypatch: pytest.MonkeyPatch, resolved: ResolvedPricing | None
) -> None:
    _stub_pricing(monkeypatch, resolved)
    tiny = EstimateInputs(prompt_chars=4, max_output_tokens=1, default_output_tokens=1)

    row, logged = await _settle_openrouter(_OPENROUTER_USAGE, at_least=tiny)

    assert (row.cost, logged.pricing_source) == (Decimal("0.000010"), "reported")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolved",
    [
        pytest.param(_openrouter_rate(origin="seed"), id="seeded"),
        pytest.param(_openrouter_rate(origin=None, source="defaults"), id="defaults"),
        pytest.param(None, id="unpriced"),
    ],
)
async def test_a_charge_openrouter_states_settles_in_place_of_a_rate_nobody_chose(
    monkeypatch: pytest.MonkeyPatch, resolved: ResolvedPricing | None
) -> None:
    """A seeded rate is one headline price, and OpenRouter's moves with its upstream (mozilla-ai/otari#3029)."""
    _stub_pricing(monkeypatch, resolved)

    row, logged = await _settle_openrouter(_OPENROUTER_USAGE)

    assert row.cost == Decimal("0.000010")
    assert logged == LoggedUsage(Decimal("0.000010"), "reported", None, tool_cost=Decimal(0))
    assert (row.pricing_source, row.pricing_reference, row.pricing_effective_at) == ("reported", None, None)
    assert (row.billing_meters, row.pricing_breakdown) == (None, None)
    assert not _llm_call(row).token_rates
    assert row.calculated_at == row.timestamp
    assert pipeline.inline_settlement(logged) is not None


async def _openrouter_stream_ends(ends: str) -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk(CompletionUsage.model_validate(_OPENROUTER_USAGE)).model_copy(
        update={"choices": [ChunkChoice(delta=ChoiceDelta(content="hi"), finish_reason=None, index=0)]}
    )
    if ends == "error":
        raise RuntimeError("upstream broke")
    yield _chunk()


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["error", "abandoned"])
async def test_a_named_openrouter_instance_keeps_its_stated_charge_on_a_stream_that_fails_or_is_left(
    monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    _stub_pricing(monkeypatch, _openrouter_rate(origin="seed"))
    monkeypatch.setattr(pipeline, "reconcile_reservation", AsyncMock())
    monkeypatch.setattr(pipeline, "refund_reservation", AsyncMock())
    monkeypatch.setattr(pipeline_settlement, "metadata_entry", lambda *_: SimpleNamespace(reasoning=False))
    writer = _FakeLogWriter()
    response = build_streaming_response(
        report_refusal=lambda _exc: None,
        adapter=chat._ADAPTER,
        stream=_openrouter_stream_ends(ends),
        provider="openrouter-eu",
        provider_type="openrouter",
        model="openai/gpt-oss-120b",
        config=GatewayConfig(),
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id="key-1",
        user_id="user-1",
        rate_limit_info=None,
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
        organization_id=_ORGANIZATION_ID,
        uow=cast(Any, AsyncMock()),
    )

    if ends == "error":
        await _drain(response)
    else:
        await _abandon(response)

    (row,) = writer.put_rows
    assert (row.cost, row.pricing_source) == (Decimal("0.000010"), "reported")


@pytest.mark.asyncio
async def test_a_rate_somebody_set_prices_an_openrouter_call_over_its_stated_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_pricing(monkeypatch, _openrouter_rate(origin="api"))

    row, logged = await _settle_openrouter(_OPENROUTER_USAGE)

    # 30 x 0.15 + 48 x 0.075 + 25 x 0.60 micro-dollars.
    assert row.cost == Decimal("0.000023")
    assert logged.pricing_source == "organization"


@pytest.mark.asyncio
async def test_a_byok_openrouter_call_settles_at_its_fee_and_the_upstream_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_pricing(monkeypatch, _openrouter_rate(origin="seed"))
    usage = _OPENROUTER_USAGE | {
        "cost": 0.000001,
        "is_byok": True,
        "cost_details": {"upstream_inference_cost": 0.00002},
    }

    row, _ = await _settle_openrouter(usage)

    assert row.cost == Decimal("0.000021")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "provider"),
    [
        pytest.param(_OPENROUTER_USAGE, "together", id="another-provider"),
        pytest.param(_OPENROUTER_USAGE | {"cost": "0.00001015"}, "openrouter", id="not-a-number"),
        pytest.param(_OPENROUTER_USAGE | {"cost": True}, "openrouter", id="a-bool"),
        pytest.param(_OPENROUTER_USAGE | {"cost": -1.0}, "openrouter", id="negative"),
        pytest.param(_OPENROUTER_USAGE | {"cost": float("nan")}, "openrouter", id="nan"),
        pytest.param(_OPENROUTER_USAGE | {"is_byok": True, "cost_details": None}, "openrouter", id="byok-no-upstream"),
        pytest.param(
            _OPENROUTER_USAGE | {"cost": -0.01, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.02}},
            "openrouter",
            id="byok-negative-part",
        ),
        pytest.param(
            _OPENROUTER_USAGE | {"cost": 1e308, "is_byok": True, "cost_details": {"upstream_inference_cost": 1e308}},
            "openrouter",
            id="byok-overflow",
        ),
    ],
)
async def test_a_charge_nobody_can_read_leaves_the_seeded_rate_to_price_the_call(
    monkeypatch: pytest.MonkeyPatch, usage: dict[str, Any], provider: str
) -> None:
    _stub_pricing(monkeypatch, _openrouter_rate(origin="seed"))

    row, logged = await _settle_openrouter(usage, provider=provider)

    assert row.cost == Decimal("0.000023")
    assert logged.pricing_source == "organization"


@pytest.mark.asyncio
async def test_oversized_pricing_reference_is_recorded_as_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model key past the column's length must not fail the row's insert."""
    rate = _deployment_rate()
    _stub_pricing(monkeypatch, rate._replace(reference="k" * (PRICING_REFERENCE_MAX_LENGTH + 1)))

    row = await _settle("gemini-2.5-flash")

    assert row.cost is not None
    assert row.pricing_source == "deployment"
    assert row.pricing_reference is None


@pytest.mark.asyncio
async def test_log_usage_writes_provider_latency_ms_onto_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one call site that actually populates the column (otari#337): a
    unit test on ``provider_latency_ms_of`` alone never exercises this line."""
    monkeypatch.setattr(pipeline, "organization_for_workspace_id", AsyncMock(return_value=None))
    monkeypatch.setattr(pipeline, "resolve_model_pricing", AsyncMock(return_value=None))
    workspace_id = uuid.uuid4()
    log_writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, log_writer),
        api_key_id=None,
        model="llama-3.1-8b-instant",
        provider="groq",
        endpoint="/v1/chat/completions",
        workspace_id=workspace_id,
        usage_override=CompletionUsage.model_construct(
            prompt_tokens=10, completion_tokens=5, total_tokens=15, total_time=0.25
        ),
    )

    assert log_writer.put_rows[0].provider_latency_ms == 250


@pytest.mark.asyncio
async def test_log_usage_provider_latency_lookup_uses_provider_type_not_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A named instance (``groq-prod``) does not appear in the latency table;
    only its resolved implementation (``groq``) does. Without ``provider_type``
    the lookup misses and the column stays NULL even though the field is
    present, which is the bug coderabbitai flagged on PR #1117."""
    monkeypatch.setattr(pipeline, "organization_for_workspace_id", AsyncMock(return_value=None))
    monkeypatch.setattr(pipeline, "resolve_model_pricing", AsyncMock(return_value=None))
    log_writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, log_writer),
        api_key_id=None,
        model="llama-3.1-8b-instant",
        provider="groq-prod",
        provider_type="groq",
        endpoint="/v1/chat/completions",
        workspace_id=uuid.uuid4(),
        usage_override=CompletionUsage.model_construct(
            prompt_tokens=10, completion_tokens=5, total_tokens=15, total_time=0.25
        ),
    )

    row = log_writer.put_rows[0]
    assert row.provider_latency_ms == 250
    # The instance name still keys the row, per the coderabbit note: latency
    # resolution must not change what usage/pricing keys on.
    assert row.provider == "groq-prod"


@pytest.mark.asyncio
async def test_log_usage_provider_latency_lookup_falls_back_to_provider_without_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller with no resolved provider_type (none exists yet) keeps the
    prior behavior: latency capture is a no-op rather than wrong."""
    monkeypatch.setattr(pipeline, "organization_for_workspace_id", AsyncMock(return_value=None))
    monkeypatch.setattr(pipeline, "resolve_model_pricing", AsyncMock(return_value=None))
    log_writer = _FakeLogWriter()

    await log_usage(
        db=cast(Any, object()),
        log_writer=cast(Any, log_writer),
        api_key_id=None,
        model="llama-3.1-8b-instant",
        provider="groq-prod",
        endpoint="/v1/chat/completions",
        workspace_id=uuid.uuid4(),
        usage_override=CompletionUsage.model_construct(
            prompt_tokens=10, completion_tokens=5, total_tokens=15, total_time=0.25
        ),
    )

    assert log_writer.put_rows[0].provider_latency_ms is None


@pytest.mark.asyncio
async def test_stream_settlement_forwards_the_contexts_workspace_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """``ctx.workspace_id``, already resolved once in the preamble, reaches
    ``log_usage`` rather than being silently dropped and re-derived there
    (otari#643 follow-up: a master-key request must not pay the un-memoized
    default-workspace lookup twice for one request).
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    workspace_id = uuid.uuid4()

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    await _drain(_build(stream(), GatewayConfig(), workspace_id=workspace_id))

    assert settlement.logged[0]["workspace_id"] == workspace_id


@pytest.mark.asyncio
async def test_non_stream_forwards_the_contexts_workspace_id(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    workspace_id = uuid.uuid4()

    await _run_non_stream(
        monkeypatch,
        result=_completion(usage=_usage()),
        reservation=_reservation(),
        workspace_id=workspace_id,
    )

    assert settlement.logged[0]["workspace_id"] == workspace_id


# ---------------------------------------------------------------------------
# Terminal cost buffering: only the last carrier is held
# ---------------------------------------------------------------------------


def _content_chunk(chunk_id: str, text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[ChunkChoice(delta=ChoiceDelta(content=text, role="assistant"), finish_reason=None, index=0)],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
        usage=None,
    )


def _usage_chunk(chunk_id: str, prompt_tokens: int, *, finishes: bool = False) -> ChatCompletionChunk:
    """An OpenAI ``include_usage`` chunk: usage, no choices.

    ``finishes`` puts the finished choice on it as well, as Cohere and Gemini
    report usage, so a stream ending on it is complete.
    """
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[ChunkChoice(delta=ChoiceDelta(), finish_reason="stop", index=0)] if finishes else [],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
        usage=CompletionUsage(prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1),
    )


class _BlockedReporter:
    """A usage settlement that parks until released, so ordering is observable."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _Settlement().install(monkeypatch)

        async def blocked_record_usage(**kwargs: Any) -> LoggedUsage:
            self.started.set()
            await self.release.wait()
            return LoggedUsage(Decimal("0.012345"), "deployment")

        monkeypatch.setattr(pipeline, "record_usage", blocked_record_usage)


def _build_inline_stream(
    stream: AsyncIterator[ChatCompletionChunk],
    *,
    config: GatewayConfig | None = None,
    display_model: str | None = None,
) -> AsyncIterator[str]:
    """A stream that settles inline, so its terminal carrier waits for the cost."""
    response = build_streaming_response(
        report_refusal=lambda _exc: None,
        adapter=chat._ADAPTER,
        stream=stream,
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        config=config or GatewayConfig(),
        db=cast(Any, object()),
        log_writer=cast(Any, object()),
        api_key_id="key-1",
        user_id="user-1",
        rate_limit_info=None,
        reservation=_reservation(),
        display_model=display_model,
    )
    return cast(AsyncIterator[str], response.body_iterator)


@pytest.mark.asyncio
async def test_intermediate_usage_chunk_does_not_hold_the_final_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chat tool loop forwards one ``include_usage`` chunk per iteration.

    The first one matches the carrier predicate but is not terminal, so holding
    it would park the next iteration's answer behind settlement and leave cost on
    a chunk the client has already passed.
    """
    reporter = _BlockedReporter()
    reporter.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _content_chunk("c0", "thinking")
        yield _usage_chunk("u1", 10)  # iteration 1's usage chunk, not terminal
        yield _content_chunk("c1", "final")
        yield _content_chunk("c2", "answer")
        yield _usage_chunk("u2", 20, finishes=True)  # the real terminal carrier

    iterator = _build_inline_stream(stream())

    # Everything up to the real terminal carrier streams without waiting.
    streamed = [await asyncio.wait_for(iterator.__anext__(), timeout=1) for _ in range(4)]
    assert [_chunk_id(part) for part in streamed] == ["c0", "u1", "c1", "c2"]
    assert not reporter.started.is_set()

    pending_terminal = asyncio.ensure_future(iterator.__anext__())
    await asyncio.wait_for(reporter.started.wait(), timeout=1)
    assert not pending_terminal.done()

    reporter.release.set()
    terminal = await asyncio.wait_for(pending_terminal, timeout=1)
    assert _chunk_id(terminal) == "u2"
    assert '"cost_usd":"0.012345"' in terminal
    assert not any("cost_usd" in part for part in streamed)


@pytest.mark.asyncio
async def test_carrier_overflow_resumes_streaming_and_settles_on_a_later_carrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """More chunks than the cap after a carrier means it was not terminal.

    The held chunks are released in order and a later carrier still takes the
    cost, so a long final answer neither stalls nor loses inline cost.
    """
    reporter = _BlockedReporter()
    reporter.install(monkeypatch)
    reporter.release.set()

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _usage_chunk("u1", 10)
        for index in range(6):
            yield _content_chunk(f"c{index}", f"part-{index}")
        yield _usage_chunk("u2", 20, finishes=True)

    emitted = [part async for part in _build_inline_stream(stream())]

    assert [_chunk_id(part) for part in emitted if _chunk_id(part)] == [
        "u1",
        "c0",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "u2",
    ]
    terminal = next(part for part in emitted if _chunk_id(part) == "u2")
    assert '"cost_usd":"0.012345"' in terminal
    assert '"cost_usd"' not in next(part for part in emitted if _chunk_id(part) == "u1")
    assert emitted[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_buffered_terminal_carrier_is_relabeled_to_the_display_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The buffered path must relabel exactly like the unbuffered one, so an alias never leaks the provider model."""
    reporter = _BlockedReporter()
    reporter.install(monkeypatch)
    reporter.release.set()

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _content_chunk("c0", "hi")
        yield _usage_chunk("u1", 10, finishes=True)

    emitted = [part async for part in _build_inline_stream(stream(), display_model="my-alias")]

    assert all("gpt-4" not in part for part in emitted)
    terminal = next(part for part in emitted if _chunk_id(part) == "u1")
    assert '"model":"my-alias"' in terminal
    assert '"cost_usd":"0.012345"' in terminal


@pytest.mark.asyncio
async def test_mid_stream_error_emits_the_buffered_carrier_before_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reporter = _BlockedReporter()
    reporter.install(monkeypatch)
    reporter.release.set()

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _content_chunk("c0", "hi")
        yield _usage_chunk("u1", 10)
        raise RuntimeError("upstream died")

    emitted = [part async for part in _build_inline_stream(stream())]

    assert [_chunk_id(part) for part in emitted if _chunk_id(part)] == ["c0", "u1"]
    assert "cost_usd" not in "".join(emitted)
    assert "An error occurred during streaming" in emitted[-2]
    assert emitted[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_keepalives_continue_while_terminal_settlement_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reporter = _BlockedReporter()
    reporter.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _usage_chunk("u1", 10, finishes=True)

    iterator = _build_inline_stream(
        stream(),
        config=GatewayConfig(streaming_keepalive_interval_ms=10),
    )

    first = await asyncio.wait_for(iterator.__anext__(), timeout=1)
    assert first == ": keepalive\n\n"

    reporter.release.set()
    rest = [part async for part in iterator]
    assert _chunk_id(rest[0]) == "u1"
    assert '"cost_usd":"0.012345"' in rest[0]


def _chunk_id(part: str) -> str | None:
    """The ``id`` of a chunk in an SSE data line, or None for a non-data frame."""
    match = re.search(r'"id":"([^"]+)"', part)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Rejections after the budget pre-debit release the reservation
# ---------------------------------------------------------------------------


class _NoCodeExecutionPolicy:
    """A workspace with no code execution policy, which narrows nothing."""

    async def for_request(self, workspace_id: uuid.UUID) -> ResolvedCodeExecutionPolicy | None:
        return None


_BACKEND_FIELDS = frozenset(field.name for field in dataclasses.fields(ToolBackends))
_PORT_FIELDS = frozenset(field.name for field in dataclasses.fields(ToolPorts))
_DECLARED_FIELDS = frozenset(field.name for field in dataclasses.fields(DeclaredTools))


async def _call_prepare_gateway_tools(ctx: RequestContext, **overrides: Any) -> ToolContext:
    from fastapi import Response

    declared: dict[str, Any] = {
        "guardrails": None,
        "guardrail_targets": tuple,
        "tools": None,
        "mcp_servers": None,
        "mcp_server_ids": None,
        "max_tool_iterations": None,
        "tools_header": None,
    }
    declared.update({name: overrides.pop(name) for name in list(overrides) if name in _DECLARED_FIELDS})
    ports: dict[str, Any] = {
        "code_execution": None,
        "code_execution_policy": _NoCodeExecutionPolicy(),
        "mcp_server": _Servers(_resolves_to_nothing),
        "web_search_policy": _Policy(),
    }
    ports.update({name: overrides.pop(name) for name in list(overrides) if name in _PORT_FIELDS})
    backends: dict[str, Any] = {"ports": ToolPorts(**ports)}
    backends.update({name: overrides.pop(name) for name in list(overrides) if name in _BACKEND_FIELDS})
    kwargs: dict[str, Any] = {
        "adapter": chat._ADAPTER,
        "ctx": ctx,
        "response": Response(),
        "declared": DeclaredTools(**declared),
        "backends": ToolBackends(**backends),
    }
    kwargs.update(overrides)
    # Stubbed rather than fed a session: every case here is about a *different*
    # admission refusal, and the organization plane resolves before all of them.
    with patch("gateway.api.routes._pipeline.resolve_organization_guardrails", new=AsyncMock(return_value=[])):
        return await prepare_gateway_tools(**kwargs)


@pytest.mark.asyncio
async def test_successful_admission_releases_the_database_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admission is the last database work before the provider call, so it hands the connection back.

    Held instead, one pooled connection is pinned per in-flight upstream call
    and ``db_pool_size + db_max_overflow`` silently becomes the ceiling on
    concurrent provider calls. A gateway-run tool loop makes that worse, since
    it spans several provider calls plus each tool call. Past the ceiling a
    request waits ``db_pool_timeout`` and is refused by the auth dependency,
    which reports a pool timeout as an authentication outage.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    monkeypatch.delenv("OTARI_SANDBOX_URL", raising=False)

    db = AsyncMock()
    ctx = _ctx(GatewayConfig(), db=cast(Any, db), reservation=_reservation(), workspace_id=uuid.uuid4())

    await _call_prepare_gateway_tools(ctx)

    db.commit.assert_awaited_once()
    # The reservation is still held: this request is going to the provider.
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_a_client_that_disconnects_during_mcp_admission_has_its_reservation_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    monkeypatch.delenv("OTARI_SANDBOX_URL", raising=False)

    async def disconnected(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
        raise asyncio.CancelledError

    db = AsyncMock()
    ctx = _ctx(
        GatewayConfig(), db=cast(Any, db), reservation=_reservation(), workspace_id=uuid.uuid4(), uow=UnitOfWork(db)
    )
    with pytest.raises(asyncio.CancelledError):
        await _call_prepare_gateway_tools(ctx, mcp_server=_Servers(disconnected), mcp_server_ids=[uuid.uuid4()])

    db.rollback.assert_awaited_once()
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_tool_misconfiguration_400_releases_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    monkeypatch.delenv("OTARI_SANDBOX_URL", raising=False)

    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, tools=[{"type": "otari_code_execution"}])

    assert exc_info.value.status_code == 400
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_fetch_only_admission_needs_no_search_backend() -> None:
    db = AsyncMock()
    ctx = _ctx(
        GatewayConfig(require_pricing=False, web_fetch_enabled=True),
        db=cast(Any, db),
        workspace_id=uuid.uuid4(),
    )

    tool_ctx = await _call_prepare_gateway_tools(ctx, tools=[{"type": "otari_web_fetch"}])

    assert tool_ctx.use_web_fetch is True
    assert tool_ctx.use_web_search is False
    assert tool_ctx.remaining_user_tools is None


@pytest.mark.asyncio
async def test_disabled_fetch_releases_reservation_before_workspace_policy_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    policy = _Policy()
    ctx = _ctx(
        GatewayConfig(require_pricing=False),
        db=cast(Any, AsyncMock()),
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, tools=[{"type": "otari_web_fetch"}], web_search_policy=policy)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == WEB_FETCH_NOT_ENABLED_DETAIL
    assert settlement.refunded == 1
    assert policy.asked == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [
        [{"type": "otari_web_fetch", "headers": {}}],
        [{"type": "otari_web_fetch"}, {"type": "otari_web_fetch"}],
        [
            {"type": "otari_web_fetch"},
            {"type": "function", "function": {"name": "web_fetch", "parameters": {}}},
        ],
        [
            {"type": "otari_web_fetch"},
            {"name": "web_fetch", "input_schema": {"type": "object"}},
        ],
        [{"type": "otari_web_search", "unknown": True}],
        [{"type": "otari_web_search"}, {"type": "otari_web_search"}],
        [
            {"type": "otari_web_search"},
            {"type": "function", "function": {"name": "web_search", "parameters": {}}},
        ],
    ],
)
async def test_invalid_managed_web_declarations_release_reservation(
    monkeypatch: pytest.MonkeyPatch,
    tools: list[dict[str, Any]],
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    ctx = _ctx(
        GatewayConfig(require_pricing=False, web_fetch_enabled=True),
        db=cast(Any, AsyncMock()),
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, tools=tools)

    assert exc_info.value.status_code == 400
    assert settlement.refunded == 1


# The search tool a deployment that runs web search has.
_SEARCH_TOOLS = {"searxng": {"provider": "searxng", "api_base": "https://search.example"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [
        [{"type": "otari_web_search"}, {"type": "web_search_20250305"}],
        [{"type": "web_search"}, {"type": "web_search_20250305"}],
    ],
)
async def test_intercepted_search_declarations_must_be_unique(
    tools: list[dict[str, Any]],
) -> None:
    ctx = _ctx(
        GatewayConfig(
            require_pricing=False,
            search_tools=_SEARCH_TOOLS,
            web_search_intercept=True,
        ),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, tools=tools)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_invalid_web_declaration_is_rejected_before_policy_io(monkeypatch: pytest.MonkeyPatch) -> None:
    organization_resolve = AsyncMock(return_value=[])
    mcp_resolve = AsyncMock(return_value=[])
    monkeypatch.setattr(pipeline, "_resolve_organization_guardrails", organization_resolve)
    ctx = _ctx(
        GatewayConfig(require_pricing=False, web_fetch_enabled=True),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(
            ctx,
            tools=[{"type": "otari_web_fetch", "headers": {}}],
            mcp_server=_Servers(mcp_resolve),
            mcp_server_ids=[uuid.uuid4()],
        )

    assert exc_info.value.status_code == 400
    organization_resolve.assert_not_awaited()
    mcp_resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_combined_request_domains_narrow_fetch_without_workspace_row() -> None:
    ctx = _ctx(
        GatewayConfig(
            require_pricing=False,
            web_fetch_enabled=True,
            search_tools=_SEARCH_TOOLS,
        ),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )

    tool_ctx = await _call_prepare_gateway_tools(
        ctx,
        tools=[
            {
                "type": "otari_web_search",
                "allowed_domains": ["docs.example.com"],
                "blocked_domains": ["private.docs.example.com"],
            },
            {"type": "otari_web_fetch"},
        ],
    )

    assert [rule.value for rule in tool_ctx.web_fetch_policy.allowed] == ["docs.example.com"]
    assert [rule.value for rule in tool_ctx.web_fetch_policy.blocked] == ["private.docs.example.com"]


@pytest.mark.asyncio
async def test_a_disjoint_allow_list_gets_one_refusal_whether_or_not_fetch_is_declared() -> None:
    workspace = ResolvedWebSearchConfig(
        enabled=True,
        max_results=None,
        purpose_hint=None,
        allowed_domains=("example.com",),
        blocked_domains=None,
        provider_options=None,
        authorized_tools=None,
    )
    ctx = _ctx(
        GatewayConfig(require_pricing=False, web_fetch_enabled=True, search_tools=_SEARCH_TOOLS),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )
    search = {"type": "otari_web_search", "allowed_domains": ["elsewhere.example"]}

    refusals = []
    for tools in ([dict(search)], [dict(search), {"type": "otari_web_fetch"}]):
        with pytest.raises(HTTPException) as exc_info:
            await _call_prepare_gateway_tools(ctx, tools=tools, web_search_policy=_Policy(workspace))
        refusals.append((exc_info.value.status_code, exc_info.value.detail))

    assert refusals[0] == refusals[1]
    assert refusals[0][0] == 403


@pytest.mark.asyncio
async def test_combined_policy_narrows_fetch_domains() -> None:
    workspace = ResolvedWebSearchConfig(
        enabled=True,
        max_results=None,
        purpose_hint=None,
        allowed_domains=("example.com",),
        blocked_domains=("blocked.example.com",),
        provider_options=None,
        authorized_tools=None,
    )
    ctx = _ctx(
        GatewayConfig(
            require_pricing=False,
            web_fetch_enabled=True,
            search_tools=_SEARCH_TOOLS,
        ),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )

    tool_ctx = await _call_prepare_gateway_tools(
        ctx,
        tools=[
            {"type": "otari_web_search", "allowed_domains": ["docs.example.com"]},
            {"type": "otari_web_fetch"},
        ],
        web_search_policy=_Policy(workspace),
    )

    assert [rule.value for rule in tool_ctx.web_fetch_policy.allowed] == ["docs.example.com"]
    assert [rule.value for rule in tool_ctx.web_fetch_policy.blocked] == ["blocked.example.com"]


def _web_policy(*, enabled: bool = True, authorized_tools: frozenset[str] | None = None) -> ResolvedWebSearchConfig:
    return ResolvedWebSearchConfig(
        enabled=enabled,
        max_results=None,
        purpose_hint=None,
        allowed_domains=("example.com",),
        blocked_domains=None,
        provider_options=None,
        authorized_tools=authorized_tools,
    )


@pytest.mark.asyncio
async def test_a_disabled_workspace_policy_refuses_search() -> None:
    ctx = _ctx(
        GatewayConfig(require_pricing=False, search_tools=_SEARCH_TOOLS),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(
            ctx, tools=[{"type": "otari_web_search"}], web_search_policy=_Policy(_web_policy(enabled=False))
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == WebSearchNotEnabledError().message


@pytest.mark.asyncio
async def test_an_enabled_workspace_policy_keeps_search_and_narrows_its_domains() -> None:
    policy = _Policy(_web_policy())
    ctx = _ctx(
        GatewayConfig(require_pricing=False, search_tools=_SEARCH_TOOLS),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )

    tool_ctx = await _call_prepare_gateway_tools(ctx, tools=[{"type": "otari_web_search"}], web_search_policy=policy)

    assert tool_ctx.use_web_search is True
    assert tool_ctx.use_web_fetch is False
    assert tool_ctx.web_search_tool_entry is not None
    assert tool_ctx.web_search_tool_entry["allowed_domains"] == ["example.com"]
    assert len(policy.asked) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("authorized", [frozenset(), frozenset({"web_search"})])
async def test_a_policy_naming_its_tools_must_name_fetch(combined: bool, authorized: frozenset[str]) -> None:
    ctx = _ctx(
        GatewayConfig(require_pricing=False, web_fetch_enabled=True, search_tools=_SEARCH_TOOLS),
        db=cast(Any, AsyncMock()),
        workspace_id=uuid.uuid4(),
    )
    tools = [{"type": "otari_web_fetch"}]
    if combined:
        tools.insert(0, {"type": "otari_web_search"})

    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(
            ctx, tools=tools, web_search_policy=_Policy(_web_policy(authorized_tools=authorized))
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == WebAccessToolNotAuthorizedError().message


@pytest.mark.asyncio
async def test_unknown_mcp_server_id_releases_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    """An id naming no server in the request's workspace is a 404."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def missing(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
        raise WorkspaceMcpServerNotFoundError("11111111-1111-1111-1111-111111111111")

    ctx = _ctx(
        GatewayConfig(),
        db=cast(Any, object()),
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
    )
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(
            ctx,
            mcp_server=_Servers(missing),
            mcp_server_ids=[cast(Any, "11111111-1111-1111-1111-111111111111")],
        )

    assert exc_info.value.status_code == 404
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_duplicate_inline_mcp_server_name_releases_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two request-body servers sharing a name are refused, not silently collapsed (otari#591)."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    dupes = [
        McpServerConfig(name="tools", url="https://93.184.216.34/mcp"),
        McpServerConfig(name="tools", url="https://93.184.216.35/mcp"),
    ]
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, mcp_servers=dupes)

    assert exc_info.value.status_code == 400
    assert "tools" in str(exc_info.value.detail)
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_duplicate_mcp_server_name_against_a_stored_server_releases_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An inline server whose name matches a workspace's stored server is refused with a fixed
    detail that does not echo the stored server's name back to the caller (otari#792 review)."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stored(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
        return [McpServerConfig(name="tools", url="https://93.184.216.35/mcp")]

    ctx = _ctx(
        GatewayConfig(),
        db=cast(Any, object()),
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
    )
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(
            ctx,
            mcp_server=_Servers(stored),
            mcp_servers=[McpServerConfig(name="tools", url="https://93.184.216.34/mcp")],
            mcp_server_ids=[cast(Any, "11111111-1111-1111-1111-111111111111")],
        )

    assert exc_info.value.status_code == 400
    # Deliberately not asserting the stored server's name is IN the detail: it
    # must not be, since an inline caller would otherwise learn a stored
    # server's name by guessing it and reading the error (otari#792 review).
    assert exc_info.value.detail == MCP_SERVER_NAME_COLLIDES_WITH_STORED_DETAIL
    assert "tools" not in str(exc_info.value.detail)
    assert settlement.refunded == 1


# RFC 1918 literals, so `validate_mcp_url` refuses them without a DNS lookup.
_UNSAFE_URL = "https://10.0.0.1/mcp"
_OTHER_UNSAFE_URL = "https://10.0.0.2/mcp"


@pytest.mark.asyncio
async def test_an_unsafe_inline_url_is_refused_when_the_names_are_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control for the ordering test below: these URLs really do fail the safety check."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(
            ctx,
            mcp_servers=[
                McpServerConfig(name="tools", url=_UNSAFE_URL),
                McpServerConfig(name="other", url=_OTHER_UNSAFE_URL),
            ],
        )

    assert exc_info.value.status_code == 400
    assert "private range" in str(exc_info.value.detail)
    assert settlement.refunded == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/mcp",
        "http://127.1:8000/mcp",
        "http://0177.0.0.1:8000/mcp",
        "http://[::1]:8000/mcp",
        "http://127.0.0.1:4318/v1",
    ],
)
async def test_an_inline_loopback_url_is_refused(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    """Any key holder writes an inline server, so it may not name the gateway's own host, whatever the old flag says."""
    settlement = _Settlement()
    settlement.install(monkeypatch)
    monkeypatch.setenv("OTARI_MCP_ALLOW_LOOPBACK", "true")

    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, mcp_servers=[McpServerConfig(name="tools", url=url)])

    assert exc_info.value.status_code == 400
    assert "loopback" in str(exc_info.value.detail) or "written as a name" in str(exc_info.value.detail)
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_an_inline_duplicate_is_refused_before_the_url_safety_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The name check runs first, so a doomed request does not spend a DNS lookup per server.

    Same URLs as the test above, which reports the unsafe URL when the names
    differ; only the repeated name changes the answer, so this pins the order
    rather than passing for either reason.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    dupes = [
        McpServerConfig(name="tools", url=_UNSAFE_URL),
        McpServerConfig(name="tools", url=_OTHER_UNSAFE_URL),
    ]
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, mcp_servers=dupes)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == duplicate_mcp_server_name_detail("tools")
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_stored_mcp_servers_sharing_a_name_are_an_operator_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two *stored* servers sharing a name is broken workspace configuration, not a bad request.

    A unique index and de-duplicated ids rule it out where the rows are held, so
    the port is stubbed to answer the way a peer can: verbatim, with uniqueness
    its promise rather than a local invariant.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stored(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
        return [
            McpServerConfig(name="tools", url="https://93.184.216.34/mcp"),
            McpServerConfig(name="tools", url="https://93.184.216.35/mcp"),
        ]

    ctx = _ctx(
        GatewayConfig(),
        db=cast(Any, object()),
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
    )
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(
            ctx,
            mcp_server=_Servers(stored),
            mcp_server_ids=[cast(Any, "11111111-1111-1111-1111-111111111111")],
        )

    assert exc_info.value.status_code == 500
    # The caller can neither see nor fix a stored server: a 5xx through `domain_error`
    # keeps its message, and the name, in the log.
    assert MCP_SERVER_NAMES_NOT_UNIQUE_DETAIL not in str(exc_info.value.detail)
    assert "tools" not in str(exc_info.value.detail)
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_a_database_failure_releases_the_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `SQLAlchemyError` is not an `HTTPException`, and must still not leave the hold behind.

    Two reads in `prepare_gateway_tools` touch the database, so a failure in
    either would otherwise escape the release and hold the estimate against
    `users.reserved` until the budget's next reset.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def failing(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
        raise SQLAlchemyError("connection reset")

    db = AsyncMock()
    ctx = _ctx(
        GatewayConfig(),
        db=cast(Any, db),
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
        uow=UnitOfWork(db),
    )
    with pytest.raises(SQLAlchemyError):
        await _call_prepare_gateway_tools(
            ctx,
            mcp_server=_Servers(failing),
            mcp_server_ids=[cast(Any, "11111111-1111-1111-1111-111111111111")],
        )

    assert settlement.refunded == 1
    assert db.rollback.await_count == 1, "the session is rolled back first, or the release cannot run"


@pytest.mark.asyncio
async def test_a_domain_error_no_admission_step_renders_releases_the_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tools service refusal that escapes its step's wrapper still answers in the route's shape without the hold."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def refusing(*args: Any, **kwargs: Any) -> None:
        raise TenancyValidationError("refused")

    monkeypatch.setattr(pipeline, "_admit_guardrails", refusing)
    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx)

    assert exc_info.value.status_code == 400
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_a_release_that_also_fails_reraises_the_original(monkeypatch: pytest.MonkeyPatch) -> None:
    """A database still refusing work must surface the first failure, not a second one."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def failing(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
        raise SQLAlchemyError("connection reset")

    async def failing_release(*args: Any, **kwargs: Any) -> None:
        raise SQLAlchemyError("still down")

    monkeypatch.setattr(pipeline, "release_reservation", failing_release)

    db = AsyncMock()
    db.rollback.side_effect = SQLAlchemyError("still down")
    ctx = _ctx(
        GatewayConfig(),
        db=cast(Any, db),
        reservation=_reservation(),
        workspace_id=uuid.uuid4(),
        uow=UnitOfWork(db),
    )
    with pytest.raises(SQLAlchemyError, match="connection reset"):
        await _call_prepare_gateway_tools(
            ctx,
            mcp_server=_Servers(failing),
            mcp_server_ids=[cast(Any, "11111111-1111-1111-1111-111111111111")],
        )


@pytest.mark.asyncio
async def test_guardrail_block_releases_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def blocking_guardrails(*args: Any, **kwargs: Any) -> None:
        raise HTTPException(status_code=403, detail="blocked")

    monkeypatch.setattr("gateway.api.routes._guardrails.RequestGuardrails.admit", blocking_guardrails)

    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx)

    assert exc_info.value.status_code == 403
    assert settlement.refunded == 1


# ---------------------------------------------------------------------------
# Pre-stream dispatch failures refund the reservation for every format
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("adapter", "module", "provider_fn"),
    [
        pytest.param(chat._ADAPTER, chat, "acompletion", id="chat"),
        pytest.param(messages._ADAPTER, messages, "amessages", id="messages"),
        pytest.param(responses._ADAPTER, responses, "aresponses", id="responses"),
    ],
)
@pytest.mark.asyncio
async def test_pre_stream_failure_refunds_reservation(
    monkeypatch: pytest.MonkeyPatch,
    adapter: Any,
    module: Any,
    provider_fn: str,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def failing_provider(**kwargs: Any) -> Any:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(module, provider_fn, failing_provider)

    ctx = _ctx(
        GatewayConfig(),
        db=object(),
        log_writer=object(),
        reservation=_reservation(),
    )

    with pytest.raises(HTTPException):
        await run_single_attempt_stream(
            adapter=adapter,
            ctx=ctx,
            tool_ctx=_tool_ctx(),
            call_kwargs={"model": "openai:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            provider=LLMProvider.OPENAI,
            model="gpt-4",
        )

    assert settlement.refunded == 1
    assert settlement.reconciled == []


# ---------------------------------------------------------------------------
# Non-streaming settlement (characterization, issue #463 P1a)
#
# `run_non_stream` reserves budget, logs usage, reconciles, and
# relabels the model. Before this block it was exercised only through
# route-level HTTP tests in the Postgres-backed integration tier, so these pin
# its behavior in the fast tier.
# ---------------------------------------------------------------------------


def _completion(model: str = "gpt-4", usage: CompletionUsage | None = None) -> ChatCompletion:
    return ChatCompletion(
        id="cmpl-1",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
            )
        ],
        created=0,
        model=model,
        object="chat.completion",
        usage=usage,
    )


def _usage() -> CompletionUsage:
    return CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)


async def _run_non_stream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: ChatCompletion | None = None,
    error: BaseException | None = None,
    reservation: ReservationHandle | None = None,
    rate_limit_info: RateLimitInfo | None = None,
    db: Any = None,
    display_model: str | None = None,
    workspace_id: uuid.UUID | None = None,
    deployment_charge: DeploymentCharge | None = None,
    config: GatewayConfig | None = None,
    estimate_inputs: EstimateInputs | None = _SIZE,
    provider: Any = LLMProvider.OPENAI,
    provider_type: str | None = None,
) -> tuple[Any, Response]:
    """Drive the standalone non-streaming path with a faked provider call."""

    async def fake_acompletion(**kwargs: Any) -> Any:
        if error is not None:
            raise error
        return result if result is not None else _completion()

    monkeypatch.setattr(chat, "acompletion", fake_acompletion)

    ctx = _ctx(
        config if config is not None else GatewayConfig(),
        db=db if db is not None else object(),
        log_writer=object(),
        reservation=reservation,
        rate_limit_info=rate_limit_info,
        workspace_id=workspace_id,
    )
    ctx.deployment_charge = deployment_charge
    ctx.estimate_inputs = estimate_inputs
    ctx.served_provider_type = provider_type
    response = Response()
    returned = await run_non_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "openai:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        response=response,
        provider=provider,
        model="gpt-4",
        display_model=display_model,
    )
    return returned, response


@pytest.mark.asyncio
async def test_non_stream_success_logs_once_and_reconciles(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    result, _ = await _run_non_stream(monkeypatch, result=_completion(usage=_usage()), reservation=_reservation())

    assert result.usage is not None
    assert len(settlement.logged) == 1
    assert settlement.reconciled == [0.25]
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_non_stream_carries_priced_cost_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    result, _ = await _run_non_stream(monkeypatch, result=_completion(usage=_usage()), reservation=_reservation())

    assert result.usage.cost_usd == "0.250000"
    assert result.usage.pricing_source == "deployment"


@pytest.mark.asyncio
async def test_non_stream_omits_cost_when_the_model_is_unpriced(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cost with no model rate behind it (tool charges alone) is not presented as the request's price."""
    settlement = _Settlement(pricing_source=None)
    settlement.install(monkeypatch)

    result, _ = await _run_non_stream(monkeypatch, result=_completion(usage=_usage()), reservation=_reservation())

    assert getattr(result.usage, "cost_usd", None) is None
    assert getattr(result.usage, "pricing_source", None) is None
    assert settlement.reconciled == [0.25]


@pytest.mark.asyncio
async def test_non_stream_logs_success_without_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chat sets ``log_success_without_usage``, so a usage-less result still
    writes a row, which reconciles at the estimate the default policy charges.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    await _run_non_stream(monkeypatch, result=_completion(usage=None), reservation=_reservation())

    assert len(settlement.logged) == 1
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_non_stream_keys_usage_on_target_and_relabels_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An alias relabels the response ``model`` while usage keys on the target.

    This is the invariant the routing-policy work must preserve for a policy
    name: what the caller sees and what gets billed are deliberately different.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    result, _ = await _run_non_stream(
        monkeypatch,
        result=_completion(usage=_usage()),
        reservation=_reservation(),
        display_model="fast",
    )

    assert result.model == "fast"
    assert settlement.logged[0]["model"] == "gpt-4"
    assert settlement.logged[0]["provider"] is LLMProvider.OPENAI


@pytest.mark.asyncio
async def test_non_stream_applies_rate_limit_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    _, response = await _run_non_stream(
        monkeypatch,
        result=_completion(usage=_usage()),
        reservation=_reservation(),
        rate_limit_info=RateLimitInfo(limit=60, remaining=59, reset=time.time() + 60),
    )

    assert response.headers["X-RateLimit-Limit"] == "60"
    assert response.headers["X-RateLimit-Remaining"] == "59"


@pytest.mark.asyncio
async def test_non_stream_without_usage_estimate_policy_charges_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    """An answer the provider returned without usage settles per ``stream_missing_usage_policy``."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    await _run_non_stream(monkeypatch, result=_completion(usage=None), reservation=_reservation())

    (logged,) = settlement.logged
    assert logged["cost_override"] == _ESTIMATE
    assert logged.get("error") is None
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_non_stream_without_usage_fail_policy_charges_estimate_and_records_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    await _run_non_stream(
        monkeypatch,
        result=_completion(usage=None),
        reservation=_reservation(),
        config=GatewayConfig(stream_missing_usage_policy="fail"),
    )

    (logged,) = settlement.logged
    assert logged["cost_override"] == _ESTIMATE
    assert logged["error"] == "completed without usage data"
    # The provider answered in full, so no HTTP status classifies the row.
    assert logged.get("status_code") is None
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_non_stream_without_usage_allow_free_policy_releases_the_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    await _run_non_stream(
        monkeypatch,
        result=_completion(usage=None),
        reservation=_reservation(),
        config=GatewayConfig(stream_missing_usage_policy="allow_free"),
    )

    (logged,) = settlement.logged
    assert logged.get("cost_override") is None
    assert logged.get("error") is None
    assert settlement.reconciled == []
    assert settlement.refunded == 1


@pytest.mark.asyncio
async def test_non_stream_without_usage_refunds_when_the_row_cannot_be_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failover handler's own row failed too, so the hold must not wait for the sweeper."""
    settlement = _Settlement(broken=True)
    settlement.install(monkeypatch)

    with pytest.raises(RuntimeError, match="rate lookup failed"):
        await _run_non_stream(monkeypatch, result=_completion(usage=None), reservation=_reservation())

    assert settlement.refunded == 1
    assert settlement.reconciled == []


@pytest.mark.parametrize("policy", ["allow_free", "estimate", "fail"])
@pytest.mark.asyncio
async def test_non_stream_without_usage_of_a_per_request_model_charges_its_price(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """The missing-usage policy is for token pricing; a model priced per request owes its flat rate."""
    settlement = _Settlement(per_request=True)
    settlement.install(monkeypatch)

    await _run_non_stream(
        monkeypatch,
        result=_completion(usage=None),
        reservation=_reservation(),
        config=GatewayConfig(stream_missing_usage_policy=cast(Any, policy)),
    )

    (logged,) = settlement.logged
    assert logged.get("error") is None
    assert logged.get("cost_override") is None
    assert settlement.reconciled == [Decimal("0.005")]
    assert settlement.refunded == 0


@pytest.mark.parametrize("policy", ["allow_free", "estimate", "fail"])
@pytest.mark.asyncio
async def test_non_stream_with_usage_settles_what_the_provider_reported(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """A reported usage is what the request settles at, whatever the missing-usage policy says."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    await _run_non_stream(
        monkeypatch,
        result=_completion(usage=_usage()),
        reservation=_reservation(),
        config=GatewayConfig(stream_missing_usage_policy=cast(Any, policy)),
    )

    (logged,) = settlement.logged
    assert logged.get("error") is None
    assert logged.get("cost_override") is None
    assert settlement.reconciled == [0.25]
    assert settlement.settled_tokens == [15]
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_non_stream_provider_failure_logs_error_and_refunds_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    with pytest.raises(HTTPException):
        await _run_non_stream(monkeypatch, error=RuntimeError("connection refused"), reservation=_reservation())

    assert settlement.refunded == 1
    assert settlement.reconciled == []
    assert len(settlement.logged) == 1
    assert settlement.logged[0]["error"] == "connection refused"
    assert settlement.logged[0]["status_code"] is not None


@pytest.mark.asyncio
async def test_non_stream_http_exception_refunds_without_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An already-mapped HTTPException refunds but writes no usage row.

    Gateway-side rejections log through ``log_gateway_rejection`` at their own
    call sites, so logging here would double-count them.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    with pytest.raises(HTTPException):
        await _run_non_stream(
            monkeypatch,
            error=HTTPException(status_code=403, detail="nope"),
            reservation=_reservation(),
        )

    assert settlement.refunded == 1
    assert settlement.logged == []


@pytest.mark.asyncio
async def test_non_stream_without_reservation_settles_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Master-key callers reserve nothing, so there is nothing to reconcile."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    await _run_non_stream(monkeypatch, result=_completion(usage=_usage()), reservation=None)

    assert len(settlement.logged) == 1
    assert settlement.reconciled == []
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_non_stream_marks_budget_exempt_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ``exclude_from_budget`` key holds an unreserved handle: the row is
    still written, flagged as not counting toward the budget.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    exempt = ReservationHandle(
        user_id="user-1",
        estimate=Decimal(0),
        reserved=False,
        strategy="for_update",
        counts_toward_budget=False,
        scope_ceilings=(),
    )
    await _run_non_stream(monkeypatch, result=_completion(usage=_usage()), reservation=exempt)

    assert settlement.logged[0]["counts_toward_budget"] is False


@pytest.mark.asyncio
async def test_stream_has_no_first_chunk_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow first token must not be cut off on the standalone streaming path.

    ``run_single_attempt_stream`` has no next entry to fail over to, so it
    applies no first-chunk deadline. The first chunk below takes ~50ms: if the
    path ever starts cutting off a slow first token, this test fails instead
    of turning slow-but-valid responses into 504s in production, which is what
    issue #237 was.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def slow_first_chunk(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        async def gen() -> AsyncIterator[ChatCompletionChunk]:
            await asyncio.sleep(0.05)
            yield _chunk(_usage())

        return gen()

    monkeypatch.setattr(chat, "acompletion", slow_first_chunk)

    config = GatewayConfig()

    ctx = _ctx(config, db=object(), log_writer=object(), reservation=_reservation())
    response = await run_single_attempt_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(config=config),
        call_kwargs={"model": "openai:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        provider=LLMProvider.OPENAI,
        model="gpt-4",
    )
    chunks = await _drain(response)

    assert chunks, "the slow first chunk was dropped: a first-chunk deadline is being applied"
    assert settlement.reconciled == [0.25]


def test_the_first_chunk_hold_defaults_to_fifteen_seconds_and_rejects_a_negative() -> None:
    assert GatewayConfig().streaming_first_chunk_hold_ms == 15000
    assert GatewayConfig(streaming_first_chunk_hold_ms=0).streaming_first_chunk_hold_ms == 0
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        GatewayConfig(streaming_first_chunk_hold_ms=-1)


def _failing_on_first_read(started: list[bool]) -> Callable[..., Awaitable[AsyncIterator[ChatCompletionChunk]]]:
    async def _acompletion(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        async def gen() -> AsyncIterator[ChatCompletionChunk]:
            started.append(True)
            raise TypeError("AsyncClientV2.chat_stream() got an unexpected keyword argument 'n'")
            yield  # unreachable; makes this a generator

        return gen()

    return _acompletion


@pytest.mark.asyncio
async def test_a_held_stream_that_fails_before_its_first_chunk_raises_the_unstreamed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    started: list[bool] = []
    monkeypatch.setattr(chat, "acompletion", _failing_on_first_read(started))

    config = GatewayConfig()
    ctx = _ctx(config, db=object(), log_writer=object(), reservation=_reservation())
    with pytest.raises(HTTPException) as raised:
        await run_single_attempt_stream(
            adapter=chat._ADAPTER,
            ctx=ctx,
            tool_ctx=_tool_ctx(config=config),
            call_kwargs={"model": "cohere:command-r", "messages": [{"role": "user", "content": "hi"}], "n": 1},
            provider=LLMProvider.COHERE,
            model="command-r",
        )

    assert raised.value.status_code == 400
    assert started == [True]


@pytest.mark.asyncio
async def test_with_the_hold_off_the_stream_is_not_read_before_the_response_is_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    started: list[bool] = []
    monkeypatch.setattr(chat, "acompletion", _failing_on_first_read(started))

    config = GatewayConfig(streaming_first_chunk_hold_ms=0)
    ctx = _ctx(config, db=object(), log_writer=object(), reservation=_reservation())
    response = await run_single_attempt_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(config=config),
        call_kwargs={"model": "cohere:command-r", "messages": [{"role": "user", "content": "hi"}], "n": 1},
        provider=LLMProvider.COHERE,
        model="command-r",
    )

    assert response.status_code == 200
    assert started == []
    chunks = await _drain(response)
    assert any('"code": "provider_error"' in chunk for chunk in chunks)


# ---------------------------------------------------------------------------
# Deployment-paid requests are charged where their reservation settles
# ---------------------------------------------------------------------------


class _ChargeRecorder:
    """A billing port that records each charge with how many reconciles preceded it."""

    def __init__(self, settlement: _Settlement) -> None:
        self.settlement = settlement
        self.charges: list[tuple[Decimal, str | None, int]] = []

    async def charge(
        self, *, organization_id: uuid.UUID, amount: Decimal, description: str | None = None, **_: Any
    ) -> None:
        assert organization_id == _ORGANIZATION_ID
        self.charges.append((amount, description, len(self.settlement.reconciled)))


class _SavepointDb:
    @contextlib.asynccontextmanager
    async def begin_nested(self) -> AsyncIterator[None]:
        yield


def _deployment_charge(recorder: _ChargeRecorder) -> DeploymentCharge:
    return DeploymentCharge(
        billing=cast(Any, recorder),
        organization_id=_ORGANIZATION_ID,
        api_key_id="key-1",
        actor_user_id=None,
        request_id="req-1",
        billed=None,
    )


@pytest.mark.asyncio
async def test_a_deployment_paid_stream_is_charged_once_before_it_settles(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    recorder = _ChargeRecorder(settlement)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        yield _chunk(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    await _drain(_build(stream(), GatewayConfig(), deployment_charge=_deployment_charge(recorder), db=_SavepointDb()))

    # Charged before the reconcile whose commit lands it.
    assert recorder.charges == [(Decimal("0.25"), "openai:gpt-4", 0)]
    assert settlement.reconciled == [Decimal("0.25")]


@pytest.mark.asyncio
async def test_a_deployment_paid_stream_abandoned_after_usage_is_charged_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    recorder = _ChargeRecorder(settlement)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(_PARTIAL_USAGE)
        yield _chunk()

    response = _build(stream(), GatewayConfig(), deployment_charge=_deployment_charge(recorder), db=_SavepointDb())
    iterator = response.body_iterator
    await iterator.__anext__()
    await iterator.aclose()

    assert recorder.charges == [(Decimal("0.25"), "openai:gpt-4", 0)]
    assert settlement.reconciled == [Decimal("0.25")]


@pytest.mark.asyncio
async def test_a_deployment_paid_stream_abandoned_before_usage_is_not_charged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    recorder = _ChargeRecorder(settlement)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()
        yield _chunk()

    response = _build(stream(), GatewayConfig(), deployment_charge=_deployment_charge(recorder), db=_SavepointDb())
    iterator = response.body_iterator
    await iterator.__anext__()
    await iterator.aclose()

    assert recorder.charges == []
    assert settlement.refunded == 1


@pytest.mark.parametrize(("reported", "charged"), [(None, []), (_PARTIAL_USAGE, [Decimal("0.25")])])
@pytest.mark.asyncio
async def test_a_failed_deployment_paid_stream_is_charged_what_it_reported(
    monkeypatch: pytest.MonkeyPatch, reported: CompletionUsage | None, charged: list[Decimal]
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    recorder = _ChargeRecorder(settlement)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(reported)
        raise RuntimeError("upstream broke")

    await _drain(_build(stream(), GatewayConfig(), deployment_charge=_deployment_charge(recorder), db=_SavepointDb()))

    assert [amount for amount, _, _ in recorder.charges] == charged


@pytest.mark.asyncio
async def test_a_deployment_paid_stream_without_usage_is_charged_its_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    recorder = _ChargeRecorder(settlement)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    await _drain(
        _build(
            stream(),
            GatewayConfig(stream_missing_usage_policy="estimate"),
            deployment_charge=_deployment_charge(recorder),
            db=_SavepointDb(),
        )
    )

    # The organization is charged what the row settled at, which is the request's own estimate.
    assert [amount for amount, _, _ in recorder.charges] == [_ESTIMATE]


@pytest.mark.asyncio
async def test_a_deployment_paid_completion_is_charged_once_before_it_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    recorder = _ChargeRecorder(settlement)

    await _run_non_stream(
        monkeypatch,
        result=_completion(usage=_usage()),
        reservation=_reservation(),
        db=_SavepointDb(),
        deployment_charge=_deployment_charge(recorder),
    )

    assert recorder.charges == [(Decimal("0.25"), "openai:gpt-4", 0)]
    assert settlement.reconciled == [Decimal("0.25")]


@pytest.mark.asyncio
async def test_a_failed_deployment_paid_completion_is_not_charged(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    recorder = _ChargeRecorder(settlement)

    with pytest.raises(HTTPException):
        await _run_non_stream(
            monkeypatch,
            error=RuntimeError("upstream broke"),
            reservation=_reservation(),
            db=_SavepointDb(),
            deployment_charge=_deployment_charge(recorder),
        )

    assert recorder.charges == []
    assert settlement.refunded == 1


async def _abandon(response: Any) -> None:
    iterator = response.body_iterator
    await iterator.__anext__()
    await iterator.aclose()


async def _completed_stream() -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk(CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))


async def _failed_stream() -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk(_PARTIAL_USAGE)
    raise RuntimeError("upstream broke")


async def _abandoned_stream() -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk(_PARTIAL_USAGE)
    yield _chunk()


async def _stream_without_usage() -> AsyncIterator[ChatCompletionChunk]:
    yield _chunk()


@pytest.mark.parametrize(
    ("stream", "config", "abandoned"),
    [
        (_completed_stream, GatewayConfig(), False),
        (_failed_stream, GatewayConfig(), False),
        (_abandoned_stream, GatewayConfig(), True),
        (_stream_without_usage, GatewayConfig(stream_missing_usage_policy="estimate"), False),
        (_stream_without_usage, GatewayConfig(stream_missing_usage_policy="allow_free"), False),
    ],
    ids=["completed", "failed", "abandoned", "estimate", "allow_free"],
)
@pytest.mark.parametrize("paid", [False, True], ids=["byo", "deployment_paid"])
@pytest.mark.asyncio
async def test_every_row_a_stream_writes_says_whether_the_deployment_paid(
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[[], AsyncIterator[ChatCompletionChunk]],
    config: GatewayConfig,
    abandoned: bool,
    paid: bool,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    charge = _deployment_charge(_ChargeRecorder(settlement)) if paid else None

    response = _build(stream(), config, deployment_charge=charge, db=_SavepointDb())
    if abandoned:
        await _abandon(response)
    else:
        await _drain(response)

    assert settlement.logged
    assert [row["deployment_paid"] for row in settlement.logged] == [paid] * len(settlement.logged)


@pytest.mark.parametrize("paid", [False, True], ids=["byo", "deployment_paid"])
@pytest.mark.parametrize("fails", [False, True], ids=["served", "failed"])
@pytest.mark.asyncio
async def test_a_completions_row_says_whether_the_deployment_paid(
    monkeypatch: pytest.MonkeyPatch, paid: bool, fails: bool
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    charge = _deployment_charge(_ChargeRecorder(settlement)) if paid else None

    with contextlib.suppress(HTTPException):
        await _run_non_stream(
            monkeypatch,
            result=_completion(usage=_usage()),
            error=RuntimeError("upstream broke") if fails else None,
            reservation=_reservation(),
            db=_SavepointDb(),
            deployment_charge=charge,
        )

    (row,) = settlement.logged
    assert row["deployment_paid"] is paid
    assert (row.get("error") is not None) is fails


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("outcome", ["on_complete", "on_no_usage", "on_error", "on_incomplete"])
@pytest.mark.asyncio
async def test_automatic_load_is_released_by_every_stream_terminal_callback(
    monkeypatch: pytest.MonkeyPatch, adapter: Any, outcome: str
) -> None:
    """Every terminal stream callback releases load, but only successful completion establishes affinity."""
    from gateway.core.settings.routing import AutomaticRouting
    from gateway.services.routing import AutomaticRouter, CompiledPlan
    from gateway.types.attempt import Attempt

    _Settlement().install(monkeypatch)
    router = AutomaticRouter()
    plan = router.rank(
        CompiledPlan("model", [Attempt(1, "openai", LLMProvider.OPENAI, "m")]),
        settings=AutomaticRouting(),
        costs={"openai:m": Decimal(1)},
        scope="workspace",
        tenant="organization",
        anchor="session",
        region=None,
        mode="stream",
    )
    assert plan.automatic is not None
    observation = plan.automatic.start(plan.head)
    captured: dict[str, Any] = {}

    async def empty() -> AsyncIterator[Any]:
        """Provide an exhausted stream so terminal callbacks can be exercised independently."""
        return
        yield

    def capture(**kwargs: Any) -> AsyncIterator[Any]:
        """Capture streaming callbacks for direct settlement and load-release assertions."""
        captured.update(kwargs)
        return empty()

    monkeypatch.setattr(pipeline, "streaming_generator", capture)
    build_streaming_response(
        report_refusal=lambda _exc: None,
        adapter=adapter,
        stream=empty(),
        provider=LLMProvider.OPENAI,
        model="m",
        config=GatewayConfig(),
        db=cast(Any, object()),
        log_writer=cast(Any, object()),
        api_key_id=None,
        user_id=None,
        rate_limit_info=None,
        reservation=None,
        automatic_observation=observation,
    )
    captured["on_first_chunk"]()
    assert observation.first_at is not None
    args: list[Any] = []
    if outcome == "on_complete":
        args = [CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)]
    elif outcome == "on_error":
        args = [TimeoutError()]
    await captured[outcome](*args)
    assert observation.finished
    assert all(health.active == 0 for health in router.health.values())

    assert bool(router.affinities) is (outcome in {"on_complete", "on_no_usage"})


class _ModelNotServed(Exception):
    status_code = 400

    def __init__(self) -> None:
        super().__init__("Unable to access non-serverless model m. Please visit the provider to start an endpoint.")


def _refused_attempt() -> Attempt:
    return Attempt(1, "together", LLMProvider.TOGETHER, "m", deployment_paid=True)


def _reporting_ctx(listener: RecordingListener, *, plan: CompiledPlan | None = None) -> RequestContext:
    ctx = _ctx(GatewayConfig(), db=object(), log_writer=object())
    ctx.unavailable_model_reporter = UnavailableModelReporter(listener)
    ctx.plan = plan
    return ctx


@pytest.mark.asyncio
async def test_a_candidate_refusing_the_model_before_another_serves_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Settlement().install(monkeypatch)
    listener = RecordingListener()
    refusal = _ModelNotServed()

    await log_absorbed_attempt(_reporting_ctx(listener), chat._ADAPTER, _refused_attempt(), refusal)
    await background_tasks_done()

    assert listener.models == [UnavailableModel("together", "m", str(refusal), uses_deployment_credential=True)]


@pytest.mark.asyncio
async def test_a_plan_ending_on_a_candidate_refusing_the_model_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _Settlement().install(monkeypatch)
    listener = RecordingListener()
    attempt = _refused_attempt()
    refusal = _ModelNotServed()
    exhausted = HTTPException(status_code=502, detail="every candidate failed")
    exhausted.__cause__ = refusal

    await log_exhausted_plan(
        _reporting_ctx(listener, plan=CompiledPlan("model", [attempt])), chat._ADAPTER, exhausted, stopped_on=attempt
    )
    await background_tasks_done()

    assert listener.models == [UnavailableModel("together", "m", str(refusal), uses_deployment_credential=True)]


@pytest.mark.asyncio
async def test_a_stream_ending_in_the_provider_refusing_the_model_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _Settlement().install(monkeypatch)
    listener = RecordingListener()
    captured: dict[str, Any] = {}

    async def empty() -> AsyncIterator[Any]:
        return
        yield

    def capture(**kwargs: Any) -> AsyncIterator[Any]:
        captured.update(kwargs)
        return empty()

    monkeypatch.setattr(pipeline, "streaming_generator", capture)
    build_streaming_response(
        report_refusal=partial(
            UnavailableModelReporter(listener).report,
            instance="together",
            model="m",
            uses_deployment_credential=True,
        ),
        adapter=chat._ADAPTER,
        stream=empty(),
        provider="together",
        model="m",
        config=GatewayConfig(),
        db=cast(Any, object()),
        log_writer=cast(Any, object()),
        api_key_id=None,
        user_id=None,
        rate_limit_info=None,
        reservation=None,
    )
    refusal = _ModelNotServed()

    await captured["on_error"](refusal)
    await background_tasks_done()

    assert listener.models == [UnavailableModel("together", "m", str(refusal), uses_deployment_credential=True)]


@pytest.mark.asyncio
async def test_a_stream_the_provider_refuses_to_start_for_the_model_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Settlement().install(monkeypatch)
    listener = RecordingListener()
    refusal = _ModelNotServed()

    async def refusing_provider(**kwargs: Any) -> Any:
        raise refusal

    monkeypatch.setattr(chat, "acompletion", refusing_provider)
    ctx = _reporting_ctx(listener)
    ctx.deployment_paid = True

    with pytest.raises(HTTPException):
        await run_single_attempt_stream(
            adapter=chat._ADAPTER,
            ctx=ctx,
            tool_ctx=_tool_ctx(),
            call_kwargs={"model": "together:m", "messages": [{"role": "user", "content": "hi"}]},
            provider=LLMProvider.TOGETHER,
            model="m",
        )
    await background_tasks_done()

    assert listener.models == [UnavailableModel("together", "m", str(refusal), uses_deployment_credential=True)]


@pytest.mark.asyncio
async def test_a_stream_refused_on_the_deployments_credential_with_nothing_to_charge_is_reported_as_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Settlement().install(monkeypatch)
    listener = RecordingListener()
    captured: dict[str, Any] = {}

    async def empty() -> AsyncIterator[Any]:
        return
        yield

    async def streaming_provider(**kwargs: Any) -> Any:
        return empty()

    def capture(**kwargs: Any) -> AsyncIterator[Any]:
        captured.update(kwargs)
        return empty()

    monkeypatch.setattr(chat, "acompletion", streaming_provider)
    monkeypatch.setattr(pipeline, "streaming_generator", capture)
    ctx = _reporting_ctx(listener)
    ctx.deployment_paid = True
    assert ctx.deployment_charge is None

    await run_single_attempt_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "together:m", "messages": [{"role": "user", "content": "hi"}]},
        provider=LLMProvider.TOGETHER,
        model="m",
    )
    refusal = _ModelNotServed()
    await captured["on_error"](refusal)
    await background_tasks_done()

    assert listener.models == [UnavailableModel("together", "m", str(refusal), uses_deployment_credential=True)]


@pytest.mark.asyncio
async def test_a_refused_stream_is_reported_with_the_credential_of_the_candidate_that_served_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Settlement().install(monkeypatch)
    listener = RecordingListener()
    captured: dict[str, Any] = {}
    own_key = Attempt(1, "openai", LLMProvider.OPENAI, "m")
    hosted = _refused_attempt()

    async def empty() -> AsyncIterator[Any]:
        return
        yield

    async def serve_from_the_hosted_candidate(**kwargs: Any) -> tuple[Attempt, AsyncIterator[Any]]:
        return hosted, empty()

    def capture(**kwargs: Any) -> AsyncIterator[Any]:
        captured.update(kwargs)
        return empty()

    monkeypatch.setattr(pipeline, "walk_attempts", serve_from_the_hosted_candidate)
    monkeypatch.setattr(pipeline, "streaming_generator", capture)
    ctx = _reporting_ctx(listener, plan=CompiledPlan("model", [own_key, hosted]))
    assert not ctx.deployment_paid

    await run_single_attempt_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "openai:m", "messages": [{"role": "user", "content": "hi"}]},
        provider=LLMProvider.OPENAI,
        model="m",
        base_request_fields={},
    )
    refusal = _ModelNotServed()
    await captured["on_error"](refusal)
    await background_tasks_done()

    assert listener.models == [UnavailableModel("together", "m", str(refusal), uses_deployment_credential=True)]


def test_abandoned_stream_row_reads_as_incomplete_only_when_estimated() -> None:
    args: dict[str, Any] = {
        "policy": "estimate",
        "prompt_chars": 400,
        "streamed_chars": 10,
        "has_tool_work": False,
        "usage_is_final": True,
    }
    estimated = settle_abandoned_stream(**args, reported_usage=None)
    assert estimated is not None
    assert (estimated.incomplete, estimated.error) == (True, None)
    assert estimated.usage is not None and estimated.usage.total_tokens == 103

    reported = CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    disconnected = settle_abandoned_stream(**args, reported_usage=reported)
    assert disconnected is not None
    assert (disconnected.usage, disconnected.incomplete) == (reported, False)
    assert disconnected.error == "client disconnected before the stream completed"

    ignored = {**args, "policy": "ignore"}
    assert settle_abandoned_stream(**ignored, reported_usage=None) is None
    assert settle_abandoned_stream(**{**ignored, "has_tool_work": True}, reported_usage=None) is not None
    held = settle_abandoned_stream(**args, reported_usage=None, may_owe_unstreamed=True)
    assert held == AbandonedStreamRow(usage=None, incomplete=True, error=None, at_hold=True)
    unfinished = settle_abandoned_stream(
        **{**args, "usage_is_final": False}, reported_usage=reported, may_owe_unstreamed=True
    )
    # What the provider reported is kept as it is, beside the hold.
    assert unfinished == AbandonedStreamRow(usage=reported, incomplete=True, error=None, at_hold=True)
    assert settle_abandoned_stream(**args, reported_usage=reported, may_owe_unstreamed=True) == disconnected
    free = {**args, "policy": "allow_free", "usage_is_final": False}
    assert settle_abandoned_stream(**free, reported_usage=reported, may_owe_unstreamed=True) == disconnected
    per_request = settle_abandoned_stream(**ignored, reported_usage=None, per_request=True)
    assert per_request is not None
    assert (per_request.usage, per_request.incomplete) == (None, False)
    assert per_request.error == "client disconnected before the stream completed"


def test_an_abandoned_stream_with_only_its_input_reported_is_topped_up_like_a_provider_cut() -> None:
    """Leaving an Anthropic stream before message_delta must not make its output free."""
    started = CompletionUsage(prompt_tokens=120, completion_tokens=0, total_tokens=120)
    args: dict[str, Any] = {"prompt_chars": 400, "streamed_chars": 8_000, "has_tool_work": False}

    topped = settle_abandoned_stream(**args, policy="estimate", reported_usage=started, usage_is_final=False)
    assert topped is not None and topped.usage is not None
    assert (topped.usage.prompt_tokens, topped.usage.completion_tokens, topped.usage.total_tokens) == (120, 2000, 2120)
    assert (topped.incomplete, topped.error) == (False, "client disconnected before the stream completed")

    cut = settle_cut_stream(
        policy="estimate", prompt_chars=400, streamed_chars=8_000, reported_usage=started, usage_is_final=False
    )
    assert cut == topped.usage

    final = settle_abandoned_stream(**args, policy="estimate", reported_usage=started, usage_is_final=True)
    assert final is not None and final.usage == started
    unestimated = settle_abandoned_stream(**args, policy="allow_free", reported_usage=started, usage_is_final=False)
    assert unestimated is not None and unestimated.usage == started


@pytest.mark.asyncio
async def test_an_unavailable_stored_server_credential_is_a_503_with_no_detail_of_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rendered through ``domain_error`` as every tenancy error here is: retryable, and the server stays in the log."""
    settlement = _Settlement()
    settlement.install(monkeypatch)
    server_id = uuid.uuid4()

    async def unavailable(workspace_id: uuid.UUID, server_ids: list[uuid.UUID]) -> list[McpServerConfig]:
        raise McpConnectionUnavailableError(server_id)

    ctx = _ctx(GatewayConfig(), db=cast(Any, object()), reservation=_reservation(), workspace_id=uuid.uuid4())
    with pytest.raises(HTTPException) as exc_info:
        await _call_prepare_gateway_tools(ctx, mcp_server=_Servers(unavailable), mcp_server_ids=[server_id])

    assert exc_info.value.status_code == 503
    assert str(server_id) not in str(exc_info.value.detail)
    assert settlement.refunded == 1


def _round_gate_ctx(monkeypatch: pytest.MonkeyPatch, rate: float, hold: Callable[..., Any]) -> RequestContext:
    """A request holding a reservation, served on a model priced at ``rate``, whose round holds go to ``hold``."""
    monkeypatch.setattr(pipeline, "hold_tool_call", hold)
    monkeypatch.setattr(pipeline, "release_session", AsyncMock())
    handle = _reservation()
    handle.reservation_id = "reservation-1"
    ctx = _ctx(GatewayConfig(), db=SimpleNamespace(rollback=AsyncMock()), reservation=handle)
    ctx.estimate_inputs = EstimateInputs(prompt_chars=40, max_output_tokens=8000, default_output_tokens=1024)
    ctx.serving = ("openai", "gpt-4", False, "openai")
    pricing = ModelPricing(model_key="openai:gpt-4", input_price_per_million=rate, output_price_per_million=rate)
    ctx.prices = cast(Any, SimpleNamespace(resolve=AsyncMock(return_value=ResolvedPricing(pricing, "deployment"))))
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize(("rate", "dollars"), [(10.0, 0.1), (0.0, 0.0)], ids=["priced", "free"])
async def test_a_tool_loop_round_holds_its_prompt_and_a_free_one_its_tokens_alone(
    monkeypatch: pytest.MonkeyPatch, rate: float, dollars: float
) -> None:
    """A round grows the hold by its own prompt only: the request's one output limit is already held."""
    holds: list[tuple[Decimal, int, bool]] = []

    async def fake_hold(
        db: Any, handle: Any, amount: Decimal, *, strategy: str, tokens: int = 0, model_is_free: bool = False
    ) -> Decimal:
        holds.append((amount, tokens, model_is_free))
        return amount

    ctx = _round_gate_ctx(monkeypatch, rate, fake_hold)

    assert await pipeline.ReservationRoundGate(ctx).admit(40_000, 0) is True

    [(amount, tokens, model_is_free)] = holds
    assert float(amount) == pytest.approx(dollars)
    assert tokens == 10_000
    assert model_is_free is (dollars == 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "output_tokens"), [(2_000, 2_000), (None, 8_000)], ids=["reported", "unreported"])
async def test_a_tool_loop_round_holds_what_the_round_before_wrote(
    monkeypatch: pytest.MonkeyPatch, written: int | None, output_tokens: int
) -> None:
    """The round before's reported output is held at the output rate; with no report, the request's output limit is."""
    holds: list[tuple[Decimal, int]] = []

    async def fake_hold(
        db: Any, handle: Any, amount: Decimal, *, strategy: str, tokens: int = 0, model_is_free: bool = False
    ) -> Decimal:
        holds.append((amount, tokens))
        return amount

    ctx = _round_gate_ctx(monkeypatch, 10.0, fake_hold)

    assert await pipeline.ReservationRoundGate(ctx).admit(40_000, written) is True

    [(amount, tokens)] = holds
    assert float(amount) == pytest.approx((10_000 + output_tokens) * 10 / 1_000_000)
    assert tokens == 10_000 + output_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("written", [None, 500_000], ids=["unreported", "reported"])
async def test_a_tool_loop_round_bounds_its_tokens_at_the_model_limit(
    monkeypatch: pytest.MonkeyPatch, written: int | None
) -> None:
    """The round's dollars and its tokens are the same figure, capped at what the model serves.

    A client can declare a million output tokens and a round can report writing more than the model could, so
    an uncapped token hold bills the token ceiling for output nobody wrote.
    """
    holds: list[tuple[Decimal, int]] = []

    async def fake_hold(
        db: Any, handle: Any, amount: Decimal, *, strategy: str, tokens: int = 0, model_is_free: bool = False
    ) -> Decimal:
        holds.append((amount, tokens))
        return amount

    monkeypatch.setattr(
        pipeline,
        "ModelLimits",
        SimpleNamespace(of=lambda *_args, **_kwargs: ModelLimits(context_window=None, max_output_tokens=8_000)),
    )
    ctx = _round_gate_ctx(monkeypatch, 10.0, fake_hold)
    assert ctx.estimate_inputs is not None
    ctx.estimate_inputs = dataclasses.replace(ctx.estimate_inputs, max_output_tokens=1_000_000)

    assert await pipeline.ReservationRoundGate(ctx).admit(40_000, written) is True

    [(amount, tokens)] = holds
    assert float(amount) == pytest.approx((10_000 + 8_000) * 10 / 1_000_000)
    assert tokens == 10_000 + 8_000


@pytest.mark.asyncio
async def test_a_tool_loop_round_holds_every_choices_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """A round of an ``n``-choice request holds the model limit once per choice, priced and counted alike.

    The request's output limit is applied per choice before the round is priced, so a second clamp at the
    model's limit would hold one choice's output in dollars and every choice's in tokens.
    """
    holds: list[tuple[Decimal, int]] = []

    async def fake_hold(
        db: Any, handle: Any, amount: Decimal, *, strategy: str, tokens: int = 0, model_is_free: bool = False
    ) -> Decimal:
        holds.append((amount, tokens))
        return amount

    monkeypatch.setattr(
        pipeline,
        "ModelLimits",
        SimpleNamespace(of=lambda *_args, **_kwargs: ModelLimits(context_window=None, max_output_tokens=8_000)),
    )
    ctx = _round_gate_ctx(monkeypatch, 10.0, fake_hold)
    assert ctx.estimate_inputs is not None
    ctx.estimate_inputs = dataclasses.replace(ctx.estimate_inputs, max_output_tokens=None, choices=3)

    assert await pipeline.ReservationRoundGate(ctx).admit(40_000, None) is True

    [(amount, tokens)] = holds
    assert float(amount) == pytest.approx((10_000 + 24_000) * 10 / 1_000_000)
    assert tokens == 10_000 + 24_000


@pytest.mark.asyncio
@pytest.mark.parametrize(("reserved", "fits"), [(False, True), (True, False)], ids=["holds nothing", "unledgered"])
async def test_a_tool_loop_round_grows_no_hold_without_a_ledger_row(
    monkeypatch: pytest.MonkeyPatch, reserved: bool, fits: bool
) -> None:
    """A request that holds nothing is not gated; one whose hold has no ledger row ends its loop at that round.

    A hold with no ledger row cannot be reclaimed if the request is abandoned, so it is not grown.
    """
    hold = AsyncMock(return_value=Decimal("0.1"))
    ctx = _round_gate_ctx(monkeypatch, 10.0, hold)
    assert ctx.reservation is not None
    ctx.reservation.reservation_id = None
    ctx.reservation.reserved = reserved

    assert await pipeline.ReservationRoundGate(ctx).admit(40_000, 0) is fits
    hold.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["no room", "database"])
async def test_a_tool_loop_round_that_cannot_be_held_is_refused(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """A round the budgets have no room for, or cannot be asked about, is not held and is sent as the last."""

    async def fake_hold(
        db: Any, handle: Any, amount: Decimal, *, strategy: str, tokens: int = 0, model_is_free: bool = False
    ) -> Decimal | None:
        if failure == "database":
            raise SQLAlchemyError("budgets unavailable")
        return None

    ctx = _round_gate_ctx(monkeypatch, 10.0, fake_hold)

    assert await pipeline.ReservationRoundGate(ctx).admit(40_000, 0) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "loop", "stream"),
    [
        ("chat", "mcp_tool_loop", False),
        ("chat", "mcp_tool_loop_stream", True),
        ("messages", "anthropic_tool_loop", False),
        ("messages", "anthropic_tool_loop_stream", True),
        ("responses", "responses_tool_loop", False),
        ("responses", "responses_tool_loop_stream", True),
    ],
)
async def test_every_format_hands_the_round_gate_to_its_tool_loop(
    monkeypatch: pytest.MonkeyPatch, route: str, loop: str, stream: bool
) -> None:
    module = importlib.import_module(f"gateway.api.routes.{route}")
    seen: dict[str, Any] = {}
    gate = cast(Any, object())

    def fake_stream(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return None

    async def fake_loop(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return None

    monkeypatch.setattr(module, loop, fake_stream if stream else fake_loop)
    adapter = module._ADAPTER
    kwargs = {"model": "m", "messages": []}
    if stream:
        adapter.open_tool_loop_stream(kwargs, cast(Any, object()), 3, round_gate=gate)
    else:
        await adapter.run_tool_loop(kwargs, cast(Any, object()), 3, round_gate=gate)

    assert seen["round_gate"] is gate


# ---------------------------------------------------------------------------
# Missing usage is billed from the request, not from whatever budget it held
# ---------------------------------------------------------------------------


def _unbudgeted() -> ReservationHandle:
    """A request a user with no budget, or only scoped budget, holds nothing on."""
    return ReservationHandle(
        user_id="user-1",
        estimate=Decimal(0),
        reserved=False,
        strategy="for_update",
        scope_ceilings=(),
    )


@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_an_answer_without_usage_is_billed_from_the_request_when_it_held_nothing(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, policy: str
) -> None:
    """A user with no per-user budget holds zero, so the hold cannot be what the answer is billed at."""
    settlement = _Settlement()
    settlement.install(monkeypatch)
    config = GatewayConfig(stream_missing_usage_policy=cast(Any, policy))

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), config, reservation=_unbudgeted()))
    else:
        await _run_non_stream(monkeypatch, result=_completion(usage=None), reservation=_unbudgeted(), config=config)

    (logged,) = settlement.logged
    assert logged["cost_override"] == _ESTIMATE
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.refunded == 0


@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_a_fallback_that_answers_without_usage_settles_the_tokens_of_the_model_that_answered(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, policy: str
) -> None:
    """A larger head grows the token hold, and a fallback to a smaller model must not settle that grown figure.

    The hold only ever grows, on failover top-ups and round holds, so settling it records more tokens than the
    model that answered could have written. The serving model's own size is what the token ceiling settles at.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    limits = {("openai", "gpt-4"): 8_000}

    def fake_limits(_config: Any, _catalog: Any, model_key: str, _organization_id: Any = None, **_kwargs: Any) -> Any:
        provider, _, model_id = model_key.partition(":")
        return ModelLimits(context_window=None, max_output_tokens=limits.get((provider, model_id)))

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    config = GatewayConfig(stream_missing_usage_policy=cast(Any, policy))
    head = dataclasses.replace(_SIZE, max_output_tokens=1_000_000, model_output_limit=64_000)
    # The hold a larger head grew to, which the smaller model that answers does not cost.
    held = _reservation()
    held.token_estimate = head.estimated_tokens()

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), config, reservation=held, estimate_inputs=head))
    else:
        await _run_non_stream(
            monkeypatch,
            result=_completion(usage=None),
            reservation=held,
            config=config,
            estimate_inputs=head,
        )

    # The prompt's ten thousand and the eight thousand the serving model writes, not the head's 74,000.
    assert settlement.settlement_sizes[0].model_output_limit == 8_000
    assert settlement.settled_tokens == [10_000 + 8_000]
    assert held.token_estimate == 74_000


@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_an_answer_without_usage_is_priced_at_the_limit_of_the_model_that_served_it(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, policy: str
) -> None:
    """The request's size carries the head's output limit, but the settlement is for the model that served it.

    A failover can land on a model that writes less, or one the catalog does not describe, so the limit is
    looked up again for the serving candidate and none applied where the catalog knows none.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    limits = {("openai", "gpt-4"): 8_000}

    def fake_limits(_config: Any, _catalog: Any, model_key: str, _organization_id: Any = None, **_kwargs: Any) -> Any:
        provider, _, model_id = model_key.partition(":")
        return ModelLimits(context_window=None, max_output_tokens=limits.get((provider, model_id)))

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    config = GatewayConfig(stream_missing_usage_policy=cast(Any, policy))
    head = dataclasses.replace(_SIZE, model_output_limit=16_000)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), config, estimate_inputs=head))
    else:
        await _run_non_stream(
            monkeypatch, result=_completion(usage=None), reservation=_reservation(), config=config, estimate_inputs=head
        )

    assert settlement.settlement_sizes[0].model_output_limit == 8_000
    # Priced from the serving candidate's limit, not the head's sixteen thousand. The fixture rate prices the
    # prompt and an output rate of zero, so what shows here is that the size the amount was priced from changed.
    assert settlement.reconciled == [_ESTIMATE]


@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
@pytest.mark.asyncio
async def test_an_answer_without_usage_on_a_model_the_catalog_does_not_describe_keeps_the_declared_cap(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """No limit to look up is not the head's limit: the request's own declared cap stands."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    def no_limits(*_args: Any, **_kwargs: Any) -> Any:
        return ModelLimits(context_window=None, max_output_tokens=None)

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=no_limits))
    config = GatewayConfig(stream_missing_usage_policy="estimate")
    head = dataclasses.replace(_SIZE, max_output_tokens=1_000_000, model_output_limit=16_000)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), config, estimate_inputs=head))
    else:
        await _run_non_stream(
            monkeypatch, result=_completion(usage=None), reservation=_reservation(), config=config, estimate_inputs=head
        )

    assert settlement.settlement_sizes[0].model_output_limit is None
    assert settlement.settlement_sizes[0].max_output_tokens == 1_000_000
    assert settlement.reconciled == [_ESTIMATE]


@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_a_single_attempt_stream_settles_its_answer_by_the_implementation_it_resolved(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """The single-attempt stream's settlement prices the implementation the dispatch resolved to.

    The route hands ``run_single_attempt_stream`` the instance it billed on, which a hosted region's name or an
    organization key's slug is not, so the implementation is the one ``_prepare_for_dispatch`` recorded.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    def fake_limits(
        _config: Any, _catalog: Any, _model_key: str, _organization_id: Any = None, *, provider_type: Any = None
    ) -> Any:
        return ModelLimits(context_window=None, max_output_tokens=4_096 if provider_type == "openai" else None)

    async def no_chunk(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
        async def gen() -> AsyncIterator[ChatCompletionChunk]:
            yield _chunk()

        return gen()

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    monkeypatch.setattr(chat, "acompletion", no_chunk)
    config = GatewayConfig(stream_missing_usage_policy=cast(Any, policy))
    ctx = _ctx(config, db=object(), log_writer=object(), reservation=_reservation())
    ctx.served_provider_type = "openai"
    ctx.estimate_inputs = dataclasses.replace(_SIZE, max_output_tokens=1_000_000)

    response = await run_single_attempt_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(config=config),
        call_kwargs={"model": "openai:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        provider="hosted-openai@eu",
        model="gpt-4",
    )
    await _drain(response)

    # Priced from the four thousand the implementation serves, not the declared million.
    assert settlement.settlement_sizes[0].model_output_limit == 4_096


@pytest.mark.parametrize(
    "instance", ["team-openai", "hosted-openai@eu"], ids=["organization key slug", "hosted region"]
)
@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
@pytest.mark.asyncio
async def test_an_answer_without_usage_is_priced_by_the_implementation_that_served_it(
    monkeypatch: pytest.MonkeyPatch, instance: str, streamed: bool
) -> None:
    """A slug and a hosted region are instance names, and models.dev lists the model under its implementation.

    Both settlement paths take the implementation the dispatch resolved to: asked by the name, the catalog finds
    no entry and a declared million-token cap is billed uncapped.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)

    def fake_limits(
        _config: Any, _catalog: Any, _model_key: str, _organization_id: Any = None, *, provider_type: Any = None
    ) -> Any:
        return ModelLimits(context_window=None, max_output_tokens=4_096 if provider_type == "openai" else None)

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    config = GatewayConfig(stream_missing_usage_policy="estimate")
    head = dataclasses.replace(_SIZE, max_output_tokens=1_000_000)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), config, provider=instance, provider_type="openai", estimate_inputs=head))
    else:
        await _run_non_stream(
            monkeypatch,
            result=_completion(usage=None),
            reservation=_reservation(),
            config=config,
            estimate_inputs=head,
            provider=instance,
            provider_type="openai",
        )

    # Priced from the four thousand the implementation serves, not the declared million.
    assert settlement.settlement_sizes[0].model_output_limit == 4_096
    assert settlement.reconciled == [_ESTIMATE]


@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_an_answer_without_usage_counts_its_tokens_on_a_scoped_ceiling(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, policy: str
) -> None:
    """A user whose only ceiling is scoped holds no tokens on their own row.

    Settling the unreported tokens from the per-user hold records zero for a request that certainly used some,
    so a token ceiling never sees it. The request's own size is what the token axis settles at.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    config = GatewayConfig(stream_missing_usage_policy=cast(Any, policy))
    # Scoped only: nothing held on the user's row, everything held on the ceiling.
    scoped = ReservationHandle(
        user_id="user-1",
        estimate=Decimal(0),
        reserved=True,
        strategy="for_update",
        scope_ceilings=(),
        scoped_budgets=(ApplicableBudget(budget_id="budget-1", scope_type="api_token", provider_key_id=None),),
        token_estimate=0,
        scoped_token_estimate=_SIZE.estimated_tokens(),
    )

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), config, reservation=scoped))
    else:
        await _run_non_stream(monkeypatch, result=_completion(usage=None), reservation=scoped, config=config)

    assert settlement.settled_tokens == [_SIZE.estimated_tokens()]


@pytest.mark.parametrize("streamed", [False, True], ids=["completion", "stream"])
@pytest.mark.asyncio
async def test_an_answer_without_usage_with_no_rate_settles_at_nothing(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """An unpriced model has no estimate to charge, and charging a made-up one would invent a price."""
    settlement = _Settlement(priced=False)
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), GatewayConfig(stream_missing_usage_policy="estimate")))
    else:
        await _run_non_stream(
            monkeypatch,
            result=_completion(usage=None),
            reservation=_reservation(),
            config=GatewayConfig(stream_missing_usage_policy="estimate"),
        )

    # No rate priced the request, so it settles at the estimate's own zero rather than the hold.
    assert settlement.reconciled == [Decimal(0)]
    assert settlement.refunded == 0


# What the stubbed metrics report. A model models.dev describes under the implementation it is dispatched to
# has an output limit there; asked by any other name it has none, so the declared cap stands and a settlement
# that took the name prices the millions rather than the thousands.
_IMPLEMENTATION_LIMIT = 4_096
_UNBOUNDED = 1_000_000


def _limit_by_implementation(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_limits(
        _config: Any, _catalog: Any, _model_key: str, _organization_id: Any = None, *, provider_type: Any = None
    ) -> Any:
        return ModelLimits(
            context_window=None, max_output_tokens=_IMPLEMENTATION_LIMIT if provider_type == "openai" else None
        )

    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))


async def _one_chunk(**kwargs: Any) -> AsyncIterator[ChatCompletionChunk]:
    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    return stream()


def _fails_first_then_streams() -> Callable[..., Awaitable[Any]]:
    """A provider whose first candidate is cut and whose next answers a complete stream without usage."""
    calls: list[str] = []

    async def provider(**kwargs: Any) -> Any:
        calls.append(str(kwargs.get("model")))
        if len(calls) == 1:
            raise _FailedToString
        return await _one_chunk()

    return provider


class _FailedToString(Exception):
    """An upstream failure whose string form happens to be a different provider's name."""

    def __str__(self) -> str:
        return "together"


async def _keep_reservation(_db: Any, _handle: Any, **_kwargs: Any) -> None:
    """Grow the reservation by nothing, so a fallover prices its candidate without a database."""


async def _move_nothing(_db: Any, _attempt: Any) -> None:
    """Move the reservation onto no budget, so a candidate is admitted without a database."""


def _plan_context(
    plan: CompiledPlan,
    *,
    reservation: ReservationHandle | None = None,
    estimate_inputs: EstimateInputs | None = _SIZE,
) -> RequestContext:
    ctx = _ctx(GatewayConfig(stream_missing_usage_policy="estimate"), db=object(), log_writer=object())
    ctx.plan = plan
    ctx.reservation = reservation if reservation is not None else _reservation()
    ctx.estimate_inputs = estimate_inputs
    return ctx


@pytest.mark.asyncio
async def test_a_plans_streamed_failover_settles_an_answer_without_usage_by_its_own_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan's walk names the implementation of the candidate it opens the stream on.

    The head fails and a candidate whose instance is not its implementation serves without usage, so the
    settlement is asked by the candidate's implementation, never the head's implementation nor a name.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    _limit_by_implementation(monkeypatch)

    monkeypatch.setattr(chat, "acompletion", _fails_first_then_streams())
    monkeypatch.setattr(pipeline, "increase_reservation", _keep_reservation)
    # The head is answered with the implementation it is dispatched to, and no limit of its own, so only
    # the candidate that serves can bound the millions the caller declared.
    failed = Attempt(1, "together", LLMProvider.TOGETHER, "llama-3.3", {"api_key": "sk-together"})
    served = Attempt(2, "hosted-openai@eu", LLMProvider.OPENAI, "gpt-4", {"api_key": "sk-openai"})
    ctx = _plan_context(
        CompiledPlan("model", [failed, served]),
        estimate_inputs=dataclasses.replace(_SIZE, max_output_tokens=_UNBOUNDED),
    )

    response = await run_single_attempt_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "together:llama-3.3", "messages": [{"role": "user", "content": "hi"}]},
        provider=LLMProvider.TOGETHER,
        model="llama-3.3",
        base_request_fields={"messages": [{"role": "user", "content": "hi"}]},
    )
    await _drain(response)

    assert settlement.settlement_sizes[0].model_output_limit == _IMPLEMENTATION_LIMIT
    assert settlement.reconciled == [_ESTIMATE]


@pytest.mark.asyncio
async def test_a_plans_streamed_answer_without_usage_names_the_candidate_it_opened_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stream's own dispatch is what the settlement prices, on the candidate the plan opened.

    The walk stops the head over a failure whose string form is another provider's name, and the candidate
    that serves reports no usage: the settlement is priced by the candidate's implementation, which is
    neither the head's nor anything read off the failure.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    _limit_by_implementation(monkeypatch)

    monkeypatch.setattr(chat, "acompletion", _fails_first_then_streams())
    monkeypatch.setattr(pipeline, "increase_reservation", _keep_reservation)
    failed = Attempt(1, "together", LLMProvider.TOGETHER, "m", {"api_key": "sk-together"})
    served = Attempt(2, "team-openai", LLMProvider.OPENAI, "gpt-4", {"api_key": "sk-openai"})
    ctx = _plan_context(
        CompiledPlan("model", [failed, served]),
        estimate_inputs=dataclasses.replace(_SIZE, max_output_tokens=_UNBOUNDED),
    )

    response = await run_single_attempt_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "together:m", "messages": [{"role": "user", "content": "hi"}]},
        provider=LLMProvider.TOGETHER,
        model="m",
        base_request_fields={"messages": [{"role": "user", "content": "hi"}]},
    )
    await _drain(response)

    assert settlement.settlement_sizes[0].model_output_limit == _IMPLEMENTATION_LIMIT
    assert settlement.reconciled == [_ESTIMATE]


@pytest.mark.asyncio
async def test_a_plans_non_streamed_failover_settles_an_answer_without_usage_by_its_own_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan's non-streamed walk notes each candidate's implementation as it dispatches it.

    Driven through ``run_non_stream`` itself, with nothing on the context standing in for what the walk
    noted: the head falls over to an organization key's slug, which answers without usage, and the
    settlement is priced by the implementation behind that slug.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    _limit_by_implementation(monkeypatch)
    attempted: list[str] = []

    async def provider(**_kwargs: Any) -> ChatCompletion:
        attempted.append("call")
        if len(attempted) == 1:
            raise _FailedToString
        return _completion(usage=None)

    monkeypatch.setattr(chat, "acompletion", provider)
    monkeypatch.setattr(pipeline, "increase_reservation", _keep_reservation)
    monkeypatch.setattr(pipeline, "move_reservation_for_attempt", _move_nothing)
    failed = Attempt(1, "together", LLMProvider.TOGETHER, "m", {"api_key": "sk-together"})
    served = Attempt(2, "team-openai", LLMProvider.OPENAI, "gpt-4", {"api_key": "sk-openai"})
    ctx = _plan_context(
        CompiledPlan("model", [failed, served]),
        estimate_inputs=dataclasses.replace(_SIZE, max_output_tokens=_UNBOUNDED),
    )

    await run_non_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "together:m", "messages": [{"role": "user", "content": "hi"}]},
        response=Response(),
        provider=LLMProvider.TOGETHER,
        model="m",
        base_request_fields={"messages": [{"role": "user", "content": "hi"}]},
    )

    # Both candidates were sent the request, so the second is the one that answered.
    assert len(attempted) == 2
    assert settlement.settlement_sizes[0].model_output_limit == _IMPLEMENTATION_LIMIT
    assert settlement.reconciled == [_ESTIMATE]


@pytest.mark.parametrize("streamed", [True, False], ids=["stream", "completion"])
@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_a_tool_call_on_an_answer_without_usage_is_billed_once(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, policy: str
) -> None:
    """Reconcile is the only writer of spend, so it has to settle the row's whole cost, tool work included."""
    tool_cost = Decimal("0.01")
    settlement = _Settlement(tool_cost=tool_cost)
    settlement.install(monkeypatch)
    tally = ToolUsageTally()
    tally.record_success("web_search", cost=tool_cost)
    config = GatewayConfig(stream_missing_usage_policy=cast(Any, policy))

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk()

    if streamed:
        await _drain(_build(stream(), config, tool_tally=tally))
    else:
        await _run_non_stream(monkeypatch, result=_completion(usage=None), reservation=_reservation(), config=config)

    (logged,) = settlement.logged
    # The model's own estimate, and the search beside it.
    assert logged["cost_override"] == _ESTIMATE
    # The search ran as its own charge with its own reservation, and the row records
    # it, so the request settles at the row's whole cost or its share never reaches spend.
    assert settlement.reconciled == [_ESTIMATE + tool_cost]


async def _refuse_forbidden(guardrails: list[GuardrailConfig], text: str, **_kwargs: Any) -> GuardrailVerdict:
    return GuardrailVerdict(
        results=[GuardrailResult(profile=g.profile, mode=g.mode, valid="forbidden" not in text) for g in guardrails]
    )


@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_a_refused_answer_without_usage_is_billed_its_estimate(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """A guardrail refusing the answer does not make the provider's work free.

    The provider answered in full, so a refusal that reports no usage settles per
    ``stream_missing_usage_policy`` like any other answer without usage. The row keeps
    the refusal's own error and status beside the charge.
    """
    settlement = _Settlement()
    settlement.install(monkeypatch)
    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", _refuse_forbidden)
    config = GatewayConfig(stream_missing_usage_policy=cast(Any, policy))

    async def fake_acompletion(**_kwargs: Any) -> Any:
        return _completion(usage=None).model_copy(
            update={
                "choices": [
                    Choice(
                        index=0,
                        message=ChatCompletionMessage(role="assistant", content="a forbidden answer"),
                        finish_reason="stop",
                    )
                ]
            }
        )

    monkeypatch.setattr(chat, "acompletion", fake_acompletion)
    ctx = _ctx(config, db=object(), log_writer=object(), reservation=_reservation())
    ctx.estimate_inputs = _SIZE
    guardrails = RequestGuardrails([GuardrailConfig(profile="mod", mode="block", on=["output"])], response=Response())

    with pytest.raises(AnswerRefused) as refused:
        await run_non_stream(
            adapter=chat._ADAPTER,
            ctx=ctx,
            tool_ctx=_tool_ctx(guardrails=guardrails),
            call_kwargs={"model": "openai:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            response=Response(),
            provider=LLMProvider.OPENAI,
            model="gpt-4",
        )

    (logged,) = settlement.logged
    assert logged["cost_override"] == _ESTIMATE
    assert logged["answered"] is True
    # The refusal is the row's failure, not the policy's own "no usage" text.
    assert logged["error"] == UpstreamFailure(refused.value).logged_message
    assert logged["status_code"] == refused.value.status_code
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.refunded == 0


@pytest.mark.parametrize("policy", ["estimate", "fail"])
@pytest.mark.asyncio
async def test_a_streamed_answer_refused_without_usage_is_billed_its_estimate(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def refused() -> AsyncIterator[ChatCompletionChunk]:
        raise AnswerRefused({"message": "blocked"})
        yield  # pragma: no cover

    await _drain(_build(refused(), GatewayConfig(stream_missing_usage_policy=cast(Any, policy))))

    (logged,) = settlement.logged
    assert logged["cost_override"] == _ESTIMATE
    assert logged["answered"] is True
    assert settlement.reconciled == [_ESTIMATE]
    assert settlement.refunded == 0


@pytest.mark.asyncio
async def test_run_non_stream_records_resolved_serving_provider_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-streaming usage attribution uses the resolved candidate implementation, not the slug."""
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def fake_acompletion(**_kwargs: Any) -> Any:
        return _completion()

    monkeypatch.setattr(chat, "acompletion", fake_acompletion)
    config = GatewayConfig()
    ctx = _ctx(config, db=object(), log_writer=object())
    ctx.served_provider_type = "openai"

    await run_non_stream(
        adapter=chat._ADAPTER,
        ctx=ctx,
        tool_ctx=_tool_ctx(),
        call_kwargs={"model": "org-openai-eu:gpt-4", "messages": [{"role": "user", "content": "hi"}]},
        response=Response(),
        provider="org-openai-eu",
        model="gpt-4",
    )

    (logged,) = settlement.logged
    assert logged["provider"] == "org-openai-eu"
    assert logged["provider_type"] == "openai"


@pytest.mark.asyncio
async def test_a_skipped_attempt_records_the_refusals_code_and_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    refused = InsufficientFundsError(Decimal(0), action_url="https://example.test/billing", reason="wallet_empty")
    refusal = HTTPException(status_code=402, detail=refused.public_message, headers=refused.refusal_headers())

    await log_skipped_attempt(_reporting_ctx(RecordingListener()), chat._ADAPTER, _refused_attempt(), refusal)

    [row] = settlement.logged
    assert (row["status_code"], row["error_code"], row["error_reason"]) == (402, "insufficient_funds", "wallet_empty")


@pytest.mark.asyncio
async def test_an_absorbed_attempt_records_the_code_its_failure_was_classified_under(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    failure = HTTPException(status_code=429, detail="slow down", headers={"Otari-Error-Code": "rate_limited"})

    await log_absorbed_attempt(_reporting_ctx(RecordingListener()), chat._ADAPTER, _refused_attempt(), failure)
    await background_tasks_done()

    [row] = settlement.logged
    assert (row["error_code"], row["error_reason"]) == ("rate_limited", None)


@pytest.mark.asyncio
async def test_tool_counts_are_kept_when_the_connection_drops_while_pricing_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # asyncpg's refused and reset connections reach the caller unwrapped.
    monkeypatch.setattr(pipeline, "price_tool_calls", AsyncMock(side_effect=ConnectionResetError("reset")))
    monkeypatch.setattr(pipeline, "organization_for_workspace_id", AsyncMock(return_value=None))
    tally = ToolUsageTally()
    tally.record_result("search", "ok")
    usage_log = UsageLog(endpoint="/v1/chat/completions", model="m", provider="p")

    cost, _ = await pipeline_settlement._apply_tool_charges(AsyncMock(), usage_log, tally)

    assert cost is None
    assert usage_log.billing_meters


@pytest.mark.asyncio
async def test_a_dropped_connection_does_not_stop_a_settlement_from_being_discarded() -> None:
    db = SimpleNamespace(rollback=AsyncMock(side_effect=ConnectionResetError("reset")))

    await pipeline_settlement._discard_uncommitted(cast(Any, SimpleNamespace(db=db)))

    db.rollback.assert_awaited_once()


def _named_anthropic_ctx() -> RequestContext:
    config = GatewayConfig(providers={"claude-eu": {"provider_type": "anthropic", "api_key": "sk-ant"}})
    return _ctx(config, db=SimpleNamespace(begin_nested=None), log_writer=object(), reservation=_reservation())


@pytest.mark.asyncio
@pytest.mark.parametrize("through", ["failure", "exhausted-plan"])
async def test_a_failure_row_names_the_implementation_of_a_named_instance(
    monkeypatch: pytest.MonkeyPatch, through: str
) -> None:
    """Provider tool calls are priced by implementation, so the row has to carry it."""
    settlement = _Settlement()
    settlement.install(monkeypatch)
    ctx = _named_anthropic_ctx()

    if through == "failure":
        await pipeline._log_failure_and_refund(ctx, chat._ADAPTER, "claude-eu", "claude-sonnet", "boom", 502)
    else:
        ctx.plan = CompiledPlan("policy", [Attempt(1, "claude-eu", LLMProvider.ANTHROPIC, "claude-sonnet")])
        await log_exhausted_plan(ctx, chat._ADAPTER, HTTPException(status_code=502, detail="boom"))

    (logged,) = settlement.logged
    assert logged["provider_type"] == "anthropic"


@pytest.mark.asyncio
async def test_a_retried_settlement_counts_the_tokens_an_unreported_answer_was_estimated_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    attempts = 0

    async def first_settlement_fails(db: Any, handle: Any, actual_cost: float, *, actual_tokens: int = 0) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement commit failed")
        settlement.settled_tokens.append(actual_tokens)

    monkeypatch.setattr(pipeline, "reconcile_reservation", first_settlement_fails)

    with pytest.raises(HTTPException):
        await _run_non_stream(monkeypatch, result=_completion(), reservation=_reservation(), db=_RollbackDb())

    assert settlement.settled_tokens == [_SIZE.prompt_chars // 4 + _SIZE.default_output_tokens]


def _three_candidates() -> CompiledPlan:
    return CompiledPlan(
        "policy",
        [
            Attempt(1, "openai", LLMProvider.OPENAI, "gpt-4", {}),
            Attempt(2, "together", LLMProvider.TOGETHER, "llama", {}),
            Attempt(3, "mistral", LLMProvider.MISTRAL, "large", {}),
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", ["after-the-answer", "sandbox-lost", "stream-sandbox-lost", "hosted-elsewhere"])
async def test_a_failure_row_after_a_walk_names_the_candidate_that_was_sent(
    monkeypatch: pytest.MonkeyPatch, failed: str
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    # A hosted candidate is served under another instance name than the plan's.
    served_by = "together-eu" if failed == "hosted-elsewhere" else "together"

    async def sent_to_the_second(**kwargs: Any) -> tuple[Attempt, Any]:
        attempt = dataclasses.replace(kwargs["attempts"][1], instance=served_by)
        return attempt, await kwargs["run_attempt"](attempt, {}, lambda: None)

    async def dispatched(**_kwargs: Any) -> Any:
        if failed != "after-the-answer":
            lost = SandboxNotReachableError("gone")
            AnsweredRounds(result=_completion(usage=_ANSWERED)).attach(lost)
            raise lost
        return _completion(usage=_ANSWERED)

    async def breaks(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("rate lookup failed")

    monkeypatch.setattr(pipeline, "walk_attempts", sent_to_the_second)
    monkeypatch.setattr(pipeline, "dispatch_non_stream", dispatched)
    monkeypatch.setattr(pipeline, "open_stream", dispatched)
    monkeypatch.setattr(pipeline_settlement, "top_up_reservation_for_attempt", AsyncMock())
    if failed == "after-the-answer":
        monkeypatch.setattr(pipeline, "bills_per_request", breaks)
    ctx = _ctx(GatewayConfig(), db=_RollbackDb(), log_writer=object(), reservation=_reservation())
    ctx.plan = _three_candidates()
    ctx.request_group_id = "group"
    run = run_single_attempt_stream if failed == "stream-sandbox-lost" else run_non_stream

    with pytest.raises(HTTPException):
        await run(
            adapter=chat._ADAPTER,
            ctx=ctx,
            tool_ctx=_tool_ctx(),
            call_kwargs={},
            response=Response(),
            provider="openai",
            model="gpt-4",
            base_request_fields={},
        )

    logged = settlement.logged[-1]
    assert (logged["provider"], logged["model"]) == (served_by, "llama")
    assert logged["attribution"].position == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("row", ["skipped", "refused-before-dispatch", "dispatched"])
async def test_only_a_candidate_that_was_sent_counts_as_an_upstream_attempt(
    monkeypatch: pytest.MonkeyPatch, row: str
) -> None:
    _no_pricing(monkeypatch)
    counted: list[str] = []
    monkeypatch.setattr(pipeline, "record_attempt", lambda provider, *_args, **_kwargs: counted.append(provider))
    ctx = _ctx(GatewayConfig(), db=object(), log_writer=_FakeLogWriter())
    ctx.plan = _three_candidates()
    attempt = ctx.plan.attempts[0]
    refusal = HTTPException(status_code=429, detail="rate limited")

    if row == "skipped":
        await log_skipped_attempt(ctx, chat._ADAPTER, attempt, refusal)
    else:
        if row == "dispatched":
            ctx.serving = (attempt.instance, attempt.model, False, "openai")
        await log_exhausted_plan(ctx, chat._ADAPTER, refusal, attempt)

    assert counted == (["openai"] if row == "dispatched" else [])


def _responses_code_done_event(
    *, call_id: str = "ci_1", container_id: str = "cntr_1", status: str = "completed"
) -> Any:
    from openai.types.responses import ResponseOutputItemDoneEvent

    return ResponseOutputItemDoneEvent.model_validate(
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "sequence_number": 2,
            "item": {
                "id": call_id,
                "type": "code_interpreter_call",
                "status": status,
                "container_id": container_id,
                "code": "print(1)",
                "outputs": [],
            },
        }
    )


def _responses_text_delta_event(text: str = "abcd" * 5) -> Any:
    from openai.types.responses import ResponseTextDeltaEvent

    return ResponseTextDeltaEvent.model_validate(
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 1,
            "content_index": 0,
            "delta": text,
            "logprobs": [],
            "sequence_number": 3,
        }
    )


def _responses_completed_event(*, container_id: str = "cntr_1", with_usage: bool = True) -> Any:
    from openai.types.responses import ResponseCompletedEvent

    return ResponseCompletedEvent.model_validate(
        {
            "type": "response.completed",
            "sequence_number": 4,
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "model": "gpt-4o",
                "status": "completed",
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "output": [
                    {
                        "id": "ci_1",
                        "type": "code_interpreter_call",
                        "status": "completed",
                        "container_id": container_id,
                        "code": "print(1)",
                        "outputs": [],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": 5,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 15,
                }
                if with_usage
                else None,
            },
        }
    )


def _responses_stream_response(
    stream: AsyncIterator[Any],
    config: GatewayConfig,
    *,
    provider: str = "openai",
    provider_type: str = "openai",
) -> Any:
    from gateway.api.routes import responses as responses_route

    return build_streaming_response(
        stream=stream,
        report_refusal=lambda _exc: None,
        adapter=responses_route._ADAPTER,
        config=config,
        db=cast(Any, object()),
        log_writer=cast(Any, object()),
        api_key_id="k1",
        model="gpt-4o",
        provider=provider,
        provider_type=provider_type,
        user_id=None,
        rate_limit_info=None,
        reservation=_reservation(),
        prompt_chars=40,
    )


@pytest.mark.asyncio
async def test_cut_responses_stream_records_the_provider_code_session_it_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[Any]:
        # Two calls in one container are one session.
        yield _responses_code_done_event(call_id="ci_1", container_id="cntr_1")
        yield _responses_code_done_event(call_id="ci_2", container_id="cntr_1")
        yield _responses_text_delta_event("abcd" * 5)
        raise httpx.RemoteProtocolError("peer closed connection")

    await _drain(_responses_stream_response(stream(), GatewayConfig(stream_missing_usage_policy="estimate")))

    (logged,) = settlement.logged
    assert logged["provider_code_sessions"] == 1
    # Token estimation is unchanged: the cut stream is still billed its estimate.
    assert logged["usage_override"] is not None
    assert logged["usage_override"].prompt_tokens == 10
    assert logged["usage_override"].completion_tokens == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["fail", "allow_free"])
async def test_cut_responses_stream_records_code_session_without_estimated_usage(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[Any]:
        yield _responses_code_done_event(call_id="ci_1", container_id="cntr_1")
        raise httpx.RemoteProtocolError("peer closed connection")

    await _drain(_responses_stream_response(stream(), GatewayConfig(stream_missing_usage_policy=cast(Any, policy))))

    (logged,) = settlement.logged
    assert logged["usage_override"] is None
    assert logged["provider_code_sessions"] == 1


@pytest.mark.asyncio
async def test_completed_responses_stream_counts_a_code_session_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[Any]:
        yield _responses_code_done_event(call_id="ci_1", container_id="cntr_1")
        yield _responses_completed_event(container_id="cntr_1")

    await _drain(_responses_stream_response(stream(), GatewayConfig(stream_missing_usage_policy="estimate")))

    (logged,) = settlement.logged
    assert logged["usage_override"].provider_code_executions == 1
    assert logged.get("provider_code_sessions", 0) == 0


@pytest.mark.asyncio
async def test_abandoned_responses_stream_records_code_session_under_allow_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[Any]:
        yield _responses_code_done_event(call_id="ci_1", container_id="cntr_1")
        await asyncio.sleep(10)

    config = GatewayConfig(stream_missing_usage_policy="allow_free", stream_abandoned_usage_wait_seconds=0.0)
    iterator = _responses_stream_response(stream(), config).body_iterator.__aiter__()
    await iterator.__anext__()
    await iterator.aclose()

    (logged,) = settlement.logged
    assert logged["provider_code_sessions"] == 1


@pytest.mark.asyncio
async def test_failed_tool_loop_counts_a_shared_code_container_once_across_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.services.mcp_loop import AnsweredRounds

    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[Any]:
        yield _responses_code_done_event(call_id="ci_round2", container_id="cntr_shared")
        yield _responses_code_done_event(call_id="ci_round2_b", container_id="cntr_new")
        exc = httpx.RemoteProtocolError("peer closed connection")
        AnsweredRounds(events=(_responses_completed_event(container_id="cntr_shared"),)).attach(exc)
        raise exc

    await _drain(_responses_stream_response(stream(), GatewayConfig(stream_missing_usage_policy="estimate")))

    (logged,) = settlement.logged
    assert logged["provider_code_sessions"] == 2


@pytest.mark.asyncio
async def test_cut_responses_stream_ignores_failed_and_gateway_code_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.services.tools import CODE_INTERPRETER_CALL_ID_PREFIX

    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[Any]:
        yield _responses_code_done_event(call_id="ci_1", container_id="cntr_failed", status="failed")
        yield _responses_code_done_event(call_id=CODE_INTERPRETER_CALL_ID_PREFIX + "1", container_id="cntr_gateway")
        yield _responses_text_delta_event("abcd" * 5)
        raise httpx.RemoteProtocolError("peer closed connection")

    await _drain(_responses_stream_response(stream(), GatewayConfig(stream_missing_usage_policy="estimate")))

    (logged,) = settlement.logged
    assert logged.get("provider_code_sessions", 0) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["allow_free", "fail"])
async def test_missing_usage_responses_stream_passes_resolved_provider_type(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)

    async def stream() -> AsyncIterator[Any]:
        yield _responses_code_done_event(call_id="ci_1", container_id="cntr_1")
        yield _responses_completed_event(container_id="cntr_1", with_usage=False)

    await _drain(
        _responses_stream_response(
            stream(),
            GatewayConfig(stream_missing_usage_policy=cast(Any, policy)),
            provider="team-openai",
            provider_type="openai",
        )
    )

    (logged,) = settlement.logged
    assert logged["provider"] == "team-openai"
    assert logged["provider_type"] == "openai"
    assert logged["provider_code_sessions"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "sessions"), [("failed", 0), ("in_progress", 0), ("completed", 1)])
async def test_a_cut_round_counts_only_its_completed_code_calls(
    monkeypatch: pytest.MonkeyPatch, status: str, sessions: int
) -> None:
    from openai.types.responses import Response

    from gateway.streaming import leave_cut_round

    settlement = _Settlement()
    settlement.install(monkeypatch)
    cut_round = Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-4o",
            "status": "failed",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "id": "ci_1",
                    "type": "code_interpreter_call",
                    "status": status,
                    "container_id": "cntr_1",
                    "code": "print(1)",
                    "outputs": [],
                }
            ],
            "usage": None,
        }
    )

    async def stream() -> AsyncIterator[Any]:
        yield _responses_text_delta_event("abcd" * 5)
        exc = httpx.RemoteProtocolError("peer closed connection")
        leave_cut_round(exc, cut_round)
        raise exc

    await _drain(_responses_stream_response(stream(), GatewayConfig(stream_missing_usage_policy="estimate")))

    (logged,) = settlement.logged
    assert logged.get("provider_code_sessions", 0) == sessions


def _loop_code_call(container_id: str, status: str, item_id: str) -> Any:
    from openai.types.responses import ResponseCodeInterpreterToolCall

    return ResponseCodeInterpreterToolCall.model_validate(
        {
            "type": "code_interpreter_call",
            "id": item_id,
            "container_id": container_id,
            "status": status,
            "code": "print(1)",
            "outputs": [],
        }
    )


async def _raising_after(*events: Any) -> AsyncIterator[Any]:
    for event in events:
        yield event
    raise httpx.RemoteProtocolError("peer closed connection")


def _tool_loop_with_failed_then_completed_containers(
    monkeypatch: pytest.MonkeyPatch, rounds: LoopRounds, *, cut: bool
) -> AsyncIterator[Any]:
    """Round 1 fails container A and calls a gateway tool, round 2 calls the tool again, and round 3
    completes containers B and C. With ``cut``, round 3's upstream drops before its terminal event.
    """
    from openai.types.responses import ResponseOutputItemDoneEvent
    from test_mcp_loop_responses import (
        _async_iter,
        _FakePool,
        _function_call,
        _function_call_args_done,
        _output_item_added,
        _response,
        _response_terminal,
    )

    from gateway.services import mcp_loop_responses as responses_loop_module
    from gateway.services.mcp_loop_responses import responses_tool_loop_stream

    def done(index: int, item: Any) -> Any:
        return ResponseOutputItemDoneEvent(
            type="response.output_item.done", item=item, output_index=index, sequence_number=0
        )

    def terminal(response: Any) -> Any:
        return _response_terminal("completed", output_tokens=1).model_copy(update={"response": response})

    failed_a = _loop_code_call("cntr_a", "failed", "ci_a")
    completed_b = _loop_code_call("cntr_b", "completed", "ci_b")
    completed_c = _loop_code_call("cntr_c", "completed", "ci_c")
    call_1 = _function_call("c1", "fetch_url", "{}")
    call_2 = _function_call("c2", "fetch_url", "{}")
    third: list[Any] = [done(0, completed_b), done(1, completed_c)]
    if not cut:
        third.append(terminal(_response(output=[completed_b, completed_c])))
    upstream = iter(
        [
            _async_iter(
                done(0, failed_a),
                _output_item_added(1, call_1),
                _function_call_args_done(1, "fc_item_1", "{}"),
                terminal(_response(output=[failed_a, call_1])),
            ),
            _async_iter(
                _output_item_added(0, call_2),
                _function_call_args_done(0, "fc_item_2", "{}"),
                terminal(_response(output=[call_2])),
            ),
            _raising_after(*third) if cut else _async_iter(*third),
        ]
    )

    async def respond(**kwargs: Any) -> Any:
        return next(upstream)

    monkeypatch.setattr(responses_loop_module, "aresponses", respond)
    return responses_tool_loop_stream(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
        rounds=rounds,
    )


def _responses_tool_loop_stream_response(stream: AsyncIterator[Any], rounds: LoopRounds) -> Any:
    from gateway.api.routes import responses as responses_route

    return build_streaming_response(
        stream=stream,
        report_refusal=lambda _exc: None,
        adapter=responses_route._ADAPTER,
        config=GatewayConfig(stream_missing_usage_policy="estimate"),
        db=cast(Any, object()),
        log_writer=cast(Any, object()),
        api_key_id="k1",
        model="gpt-4o",
        provider="openai",
        provider_type="openai",
        user_id=None,
        rate_limit_info=None,
        reservation=_reservation(),
        prompt_chars=40,
        loop_rounds=rounds,
    )


async def _drain_until_closed(response: Any) -> None:
    iterator = response.body_iterator.__aiter__()
    for _ in range(3):
        await iterator.__anext__()
    await iterator.aclose()


@pytest.mark.asyncio
async def test_a_cut_tool_loop_stream_does_not_bill_a_container_that_failed_in_an_earlier_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    rounds = LoopRounds()
    stream = _tool_loop_with_failed_then_completed_containers(monkeypatch, rounds, cut=True)

    await _drain(_responses_tool_loop_stream_response(stream, rounds))

    (logged,) = settlement.logged
    assert logged["provider_code_sessions"] == 2


@pytest.mark.asyncio
async def test_a_tool_loop_stream_the_client_left_does_not_bill_a_container_that_failed_earlier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    rounds = LoopRounds()
    stream = _tool_loop_with_failed_then_completed_containers(monkeypatch, rounds, cut=True)

    await _drain_until_closed(_responses_tool_loop_stream_response(stream, rounds))

    (logged,) = settlement.logged
    assert logged["provider_code_sessions"] == 2


@pytest.mark.asyncio
async def test_a_completed_tool_loop_stream_still_counts_every_folded_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settlement = _Settlement()
    settlement.install(monkeypatch)
    rounds = LoopRounds()
    stream = _tool_loop_with_failed_then_completed_containers(monkeypatch, rounds, cut=False)

    await _drain(_responses_tool_loop_stream_response(stream, rounds))

    (logged,) = settlement.logged
    assert logged["usage_override"].provider_code_executions == 3


def _tool_loop_with_two_failed_then_one_completed_container(
    monkeypatch: pytest.MonkeyPatch, rounds: LoopRounds, *, cut: bool
) -> AsyncIterator[Any]:
    """Round 1 fails containers A1 and A2 and calls a gateway tool, round 2 calls the tool again, and
    round 3 completes container B. With ``cut``, round 3's upstream drops before its terminal event.
    """
    from openai.types.responses import ResponseOutputItemDoneEvent
    from test_mcp_loop_responses import (
        _async_iter,
        _FakePool,
        _function_call,
        _function_call_args_done,
        _output_item_added,
        _response,
        _response_terminal,
    )

    from gateway.services import mcp_loop_responses as responses_loop_module
    from gateway.services.mcp_loop_responses import responses_tool_loop_stream

    def done(index: int, item: Any) -> Any:
        return ResponseOutputItemDoneEvent(
            type="response.output_item.done", item=item, output_index=index, sequence_number=0
        )

    def terminal(response: Any) -> Any:
        return _response_terminal("completed", output_tokens=1).model_copy(update={"response": response})

    failed_a1 = _loop_code_call("cntr_a1", "failed", "ci_a1")
    failed_a2 = _loop_code_call("cntr_a2", "failed", "ci_a2")
    completed_b = _loop_code_call("cntr_b", "completed", "ci_b")
    call_1 = _function_call("c1", "fetch_url", "{}")
    call_2 = _function_call("c2", "fetch_url", "{}")
    third: list[Any] = [done(0, completed_b)]
    if not cut:
        third.append(terminal(_response(output=[completed_b])))
    upstream = iter(
        [
            _async_iter(
                done(0, failed_a1),
                done(1, failed_a2),
                _output_item_added(2, call_1),
                _function_call_args_done(2, "fc_item_1", "{}"),
                terminal(_response(output=[failed_a1, failed_a2, call_1])),
            ),
            _async_iter(
                _output_item_added(0, call_2),
                _function_call_args_done(0, "fc_item_2", "{}"),
                terminal(_response(output=[call_2])),
            ),
            _raising_after(*third) if cut else _async_iter(*third),
        ]
    )

    async def respond(**kwargs: Any) -> Any:
        return next(upstream)

    monkeypatch.setattr(responses_loop_module, "aresponses", respond)
    return responses_tool_loop_stream(
        completion_kwargs={"model": "fake", "input_data": "go"},
        pool=cast(Any, _FakePool(tool_names=["fetch_url"])),
        max_iterations=5,
        rounds=rounds,
    )


async def _recorded_code_sessions(
    monkeypatch: pytest.MonkeyPatch, stream: AsyncIterator[Any], rounds: LoopRounds, *, client_leaves: bool
) -> int:
    """The code sessions the row records, written by the real ``record_usage`` and its maximum."""
    from gateway.api.routes import _pipeline_settlement as settlement_module
    from gateway.api.routes import responses as responses_route

    settlement = _Settlement()
    settlement.install(monkeypatch)
    monkeypatch.setattr(pipeline, "record_usage", settlement_module.record_usage)
    _stub_pricing(monkeypatch, None)

    async def unpriced_tool_calls(*args: Any, **kwargs: Any) -> Any:
        # Pricing tool calls needs the database; the counts are recorded without it.
        raise OSError("no database in this test")

    monkeypatch.setattr(pipeline, "price_tool_calls", unpriced_tool_calls)
    writer = _FakeLogWriter()
    response = build_streaming_response(
        stream=stream,
        report_refusal=lambda _exc: None,
        adapter=responses_route._ADAPTER,
        config=GatewayConfig(stream_missing_usage_policy="estimate"),
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id="k1",
        model="gpt-4o",
        provider="openai",
        provider_type="openai",
        user_id=None,
        rate_limit_info=None,
        reservation=_reservation(),
        prompt_chars=40,
        loop_rounds=rounds,
    )
    if client_leaves:
        await _drain_until_closed(response)
    else:
        await _drain(response)

    (row,) = writer.put_rows
    meters = (row.billing_meters or {}).get("tools", {})
    return int(meters.get("code_execution", {}).get("billed", 0))


@pytest.mark.asyncio
@pytest.mark.parametrize("client_leaves", [False, True])
async def test_an_interrupted_tool_loop_stream_records_only_completed_folded_containers(
    monkeypatch: pytest.MonkeyPatch, client_leaves: bool
) -> None:
    rounds = LoopRounds()
    stream = _tool_loop_with_two_failed_then_one_completed_container(monkeypatch, rounds, cut=True)

    assert await _recorded_code_sessions(monkeypatch, stream, rounds, client_leaves=client_leaves) == 1


@pytest.mark.asyncio
async def test_a_completed_tool_loop_stream_records_every_folded_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rounds = LoopRounds()
    stream = _tool_loop_with_two_failed_then_one_completed_container(monkeypatch, rounds, cut=False)

    assert await _recorded_code_sessions(monkeypatch, stream, rounds, client_leaves=False) == 3


async def _guarded_responses_answer(monkeypatch: pytest.MonkeyPatch, *, refused: bool) -> AsyncIterator[Any]:
    """A completed Responses stream with one provider code session, held back by an output guardrail
    that refuses it or lets it through.
    """
    from fastapi import Response

    from gateway.api.routes import responses as responses_route
    from gateway.api.routes._guardrail_answers import guarded_stream

    async def verdict(guardrails: list[GuardrailConfig], text: str, **_: object) -> GuardrailVerdict:
        return GuardrailVerdict(
            results=[GuardrailResult(profile=g.profile, mode=g.mode, valid=not refused) for g in guardrails]
        )

    monkeypatch.setattr("gateway.api.routes._guardrails.run_input_guardrails", verdict)
    guardrails = RequestGuardrails([GuardrailConfig(profile="mod", mode="block", on=["output"])], response=Response())

    async def upstream() -> AsyncIterator[Any]:
        yield _responses_code_done_event(call_id="ci_1", container_id="cntr_1")
        yield _responses_text_delta_event("an answer")
        yield _responses_completed_event(container_id="cntr_1")

    return guarded_stream(
        upstream(), guardrails, responses_route._ADAPTER.name, responses_route._ADAPTER.extract_stream_usage
    )


async def _recorded_guarded_code_sessions(monkeypatch: pytest.MonkeyPatch, stream: AsyncIterator[Any]) -> int:
    """The code sessions the row records, written by the real ``record_usage``."""
    from gateway.api.routes import _pipeline_settlement as settlement_module
    from gateway.api.routes import responses as responses_route

    settlement = _Settlement()
    settlement.install(monkeypatch)
    monkeypatch.setattr(pipeline, "record_usage", settlement_module.record_usage)
    _stub_pricing(monkeypatch, None)

    async def unpriced_tool_calls(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no database in this test")

    monkeypatch.setattr(pipeline, "price_tool_calls", unpriced_tool_calls)
    writer = _FakeLogWriter()
    response = build_streaming_response(
        stream=stream,
        report_refusal=lambda _exc: None,
        adapter=responses_route._ADAPTER,
        config=GatewayConfig(),
        db=cast(Any, object()),
        log_writer=cast(Any, writer),
        api_key_id="k1",
        model="gpt-4o",
        provider="openai",
        provider_type="openai",
        user_id=None,
        rate_limit_info=None,
        reservation=_reservation(),
        prompt_chars=40,
    )
    await _drain(response)
    (row,) = writer.put_rows
    meters = (row.billing_meters or {}).get("tools", {})
    return int(meters.get("code_execution", {}).get("billed", 0))


@pytest.mark.asyncio
async def test_a_responses_answer_refused_by_an_output_guardrail_records_its_code_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = await _guarded_responses_answer(monkeypatch, refused=True)

    assert await _recorded_guarded_code_sessions(monkeypatch, stream) == 1


@pytest.mark.asyncio
async def test_a_responses_answer_an_output_guardrail_accepts_records_its_code_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = await _guarded_responses_answer(monkeypatch, refused=False)

    assert await _recorded_guarded_code_sessions(monkeypatch, stream) == 1
