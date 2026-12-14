"""Shared request-pipeline core for the chat / messages / responses routes.

The three completion-style endpoints speak different wire formats but run the
same pipeline: authenticate (API key + budget pre-debit),
apply input guardrails, extract gateway-managed tools, dispatch to the provider
(directly or through a tool-loop backend), and settle the budget reservation
when the request finishes. This module owns that pipeline once; each route
supplies a small :class:`FormatAdapter` for the format-specific edges (request
parsing, SSE chunk shape, error envelope, provider call, tool loop).

Settlement invariants owned here:

* ``reserve_budget`` happens in :func:`resolve_request_context`; every downstream success path reconciles via
  :func:`reconcile_reservation` and every failure path refunds via
  :func:`refund_reservation`, including streaming completions, streams that
  end without usage data (``stream_missing_usage_policy``), client
  disconnects, and pre-stream dispatch failures.
* The streaming settlement callbacks (``on_complete`` / ``on_no_usage`` /
  ``on_error`` / ``on_incomplete``) are built in exactly one place,
  :func:`build_streaming_response`, and are wired identically for every format.
* Backend open semantics: sandbox and web_search backends open eagerly so an
  unreachable backend surfaces as an HTTP 502 before the 200 OK header; an
  MCP pool declared alone opens lazily inside the stream generator
  (single-attempt paths), and otherwise eagerly beside the others.
* Every gateway-side rejection that reaches a known user records an error row
  via :func:`log_gateway_rejection`, so refused traffic is visible in the
  activity log and countable by the dashboard's failure count instead of
  vanishing. That function documents which rejections deliberately do not log.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import operator
import time
import uuid
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from functools import partial, reduce
from typing import Any, Generic, Literal, NamedTuple, NoReturn, ParamSpec, Protocol, TypeVar

import httpx
import httpx2
from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import (
    AnyLLMError,
    MissingApiKeyError,
)
from any_llm.providers.anthropic.base import BaseAnthropicProvider
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    CompletionUsage,
)
from fastapi import HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    ToolPorts,
    asks_to_keep_trace_content,
    get_automatic_router,
    get_budget_service,
    get_request_prices,
    get_unavailable_model_reporter,
    routed_trace_content,
    verify_api_key_or_master_key,
)
from gateway.api.key_scopes import may_read_files
from gateway.api.request_id import set_request_id
from gateway.api.routes._attempt_metrics import record_attempt
from gateway.api.routes._attempts import (
    AdmitAttempt,
    CandidateCannotServe,
    DropAdmission,
    PrepareKwargs,
    walk_attempts,
)
from gateway.api.routes._guardrail_answers import finish_result, guarded_stream
from gateway.api.routes._guardrail_targets import RequestTarget
from gateway.api.routes._guardrails import RequestGuardrails, deployment_guardrails_url
from gateway.api.routes._helpers import (
    GUARDRAILS_RESULT_HEADER,
    country_gate_for,
    country_not_supported,
)
from gateway.api.routes._idempotency import (
    IDEMPOTENCY_KEY_IN_FLIGHT_DETAIL,
    IDEMPOTENCY_KEY_REUSED_DETAIL,
    INVALID_IDEMPOTENCY_KEY_DETAIL,
    IdempotencyGuard,
    IdempotentReplay,
)
from gateway.api.routes._policy_model_access import model_access_check, policy_only_error
from gateway.api.routes._sponsorship import (
    clamp_output_cap,
    offered_terms,
    output_tokens_held,
    worst_case_total,
)
from gateway.api.routes._tools import (
    _resolve_sandbox_purpose_hint,
    _resolve_web_search_purpose_hint,
)
from gateway.api.routes._unavailable_files import UnavailableFiles, eligible_for_file_header
from gateway.api.trace_capture import begin_request_trace
from gateway.core.config import (
    ATTEMPT_COUNT_HEADER,
    DEPLOYMENT_PAID_HEADER,
    END_USER_BUDGET_HEADER,
    FALLBACK_HEADER,
    MODEL_HEADER,
    PROVIDER_HEADER,
    REQUEST_ID_HEADER,
    RESPONSE_DURATION_HEADER,
    SERVER_TIMING_HEADER,
    GatewayConfig,
)
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import (
    BUDGET_EXCEEDED,
    COUNTRY_NOT_SUPPORTED,
    INSUFFICIENT_FUNDS,
    INVALID_MODEL,
    PRICING_REQUIRED,
    PROVIDER_NOT_CONFIGURED,
    USER_BLOCKED,
    USER_MISMATCH,
    USER_NOT_FOUND,
    WRONG_MODEL_TYPE,
    ErrorKind,
    RefusalException,
    body_fields_of,
    error_code_of,
    error_headers,
)
from gateway.core.metered_pricing import (
    ChargeLine,
    billable_usage_of,
    priced_per_request,
    quantize_cost,
)
from gateway.core.run_to_completion import run_to_completion
from gateway.core.settings.tools import effective_web_search_max_calls
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import (
    cache_read_tokens_of,
    cache_tokens_in_prompt_of,
    cache_write_1h_tokens_of,
    cache_write_tokens_of,
    provider_latency_ms_of,
    provider_reported_cost_of,
    provider_web_searches_of,
    reasoning_tokens_of,
    service_tier_of,
)
from gateway.exceptions import TenancyError
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.budget_exceptions import (
    EndUserBudgetWithoutEndUserError,
    ProviderSpendCeilingExceededError,
    SpendCeilingExceededError,
)
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.exceptions.inference_exceptions import StoredStateOnManagedCredentialError
from gateway.exceptions.tools_exceptions import (
    CodeExecutionContainerBusyError,
    CodeExecutionDeclarationError,
    CodeExecutionRefusedError,
    ContainerOnManagedCredentialError,
    GatewayToolPricingRequiredError,
    McpConnectionUnavailableError,
    McpServerConfigurationError,
    McpServerDeclarationError,
    McpSignInRequiredError,
    SearchToolMisconfiguredError,
    WebAccessRefusedError,
    WebSearchCredentialRefusedError,
    WebSearchInterceptedError,
    WebSearchOptionRefusedError,
    WebSearchPolicyResolutionFailedError,
    WebToolDeclarationError,
    WebToolExecutorPinnedError,
    WorkspaceMcpServerNotFoundError,
    WorkspaceWebSearchDomainsExcludedError,
)
from gateway.inflight import on_request_finished, track_request
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Histogram
from gateway.metrics import Counter as PrometheusCounter
from gateway.model_labeling import relabel_model
from gateway.models.api_keys import APIKey
from gateway.models.guardrails import GuardrailConfig
from gateway.models.mcp import McpServerConfig
from gateway.models.money import to_usd
from gateway.models.pricing import REPORTED_SOURCE, ModelPricing, SettledSource
from gateway.models.tools import (
    ResolvedCodeExecutionPolicy,
    ResolvedWebSearchConfig,
    WebTool,
)
from gateway.models.usage import StreamCutBy, UsageLog
from gateway.ports.billing_port import (
    FUNDS_CHECK_UNAVAILABLE_DETAIL,
    NO_TOOLS,
    BillingPort,
    InsufficientFundsError,
    InvocationFacts,
    Sponsorship,
    ToolUse,
)
from gateway.ports.code_execution_port import CodeExecutionPort
from gateway.ports.model_provider_port import HostedAccessDeniedError, ModelProviderPort
from gateway.rate_limit import (
    BudgetMinuteLimits,
    RateLimitGrant,
    RateLimitInfo,
    admit_rate_limit_rules,
    check_rate_limit,
    open_rate_limit_grant,
    rate_limit_headers,
)
from gateway.schemas.inference import SettledCost
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE, DroppedCandidateRecord, RoutingPlanRecord
from gateway.services.api_keys import names_end_user, resolve_user_id
from gateway.services.budgets import (
    ZERO,
    BudgetScopeRequest,
    EstimateInputs,
    KeyRefusalHint,
    MissingUsageSettlement,
    PricingLookup,
    ReservationHandle,
    end_user_fields,
    estimate_cost,
    estimate_tokens,
    get_budget_state,
    hold_tool_call,
    increase_reservation,
    reconcile_reservation,
    refund_reservation,
    reserve_budget,
    settle_abandoned_stream,
    settle_cut_stream,
    user_subject,
)
from gateway.services.catalog import ModelLimits, metadata_entry, not_chat_detail, organization_offerings
from gateway.services.code_execution import (
    ContainerLease,
    SandboxContainerRegistry,
    names_provider_container,
)
from gateway.services.files import SandboxFileBridge
from gateway.services.guardrail_catalog import (
    held_arguments,
    reaches_service,
    refused_arguments,
    tenant_arguments,
)
from gateway.services.guardrails import InProcessGuardrail
from gateway.services.inference import (
    BlockedCaller,
    Claimed,
    DeploymentCharge,
    InvalidKey,
    KeyReused,
    Replay,
    StillInFlight,
    UnavailableModelReporter,
    UnidentifiedEndUserError,
    UnknownCaller,
    UpstreamFailure,
    actor_user_id_for,
    admit_deployment_paid,
    billed_model,
    describe_port_error,
    end_user_identifier,
    is_provider_credential_rejection,
    is_provider_cut,
    organization_slot_key,
    provider_failure,
    upstream_exception_shape,
)
from gateway.services.log_writer import LogWriter, RequestOrigin, note_request_origin
from gateway.services.mcp_client import MCPClientPool
from gateway.services.mcp_loop import (
    DEFAULT_MAX_TOOL_ITERATIONS,
    MAX_TOOL_ITERATIONS_CAP,
    AnsweredRounds,
    LoopRounds,
    MaxToolIterationsExceeded,
    RoundGate,
    ToolBackend,
)
from gateway.services.mcp_stateless import failure_class
from gateway.services.model_access import (
    McpAccess,
    key_model_refusal,
    misspelled_model_refusal,
    model_not_allowed_detail,
    organization_key_refusal,
    owned_endpoint_refusal,
    resolve_request_allowlist,
    resolve_request_mcp_access,
    unresolvable_model_detail,
    unresolved_model_refusal,
)
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.policy_store import resolve_effective_policy
from gateway.services.pricing import (
    NO_FACTS,
    ModelSearchRate,
    PriceFacts,
    billed_provider_searches,
    bills_searches_per_request,
    charged_as_reported,
    estimate_settles,
    model_search_rate,
    price_completion,
)
from gateway.services.pricing_service import (
    GATEWAY_TOOL_PRICING_PROVIDER,
    RequestPrices,
    ResolvedPricing,
    find_model_pricing,
    gateway_tool_pricing_key,
    is_estimated_rate,
    is_free_pricing,
    no_pricing_error_detail,
    price_tool_calls,
    pricing_provenance,
    pricing_required_but_missing,
    resolve_model_pricing,
    resolve_tool_rate,
)
from gateway.services.provider_kwargs import (
    MissingCredential,
    ResolvedProvider,
    hosted_lookup,
    provider_key,
    require_declared_credential,
    resolve_provider_selector,
    tinfoil_relay_only_detail,
    with_failover_retries,
    with_request_fields,
)
from gateway.services.providers import (
    CountryGate,
    CountryNotServedError,
    HostedRegionIndex,
    TinfoilOutsideRelayError,
    UnknownHostedUpstreamError,
    dispatch_on_hosted_credential,
    ensure_hosted_country,
    ensure_provider_country,
    hosted_credential_for,
    hosted_models_for,
    owned_endpoint_sdk_client,
    serve_on_hosted_provider,
    unpriced_model_refusal,
)
from gateway.services.routing import (
    AutomaticObservation,
    AutomaticRouter,
    BudgetState,
    CompiledPlan,
    NoEligibleCandidatesError,
    RoutingSignal,
    compile_catalog_plan,
    compile_policy,
    decide_ordering,
    needs_budget_state,
    preferred_region,
    selection_consults_router,
)
from gateway.services.sandbox_backend import (
    CODE_EXECUTION_TOOL_NAME,
    DEFAULT_EXEC_TIMEOUT_S,
    SandboxBackend,
    SandboxNotReachableError,
    SandboxSessionGoneError,
    SandboxUnavailableError,
)
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError
from gateway.services.tenancy.organization_guardrail_runner import handle as guardrail_handle
from gateway.services.tenancy.organization_guardrail_service import (
    ResolvedOrganizationGuardrail,
    resolve_organization_guardrails,
)
from gateway.services.tenancy.workspace_mcp_server_service import WorkspaceMcpServers
from gateway.services.tenancy.workspace_web_search_service import WorkspaceWebSearchPolicies
from gateway.services.tool_usage import (
    MAX_TOOL_NAMES,
    OVERFLOW_TOOL_NAME,
    ToolUsageTally,
)
from gateway.services.tools import (
    BUILTIN_TOOLS,
    CONTAINER_GONE_DETAIL_TEMPLATE,
    NO_WEB_TOOLS,
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    AdmittedCodeExecution,
    AdmittedMcpServers,
    AdmittedWebTools,
    CandidateTools,
    CombinedToolBackend,
    DeclaredCodeExecution,
    DeclaredWebTools,
    Dialect,
    McpConnectionService,
    McpSignInBackend,
    McpSignInNeeded,
    McpSignInReason,
    PricedTool,
    ProviderToolDeclaration,
    ToolUseBudget,
    WebClaims,
    WebFetchBackend,
    WebSearchBackend,
    WebToolCallCap,
    WorkspaceCodeExecutionPolicies,
    WorkspaceWebExecutors,
    admit_mcp_servers,
    admit_web_access,
    admitted_tools,
    build_web_search_backends,
    decide_candidate_tools,
    declare_code_execution,
    declares_code_execution,
    declares_provider_mcp,
    extract_web_tools,
    mcp_server_contacts,
    native_rendering,
    read_web_declarations,
    read_web_fetch_max_uses,
    read_web_search_max_uses,
    refuse_shadowed_builtin_tools,
    screened_backend,
    tools_to_price,
    unfunded_tool_detail,
    unpriced_tool_detail,
    validate_web_declarations,
)
from gateway.services.traces import (
    ContextWeights,
    NativeToolCapture,
    RequestClient,
    RequestTrace,
    SessionRef,
    TurnFacts,
    context_of,
    is_subagent,
    read_turn_content,
    resolve_session,
)
from gateway.services.upstream_redaction import stored_error_message
from gateway.services.web_retrieval_policy import DomainPolicy
from gateway.services.workspace_scope import (
    organization_for_workspace_id,
    resolve_workspace_id,
    workspace_for_key_id,
)
from gateway.streaming import (
    IncompleteStreamError,
    StreamFormat,
    TerminalPrefix,
    close_stream_quietly,
    cut_round_of,
    hold_for_first_chunk,
    merge_stream_usage,
    streaming_generator,
    summed_stream_usage,
)
from gateway.types.attempt import Attempt
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import NormalizationTarget
from gateway.types.provider_account import ResolvedCredential
from gateway.types.provider_file import ProviderFile
from gateway.types.session_principal import SessionPrincipal
from gateway.types.tool_charges import InstanceRateKey, LabelCalls, RateKey, describe_rate_key

ResultT = TypeVar("ResultT")
ChunkT = TypeVar("ChunkT")
_P = ParamSpec("_P")

TOKENS = PrometheusCounter(
    "gateway_tokens",
    "Total number of tokens processed",
    ["provider", "model", "type"],
    registry=REGISTRY,
)

REQUEST_COST_DOLLARS = Histogram(
    "gateway_request_cost_dollars",
    "Request cost in USD",
    ["provider", "model"],
    registry=REGISTRY,
)

INLINE_COST_SETTLEMENTS = PrometheusCounter(
    "gateway_inline_cost_settlements",
    "Inline cost settlement outcomes on the inference response path",
    ["outcome"],
    registry=REGISTRY,
)


def record_tokens(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> None:
    """Record token usage metrics."""
    if prompt_tokens:
        TOKENS.labels(provider=provider, model=model, type="input").inc(prompt_tokens)
    if completion_tokens:
        TOKENS.labels(provider=provider, model=model, type="output").inc(completion_tokens)


def record_cost(provider: str, model: str, cost: float) -> None:
    """Record request cost."""
    REQUEST_COST_DOLLARS.labels(provider=provider, model=model).observe(cost)


def record_inline_cost_settlement(outcome: str) -> None:
    """Record an attached, unattached, or timed-out inline settlement."""
    INLINE_COST_SETTLEMENTS.labels(outcome=outcome).inc()


# ---------------------------------------------------------------------------
# Shared wire-level detail strings. These are client-visible API contract
# values; do not edit them without a deprecation plan.
# ---------------------------------------------------------------------------
API_KEY_VALIDATION_FAILED_DETAIL = "API key validation failed"
API_KEY_NO_USER_DETAIL = "API key has no associated user"
NO_UPSTREAM_USER_DETAIL = (
    "This request has no workspace and user, so Otari cannot send the provider the end-user identifier it requires"
)


ORGANIZATION_GUARDRAILS_UNRESOLVABLE_DETAIL = "Organization guardrails could not be resolved for this request"
ORGANIZATION_GUARDRAIL_CREDENTIAL_UNREADABLE_DETAIL = (
    "A configured organization guardrail's credential could not be read"
)
# The bound ``ModelProviderPort`` adapter answered with an upstream any-llm has
# no implementation for, so there is nothing to dispatch against. Deliberately
# says nothing about hosted inference or about which adapter answered: that is a
# defect in this build, not something a caller can act on.
HOSTED_CREDENTIAL_UNUSABLE_DETAIL = "No upstream provider is available to serve this model"
SANDBOX_UNREACHABLE_DETAIL = (
    "code_execution sandbox unreachable. Check the sandbox URL in the dashboard's "
    "Tools settings, or OTARI_SANDBOX_URL, and that the container is running."
)
SANDBOX_UNAVAILABLE_DETAIL = "code_execution sandbox temporarily unavailable. Retry later."


def _model_as_named(provider: Any, model: str, display_model: str | None) -> str:
    """The model as a caller names it: the alias it sent, else its ``provider:model`` selector."""
    if display_model is not None:
        return display_model
    return f"{provider_key(provider)}:{model}" if provider else model


def answered_rounds_usage(adapter: FormatAdapter[Any, Any], exc: BaseException | None) -> CompletionUsage | None:
    """What the rounds a failed tool loop had answered owe, or None when it failed before one was.

    The provider billed those rounds, so the failure row bills them too, as a
    stream that dies after reporting usage still owes for it.
    """
    return rounds_usage(adapter, AnsweredRounds.of(exc))


def rounds_usage(adapter: FormatAdapter[Any, Any], answered: AnsweredRounds | None) -> CompletionUsage | None:
    """What ``answered`` rounds owe, as their last round reports the usage of them all."""
    if answered is None:
        return None
    if answered.result is not None:
        return adapter.extract_usage(answered.result)
    reported = (adapter.extract_stream_usage(event) for event in reversed(answered.events))
    return next((usage for usage in reported if usage is not None), None)


def with_provider_failure(error: HTTPException, exc: BaseException, provider: str | None) -> HTTPException:
    """Add :func:`provider_failure`'s headers to the 5xx ``exc`` ended a request with.

    Stamps ``error`` in place and returns it, so it can wrap a raise. A refusal
    of the gateway's own, or a 4xx, is left as it is.
    """
    failure = provider_failure(exc, provider)
    if failure is None or error.status_code < status.HTTP_500_INTERNAL_SERVER_ERROR:
        return error
    error.headers = {**(error.headers or {}), **failure.as_headers()}
    return error


class FormatAdapter(Protocol, Generic[ResultT, ChunkT]):
    """Per-format edges of the shared pipeline.

    One instance per wire format (chat / messages / responses) lives in the
    corresponding route module. Methods must resolve provider-call and
    tool-loop functions as module globals of the route module at call time so
    tests can monkeypatch them there.
    """

    name: Dialect
    endpoint: str
    stream_format: StreamFormat

    def stream_completion(self) -> Callable[[Any], bool] | None:
        """Says, for one stream, whether it is complete after each chunk, or None where a stream may end anywhere.

        Called once per stream. A stream that ends incomplete is failed with an SSE
        error rather than closed as a success.
        """
        ...

    def error(
        self,
        status_code: int,
        message: str,
        kind: ErrorKind = ErrorKind.API,
        headers: dict[str, str] | None = None,
    ) -> HTTPException:
        """Build the format's wire error for ``status_code`` / ``message``."""
        ...

    def provider_error(self, exc: BaseException, model: str | None = None) -> HTTPException:
        """Map a single-attempt upstream failure to the format's wire error.

        ``model`` is the name the caller knows the failed model by, for a detail that names it.
        """
        ...

    def stream_error_payload(self, exc: BaseException, provider: str | None = None) -> str:
        """Render the SSE error event for a failure after the stream committed.

        ``provider`` is the provider the stream came from, for a format whose
        event carries :func:`provider_failure`'s fields.

        The status line is already on the wire by then, so this event is the only
        place the caller learns what kind of failure ended the stream.
        """
        ...

    def format_chunk(self, chunk: ChunkT) -> str: ...

    def extract_stream_usage(self, chunk: ChunkT) -> CompletionUsage | None: ...

    def extract_usage(self, result: ResultT) -> CompletionUsage | None: ...

    def attach_cost(self, value: ResultT | ChunkT, settlement: SettledCost) -> bool:
        """Attach settlement to an existing usage carrier; return whether one existed."""
        ...

    def is_stream_cost_carrier(self, chunk: ChunkT) -> bool:
        """Whether this chunk is the terminal usage object that should carry cost."""
        ...

    # When True (chat, responses) a successful non-streaming call without
    # provider usage data still writes a usage-log row; messages skips the row.
    log_success_without_usage: bool

    async def call_provider(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> ResultT: ...

    async def open_provider_stream(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> AsyncIterator[ChunkT]: ...

    def prepare_stream_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Normalize per-call kwargs for a streaming dispatch (e.g. force
        ``stream=True`` or inject ``stream_options``)."""
        ...

    async def run_tool_loop(
        self,
        kwargs: dict[str, Any],
        pool: ToolBackend,
        max_iterations: int,
        on_first_response: Callable[[], None] | None = None,
        *,
        native_tools: frozenset[str] = frozenset(),
        use_budget: ToolUseBudget | None = None,
        round_gate: RoundGate | None = None,
        native_capture: NativeToolCapture | None = None,
    ) -> ResultT: ...

    def open_tool_loop_stream(
        self,
        kwargs: dict[str, Any],
        pool: ToolBackend,
        max_iterations: int,
        *,
        native_tools: frozenset[str] = frozenset(),
        use_budget: ToolUseBudget | None = None,
        round_gate: RoundGate | None = None,
        rounds: LoopRounds | None = None,
        on_first_response: Callable[[], None] | None = None,
        native_capture: NativeToolCapture | None = None,
    ) -> AsyncIterator[ChunkT]: ...

    def inject_hints(
        self,
        kwargs: dict[str, Any],
        hints: list[tuple[str, str]],
        *,
        header: str | None,
    ) -> dict[str, Any]:
        """Prepend tool purpose hints to the format's system/instructions slot."""
        ...

    def local_attempt_kwargs(
        self,
        attempt: Attempt,
        base_request_fields: dict[str, Any],
    ) -> dict[str, Any]:
        """Build call kwargs for a locally resolved attempt.

        It exists as a hook rather than being done in the walker because the shape is format-specific:
        the responses format passes ``provider`` and ``model`` as separate keywords
        and rebuilds its Codex extra-body per provider, which has to happen for the
        candidate being tried and not for the one that failed.
        """
        ...


_DOMAIN_ERROR_KINDS = {
    status.HTTP_403_FORBIDDEN: ErrorKind.PERMISSION,
    status.HTTP_404_NOT_FOUND: ErrorKind.NOT_FOUND,
}


def domain_error(adapter: FormatAdapter[Any, Any], exc: TenancyError) -> HTTPException:
    """``exc`` in the error envelope of ``adapter``'s dialect.

    A 4xx message is written for the caller and is sent as it is.
    A 5xx message describes the deployment, so it goes to the log instead.
    """
    if exc.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
        logger.error("Request failed: %s", exc.message)
        return adapter.error(exc.status_code, "Internal server error", ErrorKind.API)
    headers = error_headers(exc.error_code) if exc.error_code is not None else {}
    if isinstance(exc, KeyScopeMissingError):
        headers = {**headers, **exc.challenge}
    return adapter.error(
        exc.status_code,
        exc.message,
        _DOMAIN_ERROR_KINDS.get(exc.status_code, ErrorKind.INVALID_REQUEST),
        headers=headers or None,
    )


def _country_refusal(adapter: FormatAdapter[Any, Any], detail: str) -> HTTPException:
    """The 403 for a request whose country the provider that would serve it does not serve."""
    return adapter.error(
        status.HTTP_403_FORBIDDEN, detail, ErrorKind.PERMISSION, headers=error_headers(COUNTRY_NOT_SUPPORTED)
    )


# ---------------------------------------------------------------------------
# Request context (auth, budget reservation)
# ---------------------------------------------------------------------------


class RequestContext:
    """Everything the preamble resolved for one request."""

    def __init__(
        self,
        *,
        config: GatewayConfig,
        db: AsyncSession,
        uow: UnitOfWork,
        log_writer: LogWriter,
        unavailable_model_reporter: UnavailableModelReporter,
        api_key_id: str | None,
        user_id: str | None,
        rate_limit_info: RateLimitInfo | None,
        reservation: ReservationHandle | None,
        started_at: float,
        workspace_id: uuid.UUID,
        resolved_provider: ResolvedProvider | None = None,
        plan: CompiledPlan | None = None,
        estimate_inputs: EstimateInputs | None = None,
        prices: RequestPrices | None = None,
        price_facts: PriceFacts = NO_FACTS,
        request_group_id: str | None = None,
        organization_id: uuid.UUID | None = None,
        code_execution_policy: ResolvedCodeExecutionPolicy | None = None,
        code_execution_policy_loaded: bool = False,
        request_id: str | None = None,
        rate_limit_grant: RateLimitGrant | None = None,
        end_user_budget_id: str | None = None,
        tags: dict[str, str] | None = None,
        upstream_user: str | None = None,
        trace: RequestTrace | None = None,
        source_label: str | None = None,
        country_gate: CountryGate | None = None,
        api_key: APIKey | None = None,
        session: bool = False,
        requested_model: str | None = None,
        sponsorship: Sponsorship | None = None,
        allows_model: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config
        self.allows_model = allows_model
        # The model name as the caller sent it, before an alias or a policy resolved it.
        self.requested_model = requested_model
        # The terms the billing port offered and the request was rebound onto, with the model forced
        # in place of ``requested_model``; ``None`` for every request served as the caller sent it.
        self.sponsorship = sponsorship
        # Whether the port's claim on those terms has been taken, which is once per request.
        self.sponsorship_claimed = False
        # The port that took the claim, which a failure hands it back to.
        self.sponsorship_billing: BillingPort | None = None
        # Whether that has been done, so it is done once.
        self.sponsorship_released = False
        # The key that authenticated the request; ``None`` for the master key and a session principal.
        self.api_key = api_key
        # Whether a dashboard session (the Playground) made the request, which MCP access binds as its user.
        self.session = session
        # The request's trace while it is served; None where nothing records one.
        self.trace = trace
        # Sent to the client as ``Otari-Request-ID``.
        self.request_id = request_id
        self.db = db
        # The Unit of Work the route resolved, over the session the route holds.
        self.uow = uow
        self.log_writer = log_writer
        self.unavailable_model_reporter = unavailable_model_reporter
        self.api_key_id = api_key_id
        # The organization whose rate overrides price this request, resolved once
        # in the preamble rather than at each pricing lookup. Resolving per lookup
        # would be cheap for a keyed request (both hops memoize on immutable
        # columns) and not for a master-key one, whose workspace comes from
        # ``default_workspace_id``, which is deliberately never memoized and is
        # two indexed reads every time. A fallover repricing each candidate would
        # pay that per candidate.
        self.organization_id = organization_id
        self.user_id = user_id
        # The end-user identifier each provider call carries.
        self.upstream_user = upstream_user
        # The country the request comes from, which a hosted provider's own list is checked against.
        self.country_gate = country_gate
        # The caller's request tags, written onto every usage row the request
        # writes once this context exists.
        self.tags = tags
        # The trace id of the request's session, written onto its usage rows as
        # ``source_label`` so usage groups by the sessions the Sessions page lists.
        self.source_label = source_label
        # The workspace this request bills to, resolved once in the preamble (`resolve_workspace_id`) and
        # reused here for the rare fallback resolve in `resolve_dispatch_provider`,
        # so a request whose gate-check selector was unparseable still gets
        # organization-scoped provider keys on its real dispatch attempt.
        self.workspace_id = workspace_id
        self.rate_limit_info = rate_limit_info
        # What the ``rate_limits`` rules hold for this request, settled where its reservation is.
        self.rate_limit_grant = rate_limit_grant
        self.reservation = reservation
        # USD already written onto a failure row: the gateway-run tool calls and the
        # tool-loop rounds a provider answered. A request whose plan is
        # exhausted still owes for the searches and rounds it ran, and
        # ``log_exhausted_plan`` writes that onto the row without settling. Recording
        # it here lets the single release site reconcile it instead of refunding,
        # which is what keeps ``users.spend`` matching the row: ``refund_reservation``
        # releases the hold *without* writing spend.
        self.tool_charge: Decimal = Decimal(0)
        # Those rounds' tokens, for the token ceiling and the per-minute token limit.
        self.tool_charge_tokens = 0
        # USD the reservation grew by to hold gateway-run tool calls before they ran.
        # A fallover's top-up holds it on top of the next candidate's estimate, since
        # those calls are billed whichever attempt wins.
        self.tool_hold: Decimal = Decimal(0)
        # Set once a deployment-paid request passes its funding gate, and ``None``
        # on every other request: settlement charges the organization through it.
        self.deployment_charge: DeploymentCharge | None = None
        # Set once a request admitted to run a gateway tool on the deployment's
        # account passes the same gate, whoever pays for its model call:
        # settlement charges those calls through it when ``deployment_charge`` is unset.
        self.tool_funding: DeploymentCharge | None = None
        # Whether the provider ``resolve_dispatch_provider`` returned is served on
        # a credential the deployment owns. A walk's candidates carry their own.
        self.deployment_paid = False
        # Monotonic clock reading taken at the very start of the handler
        # preamble; used to compute the usage log's latency_ms at settlement.
        self.started_at = started_at
        # Monotonic clock reading taken as the first provider attempt is sent,
        # which splits ``Server-Timing`` into the gateway's time and the provider's.
        self.dispatched_at: float | None = None
        # The instance, model, funding and implementation of the candidate the request was last sent to,
        # which a tool loop's later rounds are priced at.
        self.serving: tuple[str, str, bool, str] | None = None
        # The implementation ``resolve_dispatch_provider`` served the request on, which a hosted alternate
        # region's instance name is not.
        self.served_provider_type: str | None = None
        # The request's fields beyond its schema's, forwarded only to a provider
        # instance whose ``request_fields`` lists them (``with_request_fields``).
        self.request_extras: dict[str, Any] = {}
        # The provider selector resolved once for the
        # pricing/budget gate in `resolve_request_context`. Route handlers
        # reuse this for dispatch instead of calling `resolve_provider_selector`
        # a second time, which would redo the provider-kwargs build (and, for
        # Vertex AI instances, re-parse the service-account credentials from
        # disk and reconstruct the RSA-backed `Credentials` object) for no
        # reason. `None` in the rare case the selector couldn't be parsed for the gate
        # check; callers fall back to `resolve_provider_selector` themselves
        # in that case, same as before this field existed.
        self.resolved_provider = resolved_provider
        # Serves a multi-candidate plan's candidate on the deployment's own
        # credential where nothing declared serves it; set in ``_prepare_for_dispatch``.
        self.credential_candidate: Callable[[Attempt], Awaitable[Attempt]] | None = None
        # The port that served the request, kept so a sponsored claim prices every candidate as it will be served.
        self.model_provider: ModelProviderPort | None = None
        # The workspace's code-execution policy, read in the
        # preamble when the request declares code execution on a deployment with
        # a sandbox, so the staging decision and admission read one row once.
        # ``loaded`` tells "no row" apart from "not consulted".
        self.code_execution_policy = code_execution_policy
        self.code_execution_policy_loaded = code_execution_policy_loaded
        # The compiled routing plan when `model` named a policy.
        # `None` for a plain model or an alias, which is what keeps the
        # single-candidate path byte-identical to what it was. The head attempt is
        # what the pricing gate and the reservation above were keyed on, so
        # settlement stays keyed on whichever attempt actually serves.
        self.plan = plan
        # What the reservation estimate was computed from, kept so
        # a fallover to a differently priced candidate can reprice and top up the
        # hold rather than serving a pricier model against a cheaper model's
        # reservation. `None` when nothing was reserved.
        self.estimate_inputs = estimate_inputs
        # What the request says about itself that a price's rules ask: the tier
        # it asks for. Settlement takes the tier the provider reports instead.
        self.price_facts = price_facts
        # The rates this request resolved, shared by admission, any top-up and
        # settlement so each model is priced once. `None` when nothing was priced.
        self.prices = prices
        # Ties this request's usage rows together. A routed request can write more
        # than one (the attempt that served, plus one per absorbed failure), and
        # without a shared id they would be unrelated rows in the activity log.
        # Equal to `request_id` when routed; `None` for an unrouted request, whose
        # rows take `request_id` directly because no attribution carries it.
        self.request_group_id = request_group_id
        # The budget of the end user a service key named, which a streamed
        # response has to carry itself (see ``build_streaming_response``).
        self.end_user_budget_id = end_user_budget_id

    @property
    def selector(self) -> str:
        """The model selector the request is served under: the forced one on sponsored terms, else the caller's."""
        terms = _terms_of(self)
        if terms is not None:
            return terms.model
        assert self.requested_model is not None
        return self.requested_model


def _guardrail_headers(response: Response | None) -> dict[str, str]:
    """``Otari-Guardrails`` as the input guardrails wrote it on the route's injected ``Response``.

    A streamed answer is a ``StreamingResponse`` the route builds itself, which does not
    take headers from the injected one, so the verdict has to be carried across by hand.
    """
    value = response.headers.get(GUARDRAILS_RESULT_HEADER) if response is not None else None
    return {GUARDRAILS_RESULT_HEADER: value} if value else {}


def _end_user_headers(ctx: RequestContext) -> dict[str, str]:
    """``Otari-End-User-Budget`` for a request that billed an end user on a budget."""
    return {END_USER_BUDGET_HEADER: ctx.end_user_budget_id} if ctx.end_user_budget_id else {}


def _served_by_headers(
    ctx: RequestContext, provider: Any, model: str, chosen: Attempt | None, sent: int
) -> dict[str, str]:
    """The headers naming the instance and model that served a request and how it was reached.

    ``sent`` counts the candidates the request was sent to, so a candidate the walk
    skipped without calling (a model a rate limit had no room on) is not in it, while
    it still makes the one that served a fallback. The duration runs from the handler
    preamble to now: the provider's answer for a non-streamed request, the stream's
    opening for a streamed one.
    """
    fell_back = chosen is not None and ctx.plan is not None and ctx.plan.is_fallback(chosen)
    deployment_paid = chosen.deployment_paid if chosen is not None else ctx.deployment_paid
    headers = {PROVIDER_HEADER: provider_key(provider)}
    # A plain request's model is the caller's own string, and one a provider accepted
    # but a header cannot carry would fail the response after the provider answered.
    if model.isascii() and model.isprintable():
        headers[MODEL_HEADER] = model
    # One reading, so ``Server-Timing``'s ``total`` and the duration header end together.
    now = time.monotonic()
    return (
        headers
        | {
            ATTEMPT_COUNT_HEADER: str(sent),
            FALLBACK_HEADER: "true" if fell_back else "false",
            DEPLOYMENT_PAID_HEADER: "true" if deployment_paid else "false",
            RESPONSE_DURATION_HEADER: str(round((now - ctx.started_at) * 1000)),
        }
        | _server_timing(ctx, now)
    )


def _mark_dispatched(
    ctx: RequestContext, instance: str, model: str, *, deployment_paid: bool, provider_type: str | None = None
) -> None:
    """Note the candidate the request is going to, and the implementation serving it.

    A plan candidate names its own implementation. The single-attempt path was served by
    ``resolve_dispatch_provider``, which recorded the one it resolved to, since a hosted alternate region's
    instance name is not the implementation models.dev lists the model under.
    """
    ctx.serving = (
        instance,
        model,
        deployment_paid,
        provider_type or ctx.served_provider_type or ctx.config.provider_instance_type(instance),
    )


def _on_dispatch(ctx: RequestContext) -> Callable[[], None]:
    """A hook the dispatch helpers call right before a provider call, noting when the first one went out."""

    def note() -> None:
        if ctx.dispatched_at is None:
            ctx.dispatched_at = time.monotonic()

    return note


def _server_timing(ctx: RequestContext, now: float) -> dict[str, str]:
    """``Server-Timing`` splitting the response's duration into the gateway's time and the provider's.

    ``otari`` runs from the handler preamble to the first provider call: the
    budget hold, routing, rate limits, opening tool backends and preparing the call. ``upstream`` runs
    from there to the provider's answer, or for a stream to its first chunk
    within the first-chunk hold, fallbacks and in-loop gateway tools included. A
    tool-loop stream is not held, so for one it ends when the stream opens. ``total``
    is ``Otari-Response-Duration-Ms``. Empty when no attempt was timed.
    """
    if ctx.dispatched_at is None:
        return {}
    metrics = (
        ("otari", ctx.dispatched_at - ctx.started_at, "Otari before the provider"),
        ("upstream", now - ctx.dispatched_at, "Provider until its answer or first chunk"),
        ("total", now - ctx.started_at, "Otari and the provider"),
    )
    return {
        SERVER_TIMING_HEADER: ", ".join(
            f'{name};dur={max(seconds, 0) * 1000:.1f};desc="{desc}"' for name, seconds, desc in metrics
        )
    }


def _session_anchor(model: str, session: SessionRef | None, signal: RoutingSignal) -> str:
    """What keeps a conversation on one provider: its session, else its cache key, else its opening messages.

    The session is the one traces resolve, so a harness's own session header counts as well as
    ``Otari-Conversation-Id``. Each is scoped to the requested model, which keeps a subagent on
    another model from taking or dropping the binding.
    """
    if session is not None:
        anchor = f"session:{session.source}:{session.key}"
    elif signal.prompt_cache_key:
        anchor = f"prompt_cache_key:{signal.prompt_cache_key}"
    elif signal.opening:
        anchor = f"opening:{signal.opening}"
    else:
        return ""
    return json.dumps([model, anchor])


def scope_prompt_cache_key(
    request_fields: dict[str, Any], ctx: RequestContext, *, field: str = "prompt_cache_key"
) -> dict[str, Any]:
    """Bind a caller-supplied prompt cache key, held in ``field``, to its authenticated scope.

    Provider prompt caches can be shared by every tenant using one upstream
    account. Including the resolved identity in the routing key prevents two
    callers from deliberately choosing the same provider cache namespace and
    using cached-token counts as an exact-prefix oracle.
    """
    caller_key = request_fields.get(field)
    if not isinstance(caller_key, str):
        return request_fields

    if not ctx.user_id:
        # Never forward an unscoped caller-controlled key. Provider-side
        # automatic caching still works without the routing hint.
        request_fields.pop(field, None)
        return request_fields

    payload = json.dumps(
        ["otari-prompt-cache-v1", "user", ctx.user_id, caller_key],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    request_fields[field] = hashlib.sha256(payload.encode()).hexdigest()
    return request_fields


def _end_user(
    adapter: FormatAdapter[Any, Any],
    config: GatewayConfig,
    workspace_id: str | None,
    tag: str | None,
    user_id: str | None,
    *,
    session: bool = False,
) -> str:
    try:
        return end_user_identifier(
            key=config.provider_user_identifier_key,
            workspace_id=workspace_id,
            tag=tag,
            user_id=user_id,
            session=session,
        )
    except UnidentifiedEndUserError as exc:
        raise adapter.error(502, NO_UPSTREAM_USER_DETAIL, ErrorKind.API) from exc


def _raise_for_unresolvable_model(model_selector: str, exc: Exception, *, detail: str | None = None) -> NoReturn:
    """Convert a selector-parse failure into an HTTP 400 with a helpful detail.

    resolve_provider_selector raises ValueError for an unparseable
    selector (no provider: prefix) and AnyLLMError for an unknown
    provider.  Both are client input errors; surfacing them as a bare 500 is
    confusing. ``detail`` replaces the general one where the caller has a
    more specific reason.
    """
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=detail or unresolvable_model_detail(model_selector),
        headers=error_headers(INVALID_MODEL),
    ) from exc


async def resolve_dispatch_provider(
    ctx: RequestContext,
    config: GatewayConfig,
    model_selector: str,
    *,
    adapter: FormatAdapter[Any, Any],
    model_provider: ModelProviderPort,
    billing: BillingPort,
    defer_sponsorship_claim: bool = False,
) -> ResolvedProvider:
    """Get the ``ResolvedProvider`` for dispatch, reusing the one computed for
    the pricing/budget gate (``ctx.resolved_provider``) instead of resolving
    the selector a second time. Route handlers should call this rather than ``resolve_provider_selector`` directly.

    Falls back to a fresh ``resolve_provider_selector`` call only when
    ``ctx.resolved_provider`` is ``None``. The request preamble refuses a
    selector it cannot resolve before dispatch, so this is a guard for a
    context built without one rather than a path a request normally takes.

    Whichever of the two produced it, the result then passes through
    :func:`_serve_from_hosted_credential`, which is where ``model_provider`` is
    asked to serve a candidate no stored credential could. That is the last rung
    and never displaces an earlier one; see that function. The caller's own
    endpoint skips it, holding its credential already, and is given the one HTTP
    client allowed to dial it.

    A candidate the port served is deployment-paid, and is admitted only past
    :func:`_admit_or_refuse`. ``billing`` must be resolved on
    ``ctx.db``, because the charge it arms joins that session's settlement.

    A request on sponsored terms claims them here, which is the last gate for
    a route that refuses nothing after it. A route that refuses more after this
    (the Responses route checks its provider and guardrails) passes
    ``defer_sponsorship_claim`` and takes the claim itself with
    :func:`claim_deferred_sponsorship` once those have passed.
    """
    if ctx.resolved_provider is not None:
        return await _prepare_for_dispatch(
            ctx,
            ctx.resolved_provider,
            model_selector,
            adapter=adapter,
            port=model_provider,
            billing=billing,
            defer_sponsorship_claim=defer_sponsorship_claim,
        )
    try:
        resolved = resolve_provider_selector(
            config, model_selector, ctx.user_id, workspace_id=ctx.workspace_id, owned_endpoints=True
        )
    except (ValueError, AnyLLMError) as exc:
        # A reservation is already held for this selector, so it is released before the rejection is recorded.
        await release_reservation(ctx)
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=model_selector,
            requested_model=ctx.requested_model,
            provider=None,
            endpoint=adapter.endpoint,
            detail=unresolvable_model_detail(model_selector),
            status_code=status.HTTP_400_BAD_REQUEST,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
            safety_identifier=ctx.upstream_user,
        )
        _raise_for_unresolvable_model(model_selector, exc)
    return await _prepare_for_dispatch(
        ctx,
        resolved,
        model_selector,
        adapter=adapter,
        port=model_provider,
        billing=billing,
        defer_sponsorship_claim=defer_sponsorship_claim,
    )


async def _prepare_for_dispatch(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    model_selector: str,
    *,
    adapter: FormatAdapter[Any, Any],
    port: ModelProviderPort,
    billing: BillingPort,
    defer_sponsorship_claim: bool = False,
) -> ResolvedProvider:
    """Prepare credentials and enforce admission, or pin the network client for an owned endpoint."""
    ctx.model_provider = port
    if _walks_candidates(ctx):
        ctx.credential_candidate = _hosted_candidate(ctx, port=port, billing=billing)
    if resolved.owned_endpoint is not None:
        # The client re-checks and pins the endpoint's address on every request
        # and follows no redirect; see ``services/providers``.
        client_args = {"http_client": owned_endpoint_sdk_client(resolved.provider)}
        return replace(resolved, kwargs={**resolved.kwargs, "client_args": client_args})
    served = await _serve_from_hosted_credential(ctx, resolved, model_selector, adapter=adapter, port=port)
    if ctx.allows_model is not None and not ctx.allows_model(f"{served.instance}:{served.model}"):
        await release_reservation(ctx)
        denied = policy_only_error()
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=served.model,
            requested_model=ctx.requested_model,
            provider=served.instance,
            endpoint=adapter.endpoint,
            detail=str(denied.detail),
            status_code=denied.status_code,
            error_code=error_code_of(denied.headers),
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
            safety_identifier=ctx.upstream_user,
        )
        raise adapter.error(
            denied.status_code, str(denied.detail), ErrorKind.PERMISSION, headers=dict(denied.headers or {})
        )
    ctx.served_provider_type = served.provider.value
    ctx.deployment_paid = served.deployment_paid
    if served.deployment_paid:
        await _hold_at_deployment_paid_rate(ctx, served, adapter=adapter)
    await _admit_or_refuse(
        ctx, served, adapter=adapter, billing=billing, defer_sponsorship_claim=defer_sponsorship_claim
    )
    return served


def hosted_model_not_offered_detail(selector: str) -> str:
    """Why a model a hosted provider serves the organization, with the model not switched on, is refused."""
    return f"Model '{selector}' is not offered on this deployment."


async def _refuse_if_hosted_model_switched_off(
    ctx: RequestContext, resolved: ResolvedProvider, *, adapter: FormatAdapter[Any, Any], port: ModelProviderPort
) -> None:
    """Refuse a model the port declined although it serves the organization the provider.

    That is a model the operator switched off or never put on the provider's
    roster, and what dispatch would say instead names the provider's
    environment variable, which no caller can set and which would not serve
    the model either. A provider the port does not
    serve the organization at all, restricted to another one included, keeps
    the ordinary missing-credential answer, so nothing here says whether such a
    provider exists.
    """
    try:
        served = await hosted_models_for(port, organization_id=ctx.organization_id)
    except Exception:
        # Best effort: the request then fails as it would have without this check.
        logger.warning("Could not list hosted models for %s:%s", resolved.instance, resolved.model)
        return
    if resolved.instance not in served:
        return
    detail = hosted_model_not_offered_detail(resolved.alias or f"{resolved.instance}:{resolved.model}")
    await release_reservation(ctx)
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=resolved.model,
        requested_model=ctx.requested_model,
        provider=resolved.instance,
        endpoint=adapter.endpoint,
        detail=detail,
        status_code=status.HTTP_424_FAILED_DEPENDENCY,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
        safety_identifier=ctx.upstream_user,
    )
    raise adapter.error(
        status.HTTP_424_FAILED_DEPENDENCY,
        detail,
        ErrorKind.API,
        headers=error_headers(PROVIDER_NOT_CONFIGURED),
    )


async def _refuse_if_model_unknown(
    ctx: RequestContext, resolved: ResolvedProvider, model_selector: str, *, adapter: FormatAdapter[Any, Any]
) -> None:
    """Refuse a model of a vendor in the caller's catalog that neither the catalog nor models.dev knows.

    That is most often a misspelled catalog id (``openai/gpt-oss-12``), which
    would otherwise be told its provider is not configured. The refusal names
    the nearest catalog ids. A known model keeps the provider's own answer, as
    do an alias, whose target stays hidden, and a prefix the catalog has
    nothing under, such as an undeclared local provider. Called after
    :func:`_refuse_if_hosted_model_switched_off`, so a hosted provider's own
    roster keeps answering for its models.
    """
    if resolved.alias is not None:
        return
    refusal = misspelled_model_refusal(
        ctx.organization_id,
        instance=resolved.instance,
        provider=resolved.provider.value,
        model=resolved.model,
        selector=model_selector,
    )
    if refusal is None:
        return
    await release_reservation(ctx)
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=resolved.model,
        requested_model=ctx.requested_model,
        provider=resolved.instance,
        endpoint=adapter.endpoint,
        detail=refusal.detail,
        status_code=refusal.status_code,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
        safety_identifier=ctx.upstream_user,
    )
    raise adapter.error(
        refusal.status_code,
        refusal.detail,
        ErrorKind.from_status(refusal.status_code),
        headers=error_headers(refusal.code),
    )


async def _hold_at_deployment_paid_rate(
    ctx: RequestContext, served: ResolvedProvider, *, adapter: FormatAdapter[Any, Any]
) -> None:
    """Grow the hold to the rate a request on the deployment's credential settles at, else refuse it.

    Admission priced the selector before the credential was known, so an
    override the organization wrote itself may have priced it. Settlement
    ignores such an override for a deployment-paid request, and a zero one
    takes no hold at all, which would let the request past the budget gate and
    ``require_pricing`` alike.
    """
    try:
        await _grow_reservation(
            ctx,
            served.instance,
            served.model,
            deployment_paid=True,
            refused_detail=None,
            provider_type=served.provider.value,
        )
    except HTTPException as exc:
        detail = str(exc.detail)
        await release_reservation(ctx)
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=served.model,
            requested_model=ctx.requested_model,
            provider=served.instance,
            endpoint=adapter.endpoint,
            detail=detail,
            status_code=exc.status_code,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
            safety_identifier=ctx.upstream_user,
        )
        kind = (
            ErrorKind.INVALID_REQUEST
            if exc.status_code == status.HTTP_402_PAYMENT_REQUIRED
            else ErrorKind.from_status(exc.status_code)
        )
        headers = dict(exc.headers) if exc.headers is not None else None
        raise adapter.error(exc.status_code, detail, kind, headers=headers) from exc


def _terms_of(ctx: RequestContext) -> Sponsorship | None:
    """The sponsored terms the request was offered, if any."""
    return ctx.sponsorship


def _walks_candidates(ctx: RequestContext) -> bool:
    """Whether the request resolves each candidate's credential as the walk reaches it."""
    return ctx.plan is not None and (len(ctx.plan.attempts) > 1 or ctx.plan.automatic is not None)


def _sponsored_charge(
    ctx: RequestContext, *, billing: BillingPort, organization_id: uuid.UUID, provider: LLMProvider, model: str
) -> DeploymentCharge:
    """The charge a request on sponsored terms settles through, billed on the model it is served on."""
    return DeploymentCharge(
        billing=billing,
        organization_id=organization_id,
        api_key_id=ctx.api_key_id,
        actor_user_id=actor_user_id_for(ctx.user_id),
        request_id=ctx.request_id,
        billed=billed_model(provider, model),
        sponsored=True,
    )


async def _admit_or_refuse(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    *,
    adapter: FormatAdapter[Any, Any],
    billing: BillingPort,
    defer_sponsorship_claim: bool = False,
) -> None:
    """Admit the request through ``admit_deployment_paid``, else refuse it over HTTP.

    The connection the gate checked out is handed back before dispatch, which
    also commits any credit it granted.

    A request on sponsored terms the deployment pays for is not gated on funds:
    the port's claim on those terms is what admits it (:func:`_take_sponsorship_claim`).
    Terms on a candidate the deployment does not pay for are never served, so such a
    request meets the ordinary funding gate and is refused as any unfunded one is.
    """
    organization_id = ctx.organization_id
    terms = _terms_of(ctx)
    if terms is not None and organization_id is not None:
        if _walks_candidates(ctx):
            # A walk resolves each candidate's credential as it reaches it, and claims at the first one the
            # deployment pays for, so a head it does not pay for takes no claim.
            return
        if resolved.deployment_paid:
            ctx.deployment_charge = _sponsored_charge(
                ctx,
                billing=billing,
                organization_id=organization_id,
                provider=resolved.provider,
                model=resolved.model,
            )
            if not defer_sponsorship_claim:
                await _take_sponsorship_claim(ctx, resolved, adapter=adapter, billing=billing)
            return
    try:
        charge = await admit_deployment_paid(
            billing,
            deployment_paid=resolved.deployment_paid or terms is not None,
            organization_id=organization_id,
            billed=billed_model(resolved.provider, resolved.model) if resolved.deployment_paid else None,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            request_id=ctx.request_id,
        )
    except InsufficientFundsError as exc:
        logger.info(
            "Deployment-paid request refused for insufficient funds: organization=%s request_id=%s",
            organization_id,
            ctx.request_id,
        )
        detail = exc.public_message
        await _record_funding_refusal(
            ctx,
            resolved,
            adapter=adapter,
            detail=detail,
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            error_code=INSUFFICIENT_FUNDS,
        )
        headers = error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url)
        raise adapter.error(402, detail, ErrorKind.INVALID_REQUEST, headers=headers) from exc
    except Exception as exc:
        # As for a ModelProviderPort failure: a funding check is expected to read
        # a database or a service, and nothing above this catches what it raises.
        logger.error(
            "BillingPort failed to admit a deployment-paid request: organization=%s request_id=%s: %s",
            organization_id,
            ctx.request_id,
            describe_port_error(exc),
        )
        await _discard_failed_funding_check(ctx.db)
        raise await _funding_unavailable(ctx, resolved, adapter=adapter) from exc
    # The commit also lands any credit admission granted, so a request whose
    # admission did not commit is not served on it.
    if charge is not None and not await release_session(ctx.db):
        logger.error(
            "Could not commit a deployment-paid admission: organization=%s request_id=%s",
            organization_id,
            ctx.request_id,
        )
        raise await _funding_unavailable(ctx, resolved, adapter=adapter)
    try:
        await _hold_organization_slot(ctx, charge)
    except HTTPException as exc:
        detail = str(exc.detail)
        await _record_funding_refusal(ctx, resolved, adapter=adapter, detail=detail, status_code=exc.status_code)
        raise adapter.error(exc.status_code, detail, ErrorKind.RATE_LIMIT, headers=dict(exc.headers or {})) from exc
    except asyncio.CancelledError:
        # A client that disconnects while waiting for a slot; nothing was dispatched.
        await release_reservation(ctx)
        raise
    ctx.deployment_charge = charge


async def _sponsored_worst_case(ctx: RequestContext, served: ResolvedProvider) -> Decimal | None:
    """The most the request can cost on any candidate it could be served on, at the deployment-paid rate.

    Each candidate is priced under the name it is served under: the hosted instance, which a walk's
    attempts only take on once the port has resolved them. ``None`` where one has no price, or the
    request's size is unknown, because a cost that cannot be bounded is not one to sponsor.
    """
    inputs = ctx.estimate_inputs
    if inputs is None:
        return None
    candidates = [(served.instance, served.model, served.provider.value)]
    port = ctx.model_provider
    if _walks_candidates(ctx) and ctx.plan is not None and port is not None:
        for attempt in ctx.plan.attempts:
            try:
                hosted = await serve_on_hosted_provider(
                    ctx.config,
                    port,
                    ResolvedProvider(
                        instance=attempt.instance, provider=attempt.provider, model=attempt.model, kwargs=attempt.kwargs
                    ),
                    organization_id=ctx.organization_id,
                    workspace_id=ctx.workspace_id,
                    country_gate=ctx.country_gate,
                )
            except Exception:
                # A candidate the port refuses is skipped when the walk reaches it, so it is never served.
                continue
            if hosted is not None:
                candidates.append((hosted.instance, hosted.model, hosted.provider.value))
    prices = ctx.prices if ctx.prices is not None else get_request_prices(ctx.db, ctx.organization_id)
    costs: list[Decimal] = []
    for instance, model, provider_type in candidates:
        priced = await prices.resolve(ctx.db, instance, model, deployment_paid=True)
        if priced is None:
            return None
        sized = _with_candidate_limits(inputs, ctx.config, instance, model, ctx.organization_id, provider_type)
        costs.append(sized.estimate(priced.pricing))
    return worst_case_total(costs)


class _ClaimUnavailableError(Exception):
    """The port could not be asked for, or could not land, the claim."""


async def _consume_claim(ctx: RequestContext, served: ResolvedProvider, *, billing: BillingPort) -> None:
    """Consume the port's claim on the request's terms, once, and commit it.

    The commit is what makes the claim consumed when the request is admitted, so a second request on
    the same claim finds it taken.

    Raises:
        InsufficientFundsError: the port refused the claim, or the worst case cannot be bounded.
        _ClaimUnavailableError: the port failed, or the claim did not commit.
    """
    terms = _terms_of(ctx)
    organization_id = ctx.organization_id
    if terms is None or ctx.sponsorship_claimed or organization_id is None:
        return
    try:
        worst_case = await _sponsored_worst_case(ctx, served)
        if worst_case is None:
            # An unpriced candidate has no bound, so the port is not asked and the grant is not consumed.
            raise InsufficientFundsError(Decimal(0))
        await billing.claim_sponsorship(
            organization_id=organization_id, claim=terms.claim, request_id=ctx.request_id, worst_case=worst_case
        )
    except InsufficientFundsError:
        raise
    except Exception as exc:
        logger.error(
            "BillingPort failed to claim sponsored terms: organization=%s request_id=%s: %s",
            organization_id,
            ctx.request_id,
            describe_port_error(exc),
        )
        await _discard_failed_funding_check(ctx.db)
        raise _ClaimUnavailableError from exc
    if not await release_session(ctx.db):
        logger.error(
            "Could not commit a sponsored claim: organization=%s request_id=%s", organization_id, ctx.request_id
        )
        raise _ClaimUnavailableError
    # Only a claim that landed is one the request holds, so a walk's next candidate asks for it again.
    ctx.sponsorship_claimed = True
    ctx.sponsorship_billing = billing


async def _take_sponsorship_claim(
    ctx: RequestContext, served: ResolvedProvider, *, adapter: FormatAdapter[Any, Any], billing: BillingPort
) -> None:
    """Consume the claim, else refuse the request as an unfunded one."""
    try:
        await _consume_claim(ctx, served, billing=billing)
    except InsufficientFundsError as exc:
        logger.info(
            "Sponsored request refused, its claim unavailable: organization=%s request_id=%s",
            ctx.organization_id,
            ctx.request_id,
        )
        detail = exc.public_message
        await _record_funding_refusal(
            ctx,
            served,
            adapter=adapter,
            detail=detail,
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            error_code=INSUFFICIENT_FUNDS,
        )
        headers = error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url)
        raise adapter.error(402, detail, ErrorKind.INVALID_REQUEST, headers=headers) from exc
    except _ClaimUnavailableError as exc:
        raise await _funding_unavailable(ctx, served, adapter=adapter) from exc


async def claim_deferred_sponsorship(
    ctx: RequestContext, served: ResolvedProvider, *, adapter: FormatAdapter[Any, Any], billing: BillingPort
) -> None:
    """Take the claim :func:`resolve_dispatch_provider` left for a route that refuses more before it dispatches.

    ``served`` is what that returned. A no-op for a request on no terms, for one already claimed, and for
    a walk, which claims as it reaches its first candidate the deployment pays for.
    """
    if _terms_of(ctx) is None or ctx.sponsorship_claimed or _walks_candidates(ctx) or not served.deployment_paid:
        return
    await _take_sponsorship_claim(ctx, served, adapter=adapter, billing=billing)


async def _hand_back_sponsorship(ctx: RequestContext) -> None:
    """Give the claim back for a request that produced nothing billable. Never raises: the request is over.

    Written on the session whose commit lands the refund of the request's reservation. The port decides
    whether this request may release it, and how often a grant may be released.
    """
    billing = ctx.sponsorship_billing
    terms = _terms_of(ctx)
    if terms is None or billing is None or not ctx.sponsorship_claimed or ctx.sponsorship_released:
        return
    ctx.sponsorship_released = True
    if ctx.organization_id is None:
        return
    try:
        await billing.release_sponsorship(
            organization_id=ctx.organization_id, claim=terms.claim, request_id=ctx.request_id
        )
    except Exception as exc:
        logger.error(
            "BillingPort failed to release a sponsored claim: organization=%s request_id=%s: %s",
            ctx.organization_id,
            ctx.request_id,
            describe_port_error(exc),
        )


# How long a deployment-paid call waits for one of its organization's slots, and the longest one is held.
_ORGANIZATION_SLOT_WAIT_SEC = 10.0
_ORGANIZATION_SLOT_LEASE_SEC = 900.0
_ORGANIZATION_SLOT_RULE = "organization_concurrency"


async def _hold_organization_slot(ctx: RequestContext, charge: DeploymentCharge | None) -> None:
    """Hold one of the organization's slots for a call its billing port limits, waiting briefly for one.

    Taken after admission has committed, so a call waiting for a slot holds no
    database connection. The slot is given back when the response ends.

    Raises:
        HTTPException: 429 when no slot frees in time.

    """
    if charge is None or charge.concurrency_limit is None or ctx.rate_limit_grant is None:
        return
    await ctx.rate_limit_grant.hold_slot(
        organization_slot_key(charge.organization_id),
        charge.concurrency_limit,
        wait_sec=_ORGANIZATION_SLOT_WAIT_SEC,
        lease_sec=_ORGANIZATION_SLOT_LEASE_SEC,
        rule=_ORGANIZATION_SLOT_RULE,
    )


async def _discard_failed_funding_check(db: AsyncSession) -> None:
    """Roll back what a failed funding check wrote, so the session is usable for the refund."""
    try:
        await db.rollback()
    except DATABASE_ERRORS as rollback_error:
        logger.warning("Could not roll back a failed funding check: %s", describe_database_error(rollback_error))


async def _funding_unavailable(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    *,
    adapter: FormatAdapter[Any, Any],
) -> HTTPException:
    """Release the reservation, record the refusal, and return the 503 to raise."""
    await _record_funding_refusal(
        ctx,
        resolved,
        adapter=adapter,
        detail=FUNDS_CHECK_UNAVAILABLE_DETAIL,
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    )
    return adapter.error(503, FUNDS_CHECK_UNAVAILABLE_DETAIL, ErrorKind.API)


async def _record_funding_refusal(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    *,
    adapter: FormatAdapter[Any, Any],
    detail: str,
    status_code: int,
    error_code: str | None = None,
) -> None:
    """Release the reservation of a request its funding gate refused, and log the refusal."""
    await release_reservation(ctx)
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=resolved.model,
        requested_model=ctx.requested_model,
        provider=resolved.instance,
        endpoint=adapter.endpoint,
        detail=detail,
        status_code=status_code,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
        safety_identifier=ctx.upstream_user,
        error_code=error_code,
    )


async def _provider_not_configured(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    exc: MissingApiKeyError,
    *,
    adapter: FormatAdapter[Any, Any],
) -> HTTPException:
    """Map the ``MissingApiKeyError`` the declaration check raised to its 424: release, record, respond."""
    missing = MissingCredential.from_error(exc)
    await release_reservation(ctx)
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=resolved.model,
        requested_model=ctx.requested_model,
        provider=resolved.instance,
        endpoint=adapter.endpoint,
        detail=missing.detail,
        status_code=missing.status_code,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
        safety_identifier=ctx.upstream_user,
    )
    public = missing.behind_alias(resolved.alias)
    return adapter.error(
        public.status_code,
        public.detail,
        ErrorKind.from_status(public.status_code),
        headers=error_headers(public.code),
    )


async def _warn_if_hosted_upstream_is_unpriced(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    upstream: str,
) -> None:
    """Record that a re-keyed request is about to settle free, if it is.

    The pricing and budget gates ran in the preamble against the name the caller
    asked for, and settlement reprices on the instance the request actually
    served under. So an overlay returning a ``response_provider`` it has not
    priced settles the request at ``cost=NULL`` and releases the whole hold,
    which is ``require_pricing`` bypassed rather than enforced. Refusing here is
    deliberately not done (see the caller), but the routed-chain hazard this
    resembles at least has a guard, and an operator should not have to infer this
    one from a usage report. The settlement warning alone does not distinguish
    it: an unpriced re-key looks exactly like an ordinary unpriced model there.

    Best-effort, like the rejection log: observability must not be able to fail a
    request that is otherwise about to succeed.
    """
    try:
        pricing = await find_model_pricing(
            ctx.db,
            upstream,
            resolved.model,
            organization_id=ctx.organization_id,
            deployment_paid=True,
        )
    except SQLAlchemyError:
        logger.warning(
            "Could not check pricing for hosted upstream %s:%s; it may settle at no cost",
            upstream,
            resolved.model,
        )
        return
    if pricing is None:
        logger.warning(
            "ModelProviderPort re-keyed %s:%s onto %s:%s, which resolves no pricing: this "
            "request will settle at no cost and release its whole budget hold. Price the "
            "upstreams this build's adapter returns.",
            resolved.instance,
            resolved.model,
            upstream,
            resolved.model,
        )


def _unfunded_candidate(exc: InsufficientFundsError) -> CandidateCannotServe:
    """Skip a walk's candidate that the organization's funds, or its sponsored terms, cannot cover."""
    return CandidateCannotServe(
        HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=exc.public_message,
            headers=error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url),
        )
    )


def _funds_check_unavailable_candidate() -> CandidateCannotServe:
    """Skip a walk's candidate whose funding the billing port could not settle."""
    return CandidateCannotServe(
        HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL)
    )


def _hosted_candidate(
    ctx: RequestContext, *, port: ModelProviderPort, billing: BillingPort
) -> Callable[[Attempt], Awaitable[Attempt]]:
    """Serve each candidate of a walk that nothing declared serves on the deployment's own credential.

    The walk's counterpart of :func:`_serve_from_hosted_credential`, asked as
    each candidate is reached, so a candidate never reached never resolves a
    credential. A candidate the port does not serve comes back unchanged and is
    passed over as missing a key; one it refuses is skipped. A served one is
    held at the deployment-paid rate and admitted through the funding gate, and
    ``ctx.deployment_charge`` follows the candidate last sent, so it is the one
    that settles.
    """

    async def _credential(attempt: Attempt) -> Attempt:
        candidate = ResolvedProvider(
            instance=attempt.instance, provider=attempt.provider, model=attempt.model, kwargs=attempt.kwargs
        )
        try:
            served = await serve_on_hosted_provider(
                ctx.config,
                port,
                candidate,
                organization_id=ctx.organization_id,
                workspace_id=ctx.workspace_id,
                country_gate=ctx.country_gate,
            )
        except HostedAccessDeniedError as exc:
            if ctx.plan is not None and ctx.plan.automatic is not None:
                ctx.plan.automatic.refuse(attempt)
            selector = attempt.display_model or f"{attempt.instance}:{attempt.model}"
            raise CandidateCannotServe(
                HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=model_not_allowed_detail(selector))
            ) from exc
        except CountryNotServedError as exc:
            selector = attempt.display_model or f"{attempt.instance}:{attempt.model}"
            raise CandidateCannotServe(country_not_supported(exc.gate, selector)) from exc
        except Exception as exc:
            logger.error(
                "ModelProviderPort failed to resolve a credential for %s:%s: %s",
                attempt.instance,
                attempt.model,
                describe_port_error(exc),
            )
            raise CandidateCannotServe(
                HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=HOSTED_CREDENTIAL_UNUSABLE_DETAIL)
            ) from exc
        if served is None:
            if _terms_of(ctx) is not None and ctx.organization_id is not None:
                # Terms are served only on a credential the deployment pays for; a candidate on any other
                # would be served free, with no claim taken.
                raise _unfunded_candidate(InsufficientFundsError(Decimal(0)))
            ctx.deployment_charge = None
            return attempt
        if ctx.allows_model is not None and not ctx.allows_model(f"{served.instance}:{served.model}"):
            raise CandidateCannotServe(policy_only_error())
        hosted = replace(
            attempt, instance=served.instance, provider=served.provider, kwargs=served.kwargs, deployment_paid=True
        )
        if ctx.plan is not None and ctx.plan.automatic is not None:
            ctx.plan.automatic.dispatched_as(attempt, hosted)
        try:
            await _grow_reservation(
                ctx,
                hosted.instance,
                hosted.model,
                deployment_paid=True,
                refused_detail=budget_exhausted_mid_failover_detail(),
                provider_type=hosted.provider.value,
            )
        except HTTPException as exc:
            # Unpriced at the rate the deployment's credential settles at: skipped like any unpriced candidate.
            if error_code_of(exc.headers) == PRICING_REQUIRED:
                raise CandidateCannotServe(exc) from exc
            raise
        if _terms_of(ctx) is not None and ctx.organization_id is not None:
            # The request's one claim is taken at the first candidate the deployment pays for and covers every
            # candidate of the walk: a fallover is served on the same terms and claims nothing.
            try:
                await _consume_claim(ctx, served, billing=billing)
            except InsufficientFundsError as exc:
                raise _unfunded_candidate(exc) from exc
            except _ClaimUnavailableError as exc:
                raise _funds_check_unavailable_candidate() from exc
            ctx.deployment_charge = _sponsored_charge(
                ctx,
                billing=billing,
                organization_id=ctx.organization_id,
                provider=hosted.provider,
                model=hosted.model,
            )
            return hosted
        try:
            charge = await admit_deployment_paid(
                billing,
                deployment_paid=True,
                organization_id=ctx.organization_id,
                billed=billed_model(hosted.provider, hosted.model),
                api_key_id=ctx.api_key_id,
                user_id=ctx.user_id,
                request_id=ctx.request_id,
            )
        except InsufficientFundsError as exc:
            raise _unfunded_candidate(exc) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a deployment-paid candidate: organization=%s request_id=%s: %s",
                ctx.organization_id,
                ctx.request_id,
                describe_port_error(exc),
            )
            await _discard_failed_funding_check(ctx.db)
            raise _funds_check_unavailable_candidate() from exc
        if charge is not None and not await release_session(ctx.db):
            raise _funds_check_unavailable_candidate()
        try:
            await _hold_organization_slot(ctx, charge)
        except HTTPException as exc:
            raise CandidateCannotServe(exc) from exc
        except asyncio.CancelledError:
            # A client that disconnects while waiting for a slot; nothing was dispatched.
            await release_reservation(ctx)
            raise
        ctx.deployment_charge = charge
        return hosted

    return _credential


async def _serve_from_hosted_credential(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    model_selector: str,
    *,
    adapter: FormatAdapter[Any, Any],
    port: ModelProviderPort,
) -> ResolvedProvider:
    """Ask ``ModelProviderPort`` to serve a candidate no stored credential could.

    The last rung of the credential ladder and only the last. An organization's
    own key, a stored provider instance and a ``config.yml`` entry are all
    resolved upstream of here (``services/provider_kwargs.py``), and a candidate
    any of them served comes back untouched, so BYO precedence is unchanged: the
    port is asked when the ladder found nothing and never before it. For a
    provider that needs no key, only the deployment's own hosted provider of the
    same name may answer. The core
    adapter answers from the deployment's hosted providers, and ``None`` where
    none serves the candidate.

    On a resolved credential the dispatch is re-keyed onto
    ``response_provider``, the upstream that usage and telemetry name (which the
    port documents as possibly differing from the public name the caller asked
    for), and carries that credential alone: the ladder produced nothing to
    merge with.

    A candidate the port does not serve either answers the ``MissingApiKeyError``
    :func:`require_declared_credential` raised for it, as a 424.
    """
    if ctx.plan is not None and (len(ctx.plan.attempts) > 1 or ctx.plan.automatic is not None):
        # The walk resolves each candidate's credential immediately before dispatch.
        return resolved
    try:
        require_declared_credential(ctx.config, resolved.instance, resolved.provider, resolved.kwargs)
    except MissingApiKeyError as exc:
        missing = exc
    else:
        return resolved
    lookup = hosted_lookup(resolved.provider)
    try:
        credential = await hosted_credential_for(
            port,
            organization_id=ctx.organization_id,
            workspace_id=ctx.workspace_id,
            # The instance rather than the implementation: that is the name
            # pricing, budgets and usage key on, and for a bare selector it is
            # the one the caller wrote. (An alias resolves to its target first,
            # so an aliased request names the target's instance here, never the
            # alias.) ``response_provider`` comes back naming whichever upstream
            # actually serves it.
            provider=resolved.instance,
            model=resolved.model,
        )
        country_gate = ctx.country_gate
        if country_gate is not None and credential is not None:
            # Read here, so a failed read of the account's country releases the reservation as a failed lookup does.
            for candidate in credential.candidates():
                country_gate = await country_gate.for_list(candidate.supported_countries)
    except HostedAccessDeniedError as exc:
        # The port owns this refusal precisely so a caller need not name the
        # adapter that raised it, and the adapter's own wording is internal, so
        # the response carries the same detail an organization-scoped model
        # restriction already uses. A reservation is held by this point, so it
        # is released here exactly as the unresolvable-selector branch above
        # does; nothing outside this function refunds for it.
        logger.info(
            "Hosted inference refused for %s:%s workspace=%s: %s",
            resolved.instance,
            resolved.model,
            exc.workspace_id,
            exc,
        )
        # Named to the caller the way every other ``model_not_allowed_detail``
        # site names it: the selector they wrote. For an alias that is the alias,
        # because keeping its target out of what a caller can see is the whole
        # point of one (``docs/models.md``, "Target-hiding"); the log line above
        # carries the resolved target for the operator.
        denied_detail = model_not_allowed_detail(resolved.alias or f"{resolved.instance}:{resolved.model}")
        await release_reservation(ctx)
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=resolved.model,
            requested_model=ctx.requested_model,
            provider=resolved.instance,
            endpoint=adapter.endpoint,
            detail=denied_detail,
            status_code=status.HTTP_403_FORBIDDEN,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
        )
        raise adapter.error(403, denied_detail, ErrorKind.PERMISSION) from exc
    except Exception as exc:
        # Everything an adapter can fail at that is not its own refusal. Resolving
        # a hosted credential is expected to be a network call (that is what an
        # overlay binds this port to do), so a timeout, a connection reset or a
        # database error is ordinary here rather than exotic. Nothing above this
        # would catch one: all three routes call ``resolve_dispatch_provider``
        # outside any ``try`` that takes a bare exception, and ``gateway.main``
        # registers handlers only for ``TenancyError`` and
        # ``RequestValidationError``. Without this the reservation the preamble
        # took stays on ``users.reserved`` until the budget resets, which for a
        # budget with no period is forever.
        #
        # ``Exception`` and not ``BaseException``: ``asyncio.CancelledError`` is a
        # disconnected client rather than a failed lookup, and swallowing it would
        # both mislabel the outcome and mark a cancelled task as handled.
        #
        # Named by class, as a BillingPort failure is: an adapter's message, or a
        # database error's DETAIL, can carry the row it was reading.
        logger.error(
            "ModelProviderPort failed to resolve a credential for %s:%s: %s",
            resolved.instance,
            resolved.model,
            describe_port_error(exc),
        )
        await release_reservation(ctx)
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=resolved.model,
            requested_model=ctx.requested_model,
            provider=resolved.instance,
            endpoint=adapter.endpoint,
            detail=HOSTED_CREDENTIAL_UNUSABLE_DETAIL,
            status_code=status.HTTP_502_BAD_GATEWAY,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
        )
        # The same detail the unusable-``response_provider`` branch below returns:
        # from the caller's side both are "this build could not put an upstream
        # behind your request", and which internal step failed is not theirs.
        raise adapter.error(502, HOSTED_CREDENTIAL_UNUSABLE_DETAIL, ErrorKind.API) from exc

    if credential is None and not lookup.own_name_only:
        await _refuse_if_hosted_model_switched_off(ctx, resolved, adapter=adapter, port=port)
        await _refuse_if_model_unknown(ctx, resolved, model_selector, adapter=adapter)
    if credential is None or not lookup.accepts(credential.response_provider, resolved.instance):
        raise await _provider_not_configured(ctx, resolved, missing, adapter=adapter)
    try:
        credential = await ensure_hosted_country(country_gate, credential)
    except CountryNotServedError as exc:
        detail = exc.gate.refusal_detail(resolved.alias or f"{resolved.instance}:{resolved.model}")
        await release_reservation(ctx)
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=resolved.model,
            requested_model=ctx.requested_model,
            provider=resolved.instance,
            endpoint=adapter.endpoint,
            detail=detail,
            status_code=status.HTTP_403_FORBIDDEN,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
            safety_identifier=ctx.upstream_user,
        )
        raise _country_refusal(adapter, detail) from exc

    try:
        served = dispatch_on_hosted_credential(credential, model=resolved.model, alias=resolved.alias)
    except TinfoilOutsideRelayError as exc:
        detail = tinfoil_relay_only_detail(ctx.requested_model or f"{resolved.instance}:{resolved.model}")
        await release_reservation(ctx)
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=resolved.model,
            requested_model=ctx.requested_model,
            provider=resolved.instance,
            endpoint=adapter.endpoint,
            detail=detail,
            status_code=status.HTTP_400_BAD_REQUEST,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
        )
        raise adapter.error(400, detail, ErrorKind.INVALID_REQUEST) from exc
    except UnknownHostedUpstreamError as exc:
        # The adapter named an upstream any-llm does not implement, so nothing
        # can be dispatched. That is a defect in this build rather than caller
        # input: log it in full, refund, and surface a non-leaky 502.
        logger.error(
            "ModelProviderPort returned unknown response_provider %r for %s:%s",
            credential.response_provider,
            resolved.instance,
            resolved.model,
        )
        await release_reservation(ctx)
        # Logged like the 400 and 403 refusals beside it: an operator watching
        # the activity log during an overlay rollout would otherwise see dropped
        # traffic as nothing at all.
        await log_gateway_rejection(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            model=resolved.model,
            requested_model=ctx.requested_model,
            provider=resolved.instance,
            endpoint=adapter.endpoint,
            detail=HOSTED_CREDENTIAL_UNUSABLE_DETAIL,
            status_code=status.HTTP_502_BAD_GATEWAY,
            started_at=ctx.started_at,
            request_id=ctx.request_id,
            tags=ctx.tags,
        )
        raise adapter.error(502, HOSTED_CREDENTIAL_UNUSABLE_DETAIL, ErrorKind.API) from exc

    # Re-keying moves what settlement prices on. The pricing and budget gates
    # ran in the preamble against the name the caller asked for, and settlement
    # reprices on ``instance``, so an overlay owes a pricing row for every
    # ``response_provider`` it returns: without one the row's cost is NULL and
    # the request settles free, which is `require_pricing` bypassed rather than
    # enforced. A routed fallover to a differently priced candidate has an
    # explicit guard for the same hazard (`top_up_reservation_for_attempt`
    # refuses an unpriced candidate with a 402); this path has none, because the
    # substitution is the adapter's decision rather than a plan's and refusing it
    # here would make a build's own fleet unusable until it were priced. An
    # overlay binding this port owns that.
    await _warn_if_hosted_upstream_is_unpriced(ctx, resolved, credential.response_provider)

    return served


async def _bill_vision_side_call(
    *,
    db: AsyncSession,
    log_writer: LogWriter,
    config: GatewayConfig,
    api_key_id: str | None,
    user_id: str,
    endpoint: str,
    usage: CompletionUsage,
    counts_toward_budget: bool = True,
    request_id: str | None = None,
    tags: dict[str, str] | None = None,
    source_label: str | None = None,
    safety_identifier: str | None = None,
    started: datetime | None = None,
) -> None:
    """Meter and bill a vision describe side-call made during normalization.

    The describe model already ran (to caption an image for a text-only target
    model), so its cost is recorded as its own usage-log row for the configured
    vision model and committed directly to ``users.spend``. It is intentionally
    not gated or refundable: the cost is already incurred, so a budget reject
    here would lose it, and refunding the main request must not erase it.
    No-op when no vision model is configured or its selector can't be parsed.
    ``started`` is when the enclosing request started, the time its price's
    clock rules are read at.
    """
    model_selector = config.vision_describe_model
    if not model_selector:
        return
    try:
        resolved = resolve_provider_selector(config, model_selector)
    except (ValueError, AnyLLMError):
        logger.warning("vision billing: cannot parse vision_describe_model %r", model_selector)
        return
    # Key the side-call's usage/pricing on the instance, matching how the main
    # request is billed (the vision call itself routes via the same resolver).
    # latency_ms is intentionally left NULL: this row bills the describe model as
    # its own side-call, so the enclosing request's duration would misattribute
    # the caller's wall-clock to it. ``GET /usage/requests/{id}`` relies on that
    # NULL to tell this row from the one that settles the request.
    cost = await log_usage(
        db=db,
        log_writer=log_writer,
        api_key_id=api_key_id,
        model=resolved.model,
        provider=resolved.instance,
        provider_type=resolved.provider.value,
        endpoint=endpoint,
        user_id=user_id,
        usage_override=usage,
        counts_toward_budget=counts_toward_budget,
        request_id=request_id,
        tags=tags,
        source_label=source_label,
        safety_identifier=safety_identifier,
        request_facts=PriceFacts(at=started),
    )
    # Commit the spend directly via an unreserved handle (no held estimate to
    # release): this just adds the actual cost to users.spend. When the request is
    # budget-exempt the handle carries counts_toward_budget=False, so the cost is
    # logged on its own row but never folded into users.spend.
    await reconcile_reservation(
        db,
        ReservationHandle(
            user_id=user_id,
            estimate=ZERO,
            reserved=False,
            strategy=config.budget_strategy,
            counts_toward_budget=counts_toward_budget,
            scope_ceilings=(),
        ),
        cost or Decimal(0),
    )


@dataclass(frozen=True)
class RoutingAttribution:
    """Which policy produced a usage row, and where in its plan.

    Carried onto the row so a tier-down or a fallover is answerable with a query
    instead of a log grep. ``absorbed`` marks an attempt a policy recovered from by
    trying the next candidate; see :func:`_row_status` for why that is not an error.
    """

    policy_name: str
    selection_reason: str
    position: int
    attempt_count: int
    request_group_id: str
    absorbed: bool = False
    routing_plan: dict[str, Any] | None = None
    """Why the plan looked the way it did, as stored on the row; see :func:`_routing_plan_record`."""


def _row_status(*, error: str | None, attribution: RoutingAttribution | None, incomplete: bool = False) -> str:
    """The status to record: ``success``, ``error``, ``absorbed``, or ``incomplete``.

    ``incomplete`` is a stream the client abandoned before the provider reported usage, billed on an estimate.
    A stream the provider cut is an ``error`` whether or not an estimate bills it.

    A failed attempt that a policy recovered from is ``absorbed``, never ``error``.
    Every error metric in the product counts ``status == "error"`` exactly, so
    recording a recovered attempt as an error would make a working fallback chain
    report an outage: the Overview error-rate tile turns amber at 2%, and the
    activity timeline would show red where the gateway in fact did its job.
    """
    if error is None:
        return "incomplete" if incomplete else "success"
    if attribution is not None and attribution.absorbed:
        return "absorbed"
    return "error"


# What leaves the session unusable until it is rolled back: a failed statement, or one a cancellation interrupted.
_UNUSABLE_SESSION_ERRORS: tuple[type[BaseException], ...] = (*DATABASE_ERRORS, asyncio.CancelledError)


async def _first_priced_later_candidate(
    db: AsyncSession, prices: RequestPrices, plan: CompiledPlan | None, *, require_pricing: bool
) -> tuple[Attempt, ModelPricing] | None:
    """The first candidate after ``plan``'s first with a price ``require_pricing`` accepts, and that price.

    Who pays for a candidate is known only once the walk resolves its credential,
    and an organization's own override prices the request it pays for but not one
    on the deployment's credential, so either rate admits the plan. The walk then
    skips each candidate at the rate it settles at.
    """
    later = plan.attempts[1:] if plan is not None else []
    await prices.prime([(attempt.instance, attempt.model) for attempt in later if not attempt.deployment_paid])
    for attempt in later:
        for deployment_paid in dict.fromkeys((attempt.deployment_paid, True)):
            resolved = await prices.resolve(db, attempt.instance, attempt.model, deployment_paid=deployment_paid)
            pricing = resolved.pricing if resolved is not None else None
            if pricing is not None and not pricing_required_but_missing(pricing, require_pricing=require_pricing):
                return attempt, pricing
    return None


async def _hold_at_admitting_candidate(
    uow: UnitOfWork,
    db: AsyncSession,
    prices: RequestPrices,
    reservation: ReservationHandle,
    estimate_inputs: EstimateInputs,
    config: GatewayConfig,
    organization_id: uuid.UUID | None,
    attempt: Attempt,
    pricing: ModelPricing,
) -> None:
    """Hold an unpriced head's reservation as the walk will for ``attempt``, the first candidate it can serve.

    A ceiling on ``attempt``'s provider alone with no room leaves the hold as it is, since the walk then skips
    ``attempt`` for a later candidate and holds that one. Any other refusal is raised as an ``HTTPException``.
    """
    held = _with_candidate_limits(
        estimate_inputs, config, attempt.instance, attempt.model, organization_id, attempt.provider.value
    )
    try:
        await get_budget_service(uow, db).move_reservation(
            reservation,
            attempt,
            estimate_inputs=held,
            price_of=_request_price_of(db, prices),
            ceiling_instance=HostedRegionIndex.parent_of(attempt.instance),
        )
    except ProviderSpendCeilingExceededError:
        return
    except SpendCeilingExceededError as exc:
        raise spend_ceiling_refusal(exc) from exc
    estimate = held.estimate(pricing)
    await increase_reservation(
        db,
        reservation,
        estimate=estimate,
        tokens=held.estimated_tokens(),
        model=f"{attempt.instance}:{attempt.model}",
        model_is_free=is_free_pricing(pricing) and estimate == 0,
        strategy=config.budget_strategy,
    )


async def _refuse_unpriced(ctx: RequestContext, attempt: Attempt) -> None:
    """Skip ``attempt`` when ``require_pricing`` refuses its model, so a priced candidate after it serves."""
    if not ctx.config.require_pricing or ctx.reservation is None or not ctx.reservation.counts_toward_budget:
        return
    prices = ctx.prices if ctx.prices is not None else get_request_prices(ctx.db, ctx.organization_id)
    resolved = await prices.resolve(ctx.db, attempt.instance, attempt.model, deployment_paid=attempt.deployment_paid)
    pricing = resolved.pricing if resolved is not None else None
    if pricing_required_but_missing(pricing, require_pricing=True):
        raise CandidateCannotServe(
            HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=no_pricing_error_detail(
                    f"{attempt.instance}:{attempt.model}", unit=pricing.unit if pricing is not None else None
                ),
                headers=error_headers(PRICING_REQUIRED),
            )
        )


async def move_reservation_for_attempt(ctx: RequestContext, attempt: Attempt) -> None:
    """Hold the reservation on the budgets of ``attempt``'s provider before ``attempt`` is sent the request.

    A budget on that provider alone with no room skips the candidate, because another provider can still serve.
    A budget on every provider with no room, or a database failure, stops the chain.
    """
    if ctx.reservation is None:
        return
    try:
        await get_budget_service(ctx.uow, ctx.db).move_reservation(
            ctx.reservation,
            attempt,
            # Held at the output this candidate serves, which a fallover can differ from the head on.
            estimate_inputs=(
                _with_candidate_limits(
                    ctx.estimate_inputs,
                    ctx.config,
                    attempt.instance,
                    attempt.model,
                    ctx.organization_id,
                    attempt.provider.value,
                )
                if ctx.estimate_inputs is not None
                else None
            ),
            price_of=_request_price_of(
                ctx.db, ctx.prices if ctx.prices is not None else get_request_prices(ctx.db, ctx.organization_id)
            ),
            # A region is held to its provider's ceilings, as the reservation was.
            ceiling_instance=HostedRegionIndex.parent_of(attempt.instance),
        )
    except ProviderSpendCeilingExceededError as exc:
        raise CandidateCannotServe(spend_ceiling_refusal(exc)) from exc
    except SpendCeilingExceededError as exc:
        refusal = spend_ceiling_refusal(exc)
        logger.warning(
            "Reservation move refused for candidate %s:%s; stopping the chain",
            attempt.instance,
            attempt.model,
        )
        raise HTTPException(
            status_code=refusal.status_code, detail=budget_exhausted_mid_failover_detail(), headers=refusal.headers
        ) from exc
    except DATABASE_ERRORS as exc:
        logger.error(
            "Could not move the reservation for candidate %s:%s; stopping the chain: %s",
            attempt.instance,
            attempt.model,
            describe_database_error(exc),
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=BUDGETS_UNAVAILABLE_DETAIL) from exc


def _key_oauth_client_id(api_key: APIKey | None) -> object:
    """The OAuth client ID the key's metadata records as having minted it, unvalidated, or None."""
    return (api_key.metadata_ or {}).get("oauth_client_id") if api_key is not None else None


def _key_refusal_hint(api_key: APIKey | None, config: GatewayConfig) -> KeyRefusalHint:
    """How a refusal on this key's own spending limit tells its holder to raise it."""
    return KeyRefusalHint.for_client(
        _key_oauth_client_id(api_key),
        config.ui_link("/keys") if config.effective_ui_base_url else None,
    )


def spend_ceiling_refusal(exc: SpendCeilingExceededError) -> HTTPException:
    """Render a spend ceiling's refusal as the 403 a reservation it refuses answers with."""
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=str(exc),
        headers=error_headers(BUDGET_EXCEEDED, budget_scope=exc.scope_type, retry_after=exc.retry_after),
    )


def _request_price_of(db: AsyncSession, prices: RequestPrices) -> PricingLookup:
    """Return the request's rate for a model, resolved once per model per request."""

    async def price_of(instance: str, model: str) -> ModelPricing | None:
        resolved = await prices.resolve(db, instance, model)
        return resolved.pricing if resolved is not None else None

    return price_of


def _price_of_payer(db: AsyncSession, prices: RequestPrices, *, deployment_paid: bool) -> PricingLookup:
    """The request's rate for a model at the payer it was admitted on, as settlement resolves it."""

    async def price_of(instance: str, model: str) -> ModelPricing | None:
        resolved = await prices.resolve(db, instance, model, deployment_paid=deployment_paid)
        return resolved.pricing if resolved is not None else None

    return price_of


def _with_candidate_limits(
    inputs: EstimateInputs,
    config: GatewayConfig,
    instance: str | None,
    model: str,
    organization_id: uuid.UUID | None,
    provider_type: str | None,
) -> EstimateInputs:
    """``inputs`` sized by the output and context limits ``instance:model`` serves, as the catalog knows them.

    A failover can land on a model that writes more than the head, or on one the catalog does not describe, so
    the limits belong to the candidate an amount is priced for rather than to the request once. ``provider_type``
    is that candidate's implementation, which is how models.dev lists its models: an instance's own name is not
    that name for an organization key's slug, a hosted provider, or a hosted region, and asking by the name
    finds nothing and prices a declared ``max_tokens`` uncapped.
    """
    limits = ModelLimits.of(
        config,
        cached_models_dev_catalog(),
        f"{instance}:{model}" if instance else model,
        organization_id,
        provider_type=provider_type,
    )
    return replace(inputs, model_output_limit=limits.max_output_tokens, model_context_limit=limits.context_window)


async def _missing_usage_settlement(
    *,
    uow: UnitOfWork,
    db: AsyncSession,
    config: GatewayConfig,
    provider: Any,
    model: str,
    estimate_inputs: EstimateInputs | None,
    prices: RequestPrices | None,
    organization_id: uuid.UUID | None,
    deployment_paid: bool,
    provider_type: str | None = None,
) -> MissingUsageSettlement:
    """How a successful answer the provider returned without usage settles, at the rate the candidate serves at.

    The amount is the request's own estimate rather than anything it held: a user with no per-user budget,
    only scoped ceilings, an exempt key, or a deployment that disables its budget strategy holds nothing,
    and that zero is not what the request cost. Both this and the hold price ``estimate_inputs``, so a
    declared ``max_tokens`` beyond what the model serves is not charged here either.
    """
    request_prices = prices if prices is not None else get_request_prices(db, organization_id)
    return await get_budget_service(uow, db).missing_usage_settlement(
        config.stream_missing_usage_policy,
        instance=provider,
        model=model,
        estimate_inputs=(
            _with_candidate_limits(estimate_inputs, config, provider, model, organization_id, provider_type)
            if estimate_inputs is not None
            else None
        ),
        price_of=_price_of_payer(db, request_prices, deployment_paid=deployment_paid),
    )


async def top_up_reservation_for_attempt(ctx: RequestContext, attempt: Attempt) -> None:
    """Grow the reservation to cover ``attempt`` before dispatching it.

    Called before every candidate after the first.
    Each leg grows only by what it lacks of the candidate's estimate, so the hold only ever grows.

    A refused top-up raises, which the walker treats as terminal: the chain stops
    rather than serving a model the caller cannot afford, and the caller's outer
    handler refunds the original hold. That is the honest failure. The alternative,
    proceeding on the cheaper hold, would quietly take spend past the cap.
    """
    await _grow_reservation(
        ctx,
        attempt.instance,
        attempt.model,
        deployment_paid=attempt.deployment_paid,
        refused_detail=budget_exhausted_mid_failover_detail(),
        provider_type=attempt.provider.value,
    )


async def _grow_reservation(
    ctx: RequestContext,
    instance: str,
    model: str,
    *,
    deployment_paid: bool,
    refused_detail: str | None,
    provider_type: str | None = None,
) -> None:
    """Grow the reservation to cover ``instance:model`` at the rate it settles at.

    ``refused_detail`` replaces the detail of a budget refusal, which otherwise
    propagates as the budget gate raised it.
    """
    if ctx.reservation is None or ctx.estimate_inputs is None:
        return
    prices = ctx.prices if ctx.prices is not None else get_request_prices(ctx.db, ctx.organization_id)
    resolved = await prices.resolve(ctx.db, instance, model, deployment_paid=deployment_paid)
    pricing = resolved.pricing if resolved is not None else None
    # `require_pricing` never serves a model the gateway cannot price, since it could not debit it.
    # A budget-exempt request is never debited, so the gate does not apply to it, as at admission.
    if ctx.reservation.counts_toward_budget and pricing_required_but_missing(
        pricing, require_pricing=ctx.config.require_pricing
    ):
        logger.warning(
            "Candidate %s:%s has no pricing and require_pricing is on",
            instance,
            model,
        )
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=no_pricing_error_detail(f"{instance}:{model}", unit=pricing.unit if pricing is not None else None),
            headers=error_headers(PRICING_REQUIRED),
        )
    # Held at the output this candidate serves, which a fallover can differ from the head on, on both axes:
    # the dollars a larger output costs and the tokens it writes, or a ceiling keeps the smaller head's hold.
    candidate = _with_candidate_limits(
        ctx.estimate_inputs,
        ctx.config,
        instance,
        model,
        ctx.organization_id,
        provider_type or ctx.config.provider_instance_type(instance),
    )
    repriced = candidate.estimate(pricing)
    try:
        await increase_reservation(
            ctx.db,
            ctx.reservation,
            estimate=repriced + ctx.tool_hold,
            tokens=candidate.estimated_tokens(),
            model=f"{instance}:{model}",
            # A free row whose rules price this request is held to the dollar budget.
            model_is_free=is_free_pricing(pricing) and repriced == 0,
            strategy=ctx.config.budget_strategy,
        )
    except HTTPException as exc:
        logger.warning("Reservation top-up refused for candidate %s:%s; stopping the chain", instance, model)
        if refused_detail is None:
            raise
        raise RefusalException(
            exc.status_code, refused_detail, headers=exc.headers, fields=body_fields_of(exc)
        ) from exc


class ReservationToolGate:
    """Grows the request's reservation by each gateway-run tool call's price before the call runs.

    Settlement prices tool calls only after they ran, so the hold taken at admission
    covers the model alone and one request could otherwise search its way past a
    spend ceiling. A call that does not fit is refused to the model, which carries on.
    A call whose provider reports its own cost and has no rate holds nothing, since
    its price is not known until it returns. The tally says how many calls one
    hold covers, as it does for the pages a search reads together.
    """

    def __init__(self, ctx: RequestContext) -> None:
        self._ctx = ctx
        self._unit_costs: dict[tuple[str, str | None, tuple[RateKey, ...] | None, bool | None], Decimal] = {}

    async def admit(self, call: LabelCalls) -> bool:
        ctx, handle = self._ctx, self._ctx.reservation
        if handle is None or not handle.counts_toward_budget or handle.reservation_id is None:
            return True
        try:
            unit = await self._unit_cost(call)
            if unit <= ZERO:
                return True
            # Ends whatever the request left pending, so a failed hold rolls back only the hold.
            await release_session(ctx.db)
            held = await hold_tool_call(ctx.db, handle, unit, strategy=ctx.config.budget_strategy, calls=call.calls)
        except DATABASE_ERRORS as exc:
            logger.error(
                "Could not hold gateway tool call %s on the budget; not running it: %s",
                call.tool,
                describe_database_error(exc),
            )
            with contextlib.suppress(*DATABASE_ERRORS):
                await ctx.db.rollback()
            return False
        if held is None:
            logger.info("Gateway tool call %s refused: its price does not fit the request's budget", call.tool)
            return False
        ctx.tool_hold += held
        return True

    async def _unit_cost(self, call: LabelCalls) -> Decimal:
        """What one call under ``call``'s label costs with no reported cost, looked up once per label.

        The charge's unit rate is its cost over its calls with no rounding, so a
        hold of several calls is their exact total.
        """
        key = (call.tool, call.label, call.rate_keys, call.deployment_paid)
        if key not in self._unit_costs:
            charges = await price_tool_calls(self._ctx.db, [call], organization_id=self._ctx.organization_id)
            self._unit_costs[key] = charges.unit_rates.get(call.tool, ZERO)
            # The lookup's connection must not be held across the next provider call either.
            await release_session(self._ctx.db)
        return self._unit_costs[key]


class ReservationRoundGate:
    """Grows the request's reservation by each tool-loop round's prompt before the round is sent.

    The hold taken at admission covers the request's first round and one output
    limit. Every later round resends the whole conversation and is billed too, so
    each grows the hold by its own prompt, priced at the candidate serving it as
    admission prices the first: about four characters per token. It grows it by
    what the round before wrote as well, at the output rate, so the hold stays
    the output written so far plus one output limit for the round being sent. A
    round before that reported no usage is held at the output allowance admission
    holds (the request's limit, or the deployment default when it sets none). A round
    that does not fit is sent as the loop's last, without the gateway's tools
    (``RoundGate``). A round that costs nothing, on a free or an unpriced model,
    holds its tokens alone.
    """

    def __init__(self, ctx: RequestContext) -> None:
        self._ctx = ctx

    @property
    def in_force(self) -> bool:
        """Whether the request holds anything a round would grow; a loop is handed the gate only then."""
        handle = self._ctx.reservation
        return handle is not None and handle.counts_toward_budget and (handle.reserved or bool(handle.scoped_budgets))

    async def admit(self, prompt_chars: int, output_tokens: int | None) -> bool:
        ctx, handle = self._ctx, self._ctx.reservation
        inputs, serving = ctx.estimate_inputs, ctx.serving
        if handle is None or not self.in_force or inputs is None or serving is None:
            return True
        if handle.reservation_id is None:
            # Its ledger row could not be written, so a growth nothing could reclaim is not taken.
            logger.warning(
                "Tool-loop round not held: the request's reservation has no ledger row; sending it as the last"
            )
            return False
        instance, model, deployment_paid, provider_type = serving
        inputs = _with_candidate_limits(inputs, ctx.config, instance, model, ctx.organization_id, provider_type)
        try:
            prices = ctx.prices if ctx.prices is not None else get_request_prices(ctx.db, ctx.organization_id)
            resolved = await prices.resolve(ctx.db, instance, model, deployment_paid=deployment_paid)
            # ``bounded_output`` has already applied the request's own output limit once per choice, so the
            # figure is passed as its own ceiling: a second clamp would hold one choice of an ``n``-choice round.
            written = inputs.bounded_output(output_tokens)
            cost = estimate_cost(
                resolved.pricing if resolved is not None else None,
                prompt_chars=prompt_chars,
                max_output_tokens=written,
                default_output_tokens=inputs.default_output_tokens,
                cache_write_ttl=inputs.cache_write_ttl,
                facts=inputs.facts,
                output_token_limit=written,
            )
            # Ends whatever the request left pending, so a failed hold rolls back only the hold.
            await release_session(ctx.db)
            held = await hold_tool_call(
                ctx.db,
                handle,
                cost,
                tokens=estimate_tokens(
                    prompt_chars=prompt_chars,
                    max_output_tokens=written,
                    default_output_tokens=inputs.default_output_tokens,
                ),
                # A round that costs nothing holds its tokens alone, as a free model's request does at admission.
                model_is_free=cost <= ZERO,
                strategy=ctx.config.budget_strategy,
            )
        except DATABASE_ERRORS as exc:
            logger.error(
                "Could not hold a tool-loop round on the budget; sending it as the last: %s",
                describe_database_error(exc),
            )
            with contextlib.suppress(*DATABASE_ERRORS):
                await ctx.db.rollback()
            return False
        if held is None:
            logger.info(
                "Tool-loop round on %s:%s does not fit the request's budget; sending it as the last", instance, model
            )
            return False
        return True


BUDGETS_UNAVAILABLE_DETAIL = "Budgets could not be checked for a fallback, so it was not sent."


def budget_exhausted_mid_failover_detail() -> str:
    """Detail for a fallover the caller's remaining budget cannot cover."""
    return (
        "Budget exhausted while failing over. The next candidate prices higher than the one that "
        "failed, and reserving the difference would exceed the remaining budget, so the chain was "
        "stopped rather than allowed to overshoot. Raise the budget, or order the policy so no "
        "on_failure entry prices above its selected candidate."
    )


async def _compile_request_plan(
    *,
    adapter: FormatAdapter[Any, Any],
    db: AsyncSession,
    log_writer: LogWriter,
    config: GatewayConfig,
    model: str,
    user_id: str | None,
    api_key: APIKey | None,
    allowlist: list[str] | None,
    endpoint: str,
    started_at: float,
    routing_signal: Callable[[], RoutingSignal] | None = None,
    workspace_id: uuid.UUID,
    request_id: str | None = None,
    tags: dict[str, str] | None = None,
    safety_identifier: str | None = None,
    country_gate: CountryGate | None = None,
    allows_candidate: Callable[[str], bool] | None = None,
) -> CompiledPlan | None:
    """Compile ``model`` into a plan when it names a policy or a catalog ID with several offerings, else ``None``.

    Budget numbers are fetched only when a condition in the policy actually reads
    them, so a plain failover policy costs no extra query. A policy naming a
    router gets one more step: the backend ranks its candidates for this request
    and the ranking becomes the plan. That step is the only asynchronous part of
    routing, which is why it happens here and not in the compiler.

    An empty plan is a 403 whose caller-facing detail names the policy and nothing
    else (a policy exists partly to keep its targets off the wire); the enumerated
    per-candidate reasons go to the activity log, which is a master-key surface.
    """
    api_key_id = api_key.id if api_key is not None else None
    spec = resolve_effective_policy(config, model, user_id, workspace_id=workspace_id)
    if spec is None:
        return compile_catalog_plan(
            config,
            model,
            user_id=user_id,
            allowlist=allowlist,
            workspace_id=workspace_id,
            candidate_limit=32 if config.automatic_routing.enabled else 5,
            country_gate=country_gate,
            allows_candidate=allows_candidate,
        )

    budget = BudgetState()
    if needs_budget_state(spec) and user_id is not None:
        budget = await get_budget_state(
            db,
            user_id,
            BudgetScopeRequest(api_key=api_key, workspace_id=workspace_id),
            strategy=config.budget_strategy,
        )

    # Only asked when the router entry is the one this request would reach: a `when`
    # entry ahead of it wins outright, and ranking for a plan that discards the
    # ranking is followed by a log line claiming a decision the request did not use.
    router_ordering = None
    if spec.router_backend is not None and selection_consults_router(
        spec, user_id=user_id, key_id=api_key_id, budget=budget
    ):
        router_ordering = await decide_ordering(
            config,
            spec,
            policy_name=model,
            user_id=user_id,
            allowlist=allowlist,
            signal=routing_signal() if routing_signal is not None else None,
            workspace_id=workspace_id,
            allows_candidate=allows_candidate,
        )

    try:
        return compile_policy(
            config,
            model,
            spec,
            user_id=user_id,
            key_id=api_key_id,
            allowlist=allowlist,
            budget=budget,
            router_ordering=router_ordering,
            workspace_id=workspace_id,
            country_gate=country_gate,
            allows_candidate=allows_candidate,
        )
    except NoEligibleCandidatesError as exc:
        logger.warning("%s", exc.operator_detail)
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=model,
            requested_model=model,
            provider=None,
            endpoint=endpoint,
            detail=exc.operator_detail,
            status_code=exc.status_code,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
            safety_identifier=safety_identifier,
        )
        raise adapter.error(exc.status_code, exc.caller_detail, ErrorKind.PERMISSION) from exc


async def _resolve_keyed_user_id(
    *,
    adapter: FormatAdapter[Any, Any],
    db: AsyncSession,
    uow: UnitOfWork,
    log_writer: LogWriter,
    config: GatewayConfig,
    raw_request: Request,
    api_key: APIKey | None,
    api_key_id: str | None,
    is_master_key: bool,
    user_id_from_request: str | None,
    model: str,
    master_key_user_required_detail: str,
    user_forbidden_detail: str,
    started_at: float,
    request_id: str | None = None,
    tags: dict[str, str] | None = None,
) -> tuple[str, str | None]:
    """The billed user for a key- or master-key-authenticated request, and the budget of an end user it named.

    :func:`resolve_user_id` with this endpoint's error shapes, plus the one
    rejection row it owes. Split out of :func:`resolve_request_context` so the
    two ways into that preamble read as two branches rather than one branch
    wrapped around thirty lines of logging.

    A service key naming anyone but its own user names one of its owner's end
    users, which is found or created here rather than checked as a mismatch, on
    the budget ``Otari-End-User-Budget`` names when it is new.
    """
    if api_key is not None and user_id_from_request and names_end_user(api_key, user_id_from_request):
        try:
            end_user = await get_budget_service(uow, db).resolve_end_user(
                api_key=api_key,
                external_id=user_id_from_request,
                requested_budget_id=raw_request.headers.get(END_USER_BUDGET_HEADER) or None,
            )
        except TenancyError as exc:
            raise domain_error(adapter, exc) from exc
        return end_user.user_id, end_user.budget_id
    if raw_request.headers.get(END_USER_BUDGET_HEADER):
        raise domain_error(adapter, EndUserBudgetWithoutEndUserError())
    try:
        user_id = resolve_user_id(
            user_id_from_request=user_id_from_request,
            api_key=api_key,
            is_master_key=is_master_key,
            master_key_error=adapter.error(400, master_key_user_required_detail, ErrorKind.INVALID_REQUEST),
            no_api_key_error=adapter.error(500, API_KEY_VALIDATION_FAILED_DETAIL, ErrorKind.API),
            no_user_error=adapter.error(500, API_KEY_NO_USER_DETAIL, ErrorKind.API),
            forbidden_user_error=adapter.error(
                403, user_forbidden_detail, ErrorKind.PERMISSION, headers=error_headers(USER_MISMATCH)
            ),
            reject_mismatch=config.reject_user_mismatch,
        )
    except HTTPException as exc:
        # Only the user/key mismatch (403) is recorded: spend always binds to
        # the key's own user, so that rejection has a user to attribute the
        # drop to. resolve_user_id's other refusals (a master key with no
        # `user` field, a key with no user) name no existing user, and
        # usage_logs.user_id is a foreign key, so they stay unlogged.
        # This row carries the raw selector and no provider, unlike the gates
        # after it: nothing has been resolved this early, and resolving a
        # selector purely to shape a log row is not worth the work on a path
        # that is refusing the request anyway.
        # This gate is the only one that fires before check_rate_limit, so
        # the write is charged to the key's own bucket and skipped once
        # throttled; see throttle_early_rejection. The response stays 403.
        if (
            exc.status_code == status.HTTP_403_FORBIDDEN
            and api_key is not None
            and not await throttle_early_rejection(raw_request, str(api_key.user_id))
        ):
            await log_gateway_rejection(
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                user_id=api_key.user_id,
                model=model,
                requested_model=model,
                provider=None,
                endpoint=adapter.endpoint,
                detail=user_forbidden_detail,
                status_code=exc.status_code,
                started_at=started_at,
                request_id=request_id,
                tags=tags,
            )
        raise
    return user_id, None


async def _admit_idempotent(
    guard: IdempotencyGuard, adapter: FormatAdapter[Any, Any], *, user_id: str, api_key_id: str | None
) -> None:
    """Claim the request's ``Idempotency-Key``, before anything is reserved against its budget.

    Raises :class:`IdempotentReplay` when the key already holds this request's
    response, which the route returns as it is.
    """
    match await guard.admit(endpoint=adapter.endpoint, user_id=user_id, api_key_id=api_key_id):
        case None | Claimed():
            return
        case Replay() as replay:
            raise IdempotentReplay(replay)
        case InvalidKey():
            raise adapter.error(400, INVALID_IDEMPOTENCY_KEY_DETAIL, ErrorKind.INVALID_REQUEST)
        case KeyReused():
            raise adapter.error(422, IDEMPOTENCY_KEY_REUSED_DETAIL, ErrorKind.INVALID_REQUEST)
        case StillInFlight():
            raise adapter.error(
                409, IDEMPOTENCY_KEY_IN_FLIGHT_DETAIL, ErrorKind.INVALID_REQUEST, headers={"Retry-After": "5"}
            )
        case UnknownCaller():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User '{user_id}' not found",
                headers=error_headers(USER_NOT_FOUND),
            )
        case BlockedCaller(external_id=external_id):
            raise RefusalException(
                status.HTTP_403_FORBIDDEN,
                f"{user_subject(user_id, external_id=external_id)} is blocked",
                headers=error_headers(USER_BLOCKED),
                fields=end_user_fields(external_id),
            )


async def _budget_minute_limits(
    uow: UnitOfWork,
    db: AsyncSession,
    user_id: str,
    strategy: str | None,
) -> BudgetMinuteLimits | None:
    """The per-minute limits of the user's own budget, admitted alongside ``rate_limits``."""
    return await get_budget_service(uow, db).minute_limits(user_id, strategy=strategy)


def _note_origin(config: GatewayConfig, api_key: APIKey | None, headers: Mapping[str, str]) -> None:
    """Record which registered app's key sent the request and which client its headers name.

    Only a registered app's client ID is kept: an open app's is its callback's origin, and a
    key's metadata is otherwise its creator's to write.
    """
    client_id = _key_oauth_client_id(api_key)
    note_request_origin(
        RequestOrigin(
            key_app=client_id if isinstance(client_id, str) and client_id in config.oauth_apps else None,
            harness=RequestClient.of(headers).harness,
        )
    )


def _session_trace_id(
    session: SessionRef | None, workspace_id: uuid.UUID, user_id: str | None, api_key_id: str | None
) -> str | None:
    """The trace id the request's session is recorded under, or None without a session."""
    if session is None:
        return None
    return session.trace_id(workspace_id, user_id, api_key_id)


async def resolve_request_context(
    *,
    adapter: FormatAdapter[Any, Any],
    raw_request: Request,
    response: Response,
    db: AsyncSession,
    uow: UnitOfWork,
    config: GatewayConfig,
    log_writer: LogWriter,
    model: str,
    user_id_from_request: str | None,
    estimate_prompt_chars: int,
    streaming: bool = False,
    estimate_max_output_tokens: int | None,
    estimate_choices: int = 1,
    estimate_stored_context: bool = False,
    master_key_user_required_detail: str,
    user_forbidden_detail: str,
    code_execution_policies: WorkspaceCodeExecutionPolicies,
    model_provider: ModelProviderPort,
    estimate_cache_write_ttl: Literal["5m", "1h"] | None = None,
    session_principal: SessionPrincipal | None = None,
    routing_signal: Callable[[], RoutingSignal] | None = None,
    normalize_messages: Callable[[NormalizationTarget], Awaitable[tuple[int, CompletionUsage | None]]] | None = None,
    declared: DeclaredTools,
    idempotency: IdempotencyGuard | None = None,
    tags: dict[str, str] | None = None,
    turn: TurnFacts | None = None,
    context: Callable[[], ContextWeights | None] | None = None,
    session_label: str | None = None,
    safety_identifier: str | None = None,
    price_facts: PriceFacts = NO_FACTS,
    billing: BillingPort | None = None,
    invocation: Callable[[], InvocationFacts] | None = None,
) -> RequestContext:
    """Run the shared handler preamble up to (and including) budget pre-debit.

    ``billing`` and ``invocation`` let the billing port offer terms for a request its organization
    cannot pay for (see :func:`offered_terms`); a request given neither is served as the caller sent it.
    ``invocation`` reads the request's body only once the port has said it offers terms.

    ``price_facts`` is what the request says about itself that a price's
    rules ask, the tier it asks for; every estimate reads them.

    ``estimate_prompt_chars`` is every part of the request the provider bills
    as input (messages, a system prompt, tool definitions, a response schema),
    and ``estimate_choices`` the answers it asks for, each written up to
    ``estimate_max_output_tokens``. ``estimate_stored_context`` marks a turn
    that continues state the provider stored, which the provider bills as
    input although the request does not carry it (see :class:`EstimateInputs`).

    Validate the API key, resolve the billed user, check the
    rate limit, then reserve the estimated cost. The reservation is taken
    before the missing-pricing gate so user/blocked/budget rejections
    (404/403) take precedence over the 402; it is refunded if the request is
    then rejected for missing pricing.

    ``session_principal`` replaces that credential step for a
    route that authenticated and authorized the caller itself, which today is
    the Playground's own completions endpoint. See :class:`SessionPrincipal` for
    what the route owes before it may build one; everything after the step it
    substitutes, the rate limit, the plan compile, both allow-list gates,
    pricing and the reservation, runs exactly as it does for a keyed request.

    ``routing_signal`` builds what a policy's router backend
    reads: the prompt text plus the routing headers, in a format-neutral value the
    endpoint knows how to flatten. A factory rather than a value because only a
    policy with a router consults it. Omit it and such a policy serves its default
    target, which is the correct behavior for a surface that has no prompt.

    ``normalize_messages`` is an optional hook the file
    feature uses to resolve uploaded attachments into the wire payload before
    the cost estimate. It runs after the billed user is known (file access is
    user-scoped) and after the provider/model split (capability detection needs
    it), and returns the post-normalization prompt-char count so the reservation
    reflects any text extracted from attachments. It returns
    ``(prompt_chars, vision_usage)``; any vision describe side-call it made is
    metered and billed here as committed spend (the call already happened, so it
    is not gated or refundable).

    ``turn`` is also where the content of a request that keeps it is read from
    (``Otari-Trace-Content``): the prompt and the answered tool calls.

    ``safety_identifier`` is the caller's tag for the end user, which wins over
    ``user_id_from_request`` as the tag in the provider's end-user identifier.
    Unlike ``user``, it names nobody billed, so nothing checks it: a tag only
    subdivides the resolved user's identifier.
    """
    # Earliest point in the shared handler preamble; anchors the request's
    # latency_ms (measured monotonically, so it is immune to wall-clock steps).
    started_at = time.monotonic()
    requested_model = model
    unavailable_model_reporter = get_unavailable_model_reporter(raw_request)
    # One instant for every estimate, top-up and settlement, so a clock rule prices them alike.
    if price_facts.at is None:
        price_facts = replace(price_facts, at=datetime.now(UTC))
    api_key_id: str | None = None
    organization_id: uuid.UUID | None = None
    user_id: str | None = None
    # The budget of the end user a service key named, echoed in ``Otari-End-User-Budget``.
    end_user_budget_id: str | None = None
    workspace_id: uuid.UUID
    code_execution_policy: ResolvedCodeExecutionPolicy | None = None
    code_execution_policy_loaded = False
    rate_limit_info: RateLimitInfo | None = None
    reservation: ReservationHandle | None = None
    resolved_provider: ResolvedProvider | None = None
    plan: CompiledPlan | None = None
    estimate_inputs: EstimateInputs | None = None
    prices: RequestPrices | None = None
    rate_limit_grant: RateLimitGrant | None = None
    upstream_user: str | None = None
    session = resolve_session(raw_request.headers, session_label=session_label, tags=tags)

    request_id = str(uuid.uuid4())
    set_request_id(raw_request, response, request_id)
    # No session cookie is consulted *here*, and that is the point: this
    # plane calls a provider with somebody's credentials and writes a usage
    # row against somebody's budget. ``is_master_key`` below sends both
    # through the deployment's *default* workspace, so honoring a cookie
    # here let any signed-in member of any organization spend the default
    # organization's BYO credential and bill it (otari-ai#1880). A
    # completion is authorized by an API key, the deployment's own master
    # key, or a ``SessionPrincipal`` a route built after resolving the
    # caller's own user and proving their membership of the workspace it
    # names, which is the work this rule exists to force rather than a way
    # around it.
    api_key: APIKey | None = None
    is_master_key = False
    end_user_named = False
    if session_principal is not None:
        workspace_id = session_principal.workspace_id
        user_id = session_principal.user_id
        key_allowlist = session_principal.allowed_models
        _note_origin(config, None, raw_request.headers)
    else:
        api_key, is_master_key = await verify_api_key_or_master_key(raw_request, db, config)
        _note_origin(config, api_key, raw_request.headers)
        api_key_id = api_key.id if api_key else None
        # This check runs ahead of the reservation and the pricing gate, so a key that may
        # not run a declared tool is told that rather than what the deployment prices. It
        # also runs before the end user is resolved, because resolving one may create it.
        _require_declared_tool_scopes(adapter, api_key, declared)
        # Zero I/O for a keyed request: `api_key.workspace_id` is already an
        # in-memory attribute on the row just loaded. Only a master-key request
        # pays a lookup, which `resolve_workspace_id` itself accepts as
        # operator traffic (see its docstring). Used below to resolve
        # organization-scoped provider keys for a bare provider selector; an
        # instance-addressed one never consults it (`provider_kwargs.py`). A
        # master-key call therefore only ever reaches the *default* workspace's
        # organization's keys, not every organization the deployment holds
        # (`workspace_scope.py`'s docstring).
        workspace_id = await resolve_workspace_id(db, api_key)
        # Limited before the end user is resolved, because resolving one may
        # create it: the limit is what bounds how fast a service key can add
        # end users, and it is its owner's, shared by all of them.
        end_user_named = names_end_user(api_key, user_id_from_request)
        if end_user_named and api_key is not None:
            rate_limit_info = await check_rate_limit(raw_request, str(api_key.user_id))
        user_id, end_user_budget_id = await _resolve_keyed_user_id(
            adapter=adapter,
            db=db,
            uow=uow,
            log_writer=log_writer,
            config=config,
            raw_request=raw_request,
            api_key=api_key,
            api_key_id=api_key_id,
            is_master_key=is_master_key,
            user_id_from_request=user_id_from_request,
            model=model,
            master_key_user_required_detail=master_key_user_required_detail,
            user_forbidden_detail=user_forbidden_detail,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
        )
        if end_user_budget_id is not None:
            response.headers[END_USER_BUDGET_HEADER] = end_user_budget_id
        # Resolved before the plan rather than with the gate below, because the
        # compiler must drop candidates this caller may not use: a chain that fell
        # over to a forbidden model would be an access-control bypass. The gate
        # itself stays where it was, so a plain model name is unaffected.
        key_allowlist = await resolve_request_allowlist(db, api_key)
    if not end_user_named:
        rate_limit_info = await check_rate_limit(raw_request, user_id)
    # Never refused here: a request always has a workspace and a user.
    upstream_user = _end_user(
        adapter,
        config,
        str(workspace_id),
        safety_identifier or user_id_from_request,
        user_id,
        session=session_principal is not None,
    )

    # Tolerate an unparseable / unknown-provider selector here: the key's
    # allow-list and the budget check below take precedence, and it is
    # refused as invalid_model once the reservation is placed.
    # Pricing/budget keys on the *instance* name (``instance:model``) while
    # capability detection needs the underlying implementation, so keep both.
    gate_instance: str | None
    gate_impl: LLMProvider | None
    organization_id = await organization_for_workspace_id(db, workspace_id)
    country_gate = await country_gate_for(
        config, raw_request, db, organization_id, api_key=api_key, session=session_principal is not None
    )
    # Before anything is priced, planned or reserved, because the terms replace the model all of it keys on.
    sponsorship = await offered_terms(
        billing=billing,
        invocation=invocation,
        organization_id=organization_id,
        user_id=user_id,
        api_key_id=api_key_id,
        model=model,
        prompt_chars=estimate_prompt_chars,
        config=config,
        workspace_id=workspace_id,
        key_allowlist=key_allowlist,
        country_gate=country_gate,
        model_provider=model_provider,
    )
    if sponsorship is not None:
        model = sponsorship.model
        estimate_max_output_tokens = output_tokens_held(sponsorship, estimate_max_output_tokens)
    allows_model = await model_access_check(
        db, config, workspace_id, user_id, model, allow_policy=requested_model == model
    )
    # A policy name, or a catalog ID with several offerings, resolves to a plan.
    # Everything below keys on the plan's head candidate, as it would on a plain model.
    prices = get_request_prices(db, organization_id)
    plan = await _compile_request_plan(
        adapter=adapter,
        db=db,
        log_writer=log_writer,
        config=config,
        model=model,
        user_id=user_id,
        api_key=api_key,
        allowlist=key_allowlist,
        endpoint=adapter.endpoint,
        started_at=started_at,
        routing_signal=routing_signal,
        workspace_id=workspace_id,
        request_id=request_id,
        tags=tags,
        safety_identifier=upstream_user,
        country_gate=country_gate,
        allows_candidate=allows_model,
    )
    if plan is not None and AutomaticRouter.accepts(plan, model, config.automatic_routing):
        automatic_router = get_automatic_router(raw_request)
        costs = await prices.estimate_candidates(
            [(candidate.instance, candidate.model) for candidate in plan.attempts],
            partial(
                estimate_cost,
                prompt_chars=estimate_prompt_chars,
                max_output_tokens=estimate_max_output_tokens,
                default_output_tokens=config.budget_estimate_default_output_tokens,
                cache_write_ttl=estimate_cache_write_ttl,
                facts=price_facts,
            ),
        )
        signal = routing_signal() if routing_signal is not None else RoutingSignal()
        plan = automatic_router.rank(
            plan,
            settings=config.automatic_routing,
            costs=costs,
            scope=f"{workspace_id}:{user_id}:{api_key_id}:{adapter.endpoint}",
            organization=str(organization_id or workspace_id),
            anchor=_session_anchor(model, session, signal),
            region=preferred_region(config.automatic_routing, raw_request.headers),
            mode=f"{adapter.endpoint}:{'stream' if streaming else 'completion'}",
            own=organization_offerings(workspace_id=workspace_id, organization_id=organization_id),
            tenant=str(workspace_id),
        )
        if plan.automatic is not None:
            on_request_finished(raw_request, plan.automatic.close)
    if plan is not None:
        head = plan.head
        gate_instance, gate_impl, gate_model = head.instance, head.provider, head.model
        resolved_provider = ResolvedProvider(
            instance=head.instance,
            provider=head.provider,
            model=head.model,
            kwargs=head.kwargs,
            alias=head.display_model,
        )
    else:
        try:
            resolved = resolve_provider_selector(
                config, model, user_id, workspace_id=workspace_id, owned_endpoints=True
            )
            gate_instance, gate_impl, gate_model = resolved.instance, resolved.provider, resolved.model
            # Reused by the route handler for dispatch (see `RequestContext.resolved_provider`)
            # instead of calling `resolve_provider_selector` a second time.
            resolved_provider = resolved
        except (ValueError, AnyLLMError):
            gate_instance, gate_impl, gate_model = None, None, model

    if gate_instance is not None and not allows_model(f"{gate_instance}:{gate_model}"):
        denied = policy_only_error()
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=gate_model,
            requested_model=requested_model,
            provider=gate_instance,
            endpoint=adapter.endpoint,
            detail=str(denied.detail),
            status_code=denied.status_code,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
            safety_identifier=upstream_user,
        )
        raise adapter.error(
            denied.status_code, str(denied.detail), ErrorKind.PERMISSION, headers=dict(denied.headers or {})
        )

    # Model access control (per key). None = unrestricted; a
    # non-null list restricts. Master-key callers have api_key None, so the
    # allow-list is None and this is skipped.
    # A key with no list of its own inherits its user's default here, and a
    # ``SessionPrincipal`` carries that same user default (it holds no key to
    # narrow it with). (Resolved above, before the plan compile, which needs it.)
    key_refusal = key_model_refusal(
        key_allowlist,
        f"{gate_instance}:{gate_model}" if gate_instance is not None else None,
        selector=model,
    )
    if key_refusal is not None:
        # Nothing is reserved yet (the reservation is taken below), so there
        # is no refund to do before recording the drop.
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=gate_model,
            requested_model=requested_model,
            provider=gate_instance,
            endpoint=adapter.endpoint,
            detail=key_refusal.detail,
            status_code=key_refusal.status_code,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
            safety_identifier=upstream_user,
        )
        raise adapter.error(
            key_refusal.status_code,
            key_refusal.detail,
            ErrorKind.from_status(key_refusal.status_code),
            headers=error_headers(key_refusal.code),
        )

    # Organization-scoped model restriction (otari#643): the org key
    # resolved for this workspace+provider may narrow which models it
    # serves. The caller's own endpoint never reaches one, and is held only to
    # the workspace's zero data retention requirement.
    if gate_instance is not None and gate_impl is not None:
        refusal = (
            owned_endpoint_refusal(workspace_id, selector=model)
            if resolved_provider is not None and resolved_provider.owned_endpoint is not None
            else organization_key_refusal(
                config,
                workspace_id,
                gate_instance,
                gate_impl.value,
                gate_model,
                selector=model,
                through_alias=resolved_provider is not None and resolved_provider.alias is not None,
            )
        )
        if refusal is not None:
            await log_gateway_rejection(
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                user_id=user_id,
                model=gate_model,
                requested_model=requested_model,
                provider=gate_instance,
                endpoint=adapter.endpoint,
                detail=refusal.detail,
                status_code=refusal.status_code,
                started_at=started_at,
                request_id=request_id,
                tags=tags,
                safety_identifier=upstream_user,
            )
            kind = ErrorKind.NOT_FOUND if refusal.status_code == status.HTTP_404_NOT_FOUND else ErrorKind.PERMISSION
            raise adapter.error(refusal.status_code, refusal.detail, kind, headers=error_headers(refusal.code))

    candidates = (
        [f"{attempt.instance}:{attempt.model}" for attempt in plan.attempts]
        if plan is not None
        else [f"{gate_instance}:{gate_model}"]
        if gate_instance is not None
        else []
    )
    wrong_type = not_chat_detail(config, cached_models_dev_catalog(), candidates, model)
    if wrong_type is not None:
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=gate_model,
            requested_model=requested_model,
            provider=gate_instance,
            endpoint=adapter.endpoint,
            detail=wrong_type,
            status_code=status.HTTP_400_BAD_REQUEST,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
            safety_identifier=upstream_user,
        )
        raise adapter.error(
            status.HTTP_400_BAD_REQUEST,
            wrong_type,
            ErrorKind.INVALID_REQUEST,
            headers=error_headers(WRONG_MODEL_TYPE),
        )

    # A plan dropped such candidates when it compiled; a plain model is refused here.
    try:
        if gate_instance is not None:
            ensure_provider_country(config, country_gate, gate_instance)
    except CountryNotServedError as exc:
        detail = exc.gate.refusal_detail(model)
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=gate_model,
            requested_model=requested_model,
            provider=gate_instance,
            endpoint=adapter.endpoint,
            detail=detail,
            status_code=status.HTTP_403_FORBIDDEN,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
            safety_identifier=upstream_user,
        )
        raise _country_refusal(adapter, detail) from exc

    if idempotency is not None and session_principal is None:
        try:
            await _admit_idempotent(idempotency, adapter, user_id=user_id, api_key_id=api_key_id)
        except HTTPException as exc:
            # Only a blocked user is logged: usage_logs.user_id is a foreign key, so an unknown user cannot be.
            if exc.status_code == status.HTTP_403_FORBIDDEN:
                await log_gateway_rejection(
                    db=db,
                    log_writer=log_writer,
                    api_key_id=api_key_id,
                    user_id=user_id,
                    model=gate_model,
                    requested_model=requested_model,
                    provider=gate_instance,
                    endpoint=adapter.endpoint,
                    detail=str(exc.detail),
                    status_code=exc.status_code,
                    started_at=started_at,
                    request_id=request_id,
                    tags=tags,
                    safety_identifier=upstream_user,
                )
            raise

    gate_resolved = await prices.resolve(db, gate_instance, gate_model)
    gate_pricing = gate_resolved.pricing if gate_resolved is not None else None
    # Captured so a fallover can reprice against a different candidate; see
    # `top_up_reservation_for_attempt`.
    estimate_inputs = _with_candidate_limits(
        EstimateInputs(
            prompt_chars=estimate_prompt_chars,
            max_output_tokens=estimate_max_output_tokens,
            default_output_tokens=config.budget_estimate_default_output_tokens,
            cache_write_ttl=estimate_cache_write_ttl,
            facts=price_facts,
            choices=estimate_choices,
            stored_context_tokens=config.budget_estimate_stored_context_tokens if estimate_stored_context else None,
        ),
        config,
        gate_instance,
        gate_model,
        organization_id,
        gate_impl.value if gate_impl is not None else None,
    )
    estimate = estimate_inputs.estimate(gate_pricing)
    # The same two figures the estimate is priced from, summed, for the token
    # ceiling's hold. A budget with no token cap ignores it.
    estimated_tokens = estimate_inputs.estimated_tokens()
    # A key flagged exclude_from_budget logs its cost and is never reserved, reconciled into users.spend, or gated.
    # A master-key caller has no API key and stays on the enforced path. A request to the caller's own endpoint
    # is exempt too, its owner paying the upstream; a routing plan never resolves one, so no fallover leaves it.
    budget_exempt = (api_key is not None and api_key.exclude_from_budget) or (
        resolved_provider is not None and resolved_provider.owned_endpoint is not None
    )
    # Before the rate limit and the reservation, so a read that fails or never finishes holds nothing to give back,
    # and before normalization, so the content is what the client sent and not an attachment rendered as text.
    capture = (
        await routed_trace_content(raw_request, uow, db, config, workspace_id, user_id)
        if turn is not None and asks_to_keep_trace_content(raw_request) and config.trace_capture_enabled
        else None
    )
    content = (
        read_turn_content(turn, tool_output=capture.tool_output) if turn is not None and capture is not None else None
    )
    # Before the reservation, so a request the rules refuse holds no budget to refund.
    rate_limit_grant = await admit_rate_limit_rules(
        raw_request,
        key_id=api_key.id if api_key is not None else None,
        user_id=user_id,
        estimated_tokens=estimate_inputs.quota_tokens(),
        budget_limits=None if budget_exempt else await _budget_minute_limits(uow, db, user_id, config.budget_strategy),
    ) or open_rate_limit_grant(raw_request)
    key_refusal_hint = _key_refusal_hint(api_key, config)
    # Reserve first so user/blocked/budget rejections (404/403) take
    # precedence over the missing-pricing rejection (402); refund if we
    # then reject for missing pricing.
    try:
        while True:
            try:
                reservation = await reserve_budget(
                    db,
                    user_id,
                    estimate,
                    model=gate_model,
                    pricing_provider=gate_instance,
                    estimated_tokens=estimated_tokens,
                    strategy=config.budget_strategy,
                    counts_toward_budget=not budget_exempt,
                    scope=BudgetScopeRequest(
                        api_key=api_key,
                        # A pinned region is held to its provider's ceilings.
                        provider_instance=HostedRegionIndex.parent_of(gate_instance) or gate_instance
                        if gate_instance is not None
                        else None,
                        workspace_id=workspace_id,
                    ),
                    organization_id=organization_id,
                    # A free row whose rules price this request is held to the dollar budget.
                    model_is_free=is_free_pricing(gate_pricing) and estimate == 0,
                    reservation_ttl_sec=config.budget_reservation_ttl_sec,
                    reserved_output_tokens=estimate_inputs.get_reserved_output_tokens(gate_pricing),
                    key_refusal_hint=key_refusal_hint,
                )
                reservation.key_refusal_hint = key_refusal_hint
                break
            except HTTPException as budget_refusal:
                if plan is None or plan.automatic is None or error_code_of(budget_refusal.headers) != BUDGET_EXCEEDED:
                    raise
                plan.automatic.forget(plan.head)
                if len(plan.attempts) == 1:
                    raise
                # A refused reserve leaves no hold. Try the next offering at its full price.
                plan = replace(
                    plan,
                    attempts=[
                        replace(a, position=i, selection_reason="catalog" if i == 1 else "on_failure")
                        for i, a in enumerate(plan.attempts[1:], 1)
                    ],
                )
                head = plan.head
                gate_instance, gate_impl, gate_model = head.instance, head.provider, head.model
                resolved_provider = ResolvedProvider(
                    instance=head.instance,
                    provider=head.provider,
                    model=head.model,
                    kwargs=head.kwargs,
                    alias=head.display_model,
                )
                gate_resolved = await prices.resolve(db, gate_instance, gate_model)
                gate_pricing = gate_resolved.pricing if gate_resolved is not None else None
                # The new head may serve a different output limit, and that is what it is held at.
                estimate_inputs = _with_candidate_limits(
                    estimate_inputs,
                    config,
                    gate_instance,
                    gate_model,
                    organization_id,
                    gate_impl.value if gate_impl is not None else None,
                )
                estimate = estimate_inputs.estimate(gate_pricing)
                # The replacement serves its own output limit, so its token hold is its own too.
                estimated_tokens = estimate_inputs.estimated_tokens()
    except HTTPException as exc:
        # A blocked or over-budget user is refused inside reserve_budget,
        # which reserves nothing on the paths that raise, so there is no
        # refund to do before recording the drop. The 404 for an unknown user
        # is skipped: usage_logs.user_id is a foreign key to users, so a row
        # naming a user that does not exist could not be inserted.
        if exc.status_code != status.HTTP_404_NOT_FOUND:
            await log_gateway_rejection(
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                user_id=user_id,
                model=gate_model,
                requested_model=requested_model,
                provider=gate_instance,
                endpoint=adapter.endpoint,
                detail=str(exc.detail),
                status_code=exc.status_code,
                started_at=started_at,
                request_id=request_id,
                tags=tags,
                safety_identifier=upstream_user,
            )
        raise
    unresolved = unresolved_model_refusal(gate_instance, selector=model)
    if unresolved is not None:
        await refund_reservation(db, reservation)
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=gate_model,
            requested_model=requested_model,
            provider=None,
            endpoint=adapter.endpoint,
            detail=unresolved.detail,
            status_code=unresolved.status_code,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
            safety_identifier=upstream_user,
        )
        raise adapter.error(
            unresolved.status_code,
            unresolved.detail,
            ErrorKind.from_status(unresolved.status_code),
            headers=error_headers(unresolved.code),
        )
    # require_pricing refuses a request we cannot price, because we then cannot debit
    # it, unless a later candidate is priced: the walk skips to it, so it is held at
    # that candidate's rate. A budget-exempt key is never debited, so the gate does
    # not apply: the call proceeds and logs cost=null when unpriced.
    refuse_unpriced = False
    if not budget_exempt and pricing_required_but_missing(gate_pricing, require_pricing=config.require_pricing):
        try:
            admitting = await _first_priced_later_candidate(db, prices, plan, require_pricing=config.require_pricing)
            refuse_unpriced = admitting is None
            if admitting is not None:
                await _hold_at_admitting_candidate(
                    uow, db, prices, reservation, estimate_inputs, config, organization_id, *admitting
                )
        except HTTPException as exc:
            await refund_reservation(db, reservation)
            await log_gateway_rejection(
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                user_id=user_id,
                model=gate_model,
                requested_model=requested_model,
                provider=gate_instance,
                endpoint=adapter.endpoint,
                detail=str(exc.detail),
                status_code=exc.status_code,
                started_at=started_at,
                request_id=request_id,
                tags=tags,
                safety_identifier=upstream_user,
            )
            raise
        except _UNUSABLE_SESSION_ERRORS:
            # The hold is committed, and a failed or interrupted statement leaves the session unusable
            # for its release, so the transaction is rolled back first.
            try:
                await uow.abandon()
            finally:
                with contextlib.suppress(*DATABASE_ERRORS):
                    await refund_reservation(db, reservation)
            raise
        except BaseException:
            # The hold is placed, and nothing after this would release it.
            await refund_reservation(db, reservation)
            raise
    if refuse_unpriced:
        await refund_reservation(db, reservation)
        refusal = await unpriced_model_refusal(
            config,
            model,
            resolved_provider,
            plan=plan,
            hosted=model_provider,
            organization_id=organization_id,
            unit=gate_pricing.unit if gate_pricing is not None else None,
        )
        if refusal.code == PRICING_REQUIRED:
            logger.warning(
                "Rejected a request for model '%s' with 402: no pricing is configured and require_pricing is on", model
            )
        # Record the rejection after the refund, so an operator who flipped
        # require_pricing on can see that live traffic is being dropped.
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=gate_model,
            requested_model=requested_model,
            provider=gate_instance,
            endpoint=adapter.endpoint,
            detail=refusal.detail,
            status_code=refusal.status_code,
            started_at=started_at,
            request_id=request_id,
            tags=tags,
            safety_identifier=upstream_user,
        )
        raise adapter.error(
            refusal.status_code,
            refusal.detail,
            ErrorKind.INVALID_REQUEST
            if refusal.code == PRICING_REQUIRED
            else ErrorKind.from_status(refusal.status_code),
            headers=error_headers(refusal.code),
        )

    # Resolve uploaded attachments only once the request is authorized
    # (user exists, not blocked, within budget, pricing OK). Done after the
    # budget gate so a blocked/over-budget user can't trigger extraction or
    # vision side-calls. Attachments may expand the prompt (extracted
    # document text, image captions), so top up the reservation to the
    # post-normalization size; the top-up rejects if it no longer fits.
    # Refund on any failure in this setup phase, which the downstream
    # provider-call settlement does not cover.
    # The workspace's code-execution policy, read once here so one decision
    # says whether an attachment is staged for the sandbox and, at admission,
    # who runs the code. Only a request declaring code execution on a
    # deployment with a sandbox has anything to decide. The estimate is
    # already reserved, so a read that fails releases it before propagating.
    if config.sandbox_configured() and declares_code_execution(declared.tools):
        try:
            code_execution_policy = await code_execution_policies.for_request(workspace_id)
        except Exception:
            await refund_reservation(db, reservation)
            raise
        code_execution_policy_loaded = True

    if normalize_messages is not None:

        async def _hosted_credential() -> ResolvedCredential | None:
            # The rung ``_serve_from_hosted_credential`` adds at dispatch, which a routed chain does not take.
            if gate_instance is None or (plan is not None and len(plan.attempts) > 1):
                return None
            hosted = await hosted_credential_for(
                model_provider,
                organization_id=organization_id,
                workspace_id=workspace_id,
                provider=gate_instance,
                model=gate_model,
            )
            if hosted is None:
                return None
            # Before an attachment is uploaded on it, as dispatch would refuse it after.
            hosted = await ensure_hosted_country(country_gate, hosted)
            if hosted.api_key is None or not allows_model(f"{hosted.response_provider}:{gate_model}"):
                return None
            return ResolvedCredential(
                api_key=hosted.api_key, api_base=hosted.api_base, client_args=dict(hosted.client_args or {})
            )

        vision_user_id: str = user_id

        async def _bill_vision_spent(usage: CompletionUsage | None) -> None:
            """Bill the describe side-calls normalization made, which ran and are owed whatever follows."""
            if usage is None:
                return
            await _bill_vision_side_call(
                db=db,
                log_writer=log_writer,
                config=config,
                api_key_id=api_key_id,
                user_id=vision_user_id,
                endpoint=adapter.endpoint,
                usage=usage,
                counts_toward_budget=not budget_exempt,
                request_id=request_id,
                tags=tags,
                source_label=_session_trace_id(session, workspace_id, user_id, api_key_id),
                safety_identifier=upstream_user,
                started=price_facts.at,
            )

        try:
            # The caller's own workspace, not the resolved one: the key's for
            # a keyed request, the session's for a Playground one, and None
            # only for the master key, which has no key and resolves to the
            # default workspace, where narrowing would hide an operator's own
            # file references. The files service reads None as "every
            # workspace", matching the /api/v1/files routes.
            target = NormalizationTarget(
                file_user_id=user_id,
                may_read_files=may_read_files(api_key),
                provider=gate_impl,
                model=gate_model,
                instance=gate_instance,
                file_workspace_id=_caller_workspace_id(api_key, session_principal),
                credential_workspace_id=workspace_id,
                workspace_executor=(code_execution_policy.executor if code_execution_policy is not None else None),
                candidate_providers=(
                    tuple(attempt.provider for attempt in plan.attempts) if plan is not None else (gate_impl,)
                ),
                upstream_user=upstream_user,
                hosted_credential=_hosted_credential,
                country_gate=country_gate,
            )
            try:
                post_chars, vision_usage = await normalize_messages(target)
            except BaseException:
                # The describe calls that ran are owed whatever failed after them. The commit runs to
                # its end even when the request is dropped during it, so the row and its spend agree.
                try:
                    await run_to_completion(_bill_vision_spent(target.vision_spend.usage()))
                except DATABASE_ERRORS as billing_error:
                    logger.error(
                        "Could not bill the vision describe calls of a request whose normalization failed: %s",
                        describe_database_error(billing_error),
                    )
                    # The failed statement aborts the transaction, which would fail the outer
                    # refund. The reservation is already committed, so none of it goes.
                    await db.rollback()
                except Exception:
                    logger.exception("Could not bill the vision describe calls of a request whose normalization failed")
                raise
            # Before the reservation top-up, whose 402 refunds only the main reservation. Shielded: the
            # describe row is already out, so a drop mid-commit must not leave its spend uncharged.
            await run_to_completion(_bill_vision_spent(vision_usage))
            # Attachments expanded the payload, so the stored inputs must
            # follow or a later fallover would reprice against the pre-
            # normalization size.
            estimate_inputs = replace(estimate_inputs, prompt_chars=post_chars)
            post_estimate = estimate_inputs.estimate(gate_pricing)
            post_estimated_tokens = estimate_inputs.estimated_tokens()
            if post_estimate > estimate or post_estimated_tokens > estimated_tokens:
                await increase_reservation(
                    db,
                    reservation,
                    estimate=post_estimate,
                    tokens=post_estimated_tokens,
                    model=model,
                    strategy=config.budget_strategy,
                )
        except HTTPException:
            await refund_reservation(db, reservation)
            raise
        except asyncio.CancelledError:
            # A client that disconnects during an attachment upload, which can run for minutes.
            await refund_reservation(db, reservation)
            raise
        except TenancyError as exc:
            await refund_reservation(db, reservation)
            raise domain_error(adapter, exc) from exc
        except CountryNotServedError as exc:
            await refund_reservation(db, reservation)
            detail = exc.gate.refusal_detail(model)
            await log_gateway_rejection(
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                user_id=user_id,
                model=gate_model,
                requested_model=requested_model,
                provider=gate_instance,
                endpoint=adapter.endpoint,
                detail=detail,
                status_code=status.HTTP_403_FORBIDDEN,
                started_at=started_at,
                request_id=request_id,
                tags=tags,
                safety_identifier=upstream_user,
            )
            raise _country_refusal(adapter, detail) from exc
        except Exception as exc:
            await refund_reservation(db, reservation)
            logger.error("Request setup failed after reservation: %s", exc)
            raise adapter.error(
                500,
                "Failed to process request attachments",
                ErrorKind.API,
            ) from exc

    # The request is authorized and about to be dispatched, so from here until the
    # response has been fully sent it is genuinely in flight and the activity log
    # can show it as such. Registered after the budget, access and model-resolution
    # gates rather than at the top of the preamble: a request refused by one of
    # those was never in progress, and it already leaves a usage row of its own. The
    # caller-facing checks that run after this (`prepare_gateway_tools`: input
    # guardrails, MCP id resolution, tool opt-ins) do list the request while they
    # run, which is honest, since each of them can make a network call of its own.
    # `model` and `provider` are the pair the
    # usage row will carry (the resolved target, not the caller's selector and not
    # the display alias), so a request does not appear to change model at the moment
    # it settles. The raw selector is the fallback for a selector the gate could not parse.
    track_request(
        raw_request,
        endpoint=adapter.endpoint,
        model=resolved_provider.model if resolved_provider else model,
        provider=resolved_provider.instance if resolved_provider else None,
        user_id=user_id,
        api_key_id=api_key_id,
        policy_name=plan.policy_name if plan else None,
    )

    # Opened beside the in-flight entry, for the same requests, and closed by the
    # trace middleware once the response is sent.
    trace: RequestTrace | None = None
    if config.trace_capture_enabled:
        sender = RequestClient.of(raw_request.headers)
        trace = RequestTrace(
            session=session,
            harness=sender.harness,
            client_language=sender.language,
            client_version=sender.version,
            turn=turn,
            context=context_of(context),
            content=content,
            content_generation=capture.generation if capture is not None else None,
            keep_tool_output=capture is not None and capture.tool_output,
            subagent=is_subagent(raw_request.headers),
            request_id=request_id,
            workspace_id=workspace_id,
            user_id=user_id,
            api_key_id=api_key_id,
            endpoint=adapter.endpoint,
            started_at=datetime.now(UTC) - timedelta(seconds=time.monotonic() - started_at),
            max_spans=config.trace_max_spans_per_request,
        )
        begin_request_trace(raw_request, trace)

    if rate_limit_grant is not None:
        rate_limit_grant.hand_over()
    return RequestContext(
        config=config,
        db=db,
        uow=uow,
        log_writer=log_writer,
        unavailable_model_reporter=unavailable_model_reporter,
        code_execution_policy=code_execution_policy,
        code_execution_policy_loaded=code_execution_policy_loaded,
        api_key_id=api_key_id,
        user_id=user_id,
        rate_limit_info=rate_limit_info,
        rate_limit_grant=rate_limit_grant,
        reservation=reservation,
        started_at=started_at,
        workspace_id=workspace_id,
        resolved_provider=resolved_provider,
        plan=plan,
        estimate_inputs=estimate_inputs,
        prices=prices,
        price_facts=price_facts,
        request_group_id=request_id if plan is not None else None,
        organization_id=organization_id,
        request_id=request_id,
        end_user_budget_id=end_user_budget_id,
        tags=tags,
        upstream_user=upstream_user,
        country_gate=country_gate,
        trace=trace,
        source_label=_session_trace_id(session, workspace_id, user_id, api_key_id),
        api_key=api_key,
        session=session_principal is not None,
        requested_model=requested_model,
        sponsorship=sponsorship,
        allows_model=allows_model,
    )


# ---------------------------------------------------------------------------
# Gateway-managed tools (guardrails, MCP, sandbox, web_search)
# ---------------------------------------------------------------------------


class ToolContext:
    """Resolved gateway-tool configuration for one request."""

    def __init__(
        self,
        *,
        mcp_server_configs: list[McpServerConfig] | None,
        mcp_sign_in: Sequence[McpSignInNeeded] = (),
        use_sandbox: bool,
        sandbox_tool_entry: dict[str, Any] | None,
        code_execution_port: CodeExecutionPort | None,
        sandbox_exec_timeout_s: int | None = None,
        sandbox_session_image: str | None = None,
        sandbox_allowed_tools: frozenset[str] | None = None,
        sandbox_container_lease: ContainerLease | None = None,
        sandbox_containers: SandboxContainerRegistry | None = None,
        web: AdmittedWebTools | None = None,
        remaining_user_tools: list[dict[str, Any]] | None,
        max_tool_iterations: int,
        tools_header: str | None,
        trace: RequestTrace | None = None,
        config: GatewayConfig,
        sandbox_files: SandboxFileBridge | None = None,
        shared: SharedToolUse | None = None,
        web_provider_client: httpx.AsyncClient | None = None,
        guardrails: RequestGuardrails | None = None,
        workspace_id: uuid.UUID | None = None,
        output_cap: int | None = None,
    ) -> None:
        self.config = config
        # The most output tokens any dispatch of the request may ask for, which the billing port's terms set;
        # ``None`` for a request on no terms.
        self.output_cap = output_cap
        # The request's workspace, which a sign-in link names so the sign-in starts from it.
        self.workspace_id = workspace_id
        # The request's guardrails, which the gateway's tools and the answer pass
        # through; None where the request runs none.
        self.guardrails = guardrails
        self.mcp_server_configs = mcp_server_configs
        # The per-user servers the loop offers a sign-in link for instead of opening.
        self.mcp_sign_in = tuple(mcp_sign_in)
        self.use_sandbox = use_sandbox
        # The uploads a sandbox session is seeded with, and the store the outputs
        # of Otari's or a provider's sandbox land in. None when files are disabled.
        self.sandbox_files = sandbox_files
        self.sandbox_tool_entry = sandbox_tool_entry
        # The adapter that runs this request's code, resolved from the container
        # by the route. None outside a request, where nothing opens a sandbox.
        self.code_execution_port = code_execution_port
        # The execution budget one sandbox call gets. A workspace policy may only
        # lower it, so the deployment's default is the ceiling rather than a value
        # a policy replaces.
        self.sandbox_timeout_s = min(DEFAULT_EXEC_TIMEOUT_S, float(sandbox_exec_timeout_s or DEFAULT_EXEC_TIMEOUT_S))
        # The image the sandbox session is leased against (the workspace's pin,
        # else the deployment's, else nothing) and the tool kinds the backend may
        # expose (None for "whatever it serves"). Both are resolved at admission,
        # where the request's session is live, and read again at dispatch.
        self.sandbox_session_image = sandbox_session_image
        self.sandbox_allowed_tools = sandbox_allowed_tools
        # The lease the request asked to resume, already checked against the
        # caller at admission, and the registry that holds the session past the
        # request. ``container_lease`` is what the request ends up holding, set
        # by the backend when its session opens, and is what the response reports.
        self.sandbox_container_lease = sandbox_container_lease
        self.sandbox_containers = sandbox_containers
        self.container_lease: ContainerLease | None = None
        # The managed web tools admitted for the request, and what runs them.
        self.web = web if web is not None else NO_WEB_TOOLS
        # The app's client, which a provider fetch instance is called through. None outside
        # a route, where a provider opens its own for each call.
        self.web_provider_client = web_provider_client
        self.remaining_user_tools = remaining_user_tools
        self.max_tool_iterations = max_tool_iterations
        self.tools_header = tools_header
        # One tally per request, handed to whichever backend runs. It lives here
        # rather than on the backend because the streaming path tears the backend
        # down while the response is still settling (``_eager_backend_stream``'s
        # ``finally`` runs during stream exhaustion, and ``streaming_generator``
        # only awaits ``on_complete`` afterwards), and because a multi-attempt
        # request shares one tally across attempts: every executed call was paid
        # for, whether or not its attempt won. ``shared`` is what the same request's
        # other attempts spend, where they are dispatched with tools of their own.
        if shared is None:
            caps = _tool_use_caps(self.web_search_tool_entry, self.web_fetch_tool_entry)
            web_call_cap = WebToolCallCap(effective_web_search_max_calls(config))
            web_tools = _web_tool_names(self.web_search_tool_entry, self.web_fetch_tool_entry)
            shared = SharedToolUse(
                use_budget=_request_use_budget(caps, web_tools=web_tools, web_call_cap=web_call_cap),
                web_call_cap=web_call_cap,
            )
        self.tally: ToolUsageTally = shared.tally
        self.rounds: LoopRounds = shared.rounds
        # The request's trace, handed to each backend beside the tally for the same reasons.
        self.trace = trace
        # Successful calls spend the caller's caps across all routing attempts.
        self.use_budget: ToolUseBudget | None = shared.use_budget
        # Holds each tool-loop round after the first on the request's budgets.
        self.round_gate: ReservationRoundGate | None = shared.round_gate
        # Search and Fetch share the deployment's ``web_search_max_calls`` across routing attempts.
        self.web_call_cap: WebToolCallCap = shared.web_call_cap
        # Each candidate's tools by its provider and model, where the request's candidates are not all dispatched alike.
        self.candidate_variants: dict[tuple[str | None, str | None], CandidateVariant] = {}
        # The built-in tool names no MCP server may expose: those any attempt of the request runs here.
        self.reserved_tool_names: frozenset[str] = frozenset(self.declared_gateway_tools)

    def for_candidate(self, provider: str | None, model: str | None) -> ToolContext:
        """The tools the candidate on ``provider`` and ``model`` is dispatched with: these, or its variant's.

        Raises:
            CandidateCannotServe: the candidate's tools were refused.
        """
        variant = self.candidate_variants.get((provider, model))
        if variant is None:
            return self
        if isinstance(variant.tools, HTTPException):
            raise CandidateCannotServe(variant.tools)
        return variant.tools

    def request_fields_for(
        self, provider: str | None, model: str | None, base_fields: dict[str, Any]
    ) -> dict[str, Any]:
        """What the candidate on ``provider`` and ``model`` is sent: ``base_fields``, or its variant's own.

        Raises:
            CandidateCannotServe: as :meth:`for_candidate` does.
        """
        if self.for_candidate(provider, model) is self:
            return base_fields
        request_fields = self.candidate_variants[(provider, model)].request_fields
        assert request_fields is not None  # built by ``build_request_fields`` before any candidate is dispatched
        return request_fields

    def build_request_fields(self, build: Callable[[ToolContext], dict[str, Any]]) -> dict[str, Any]:
        """The request fields ``build`` makes from these tools, building each other variant's beside them."""
        for variant in {id(variant): variant for variant in self.candidate_variants.values()}.values():
            if isinstance(variant.tools, ToolContext) and variant.tools is not self:
                variant.request_fields = build(variant.tools)
        return build(self)

    def build_sandbox_backend(self) -> SandboxBackend:
        """The one place a ``SandboxBackend`` is constructed for this request.

        Three call sites open one (non-streaming dispatch, the eager-open stream,
        and the fallback-walking stream), and each needs every value resolved at
        admission. Spelling the argument list once is not tidiness: it was
        spelled three times, a fourth field was added to two of them, and the
        third silently kept sending the old session body.
        """
        assert self.code_execution_port is not None  # use_sandbox implies the route resolved one
        return SandboxBackend(
            port=self.code_execution_port,
            purpose_hint=_resolve_sandbox_purpose_hint(self.sandbox_tool_entry, self.config),
            timeout_s=self.sandbox_timeout_s,
            # The tool loop's iteration cap, which is what the backend sizes the
            # session lease from: it bounds rounds rather than calls, so the
            # backend widens it (``_CALLS_PER_ROUND_ALLOWANCE``) rather than
            # taking it as the number of executions a request can make.
            max_executions=self.max_tool_iterations,
            image=self.sandbox_session_image,
            allowed_tools=self.sandbox_allowed_tools,
            tally=self.tally,
            trace=self.trace,
            files=self.sandbox_files,
            container=self.sandbox_container_lease,
            containers=self.sandbox_containers,
            on_lease=self._note_container_lease,
        )

    def _note_container_lease(self, lease: ContainerLease) -> None:
        self.container_lease = lease

    async def forget_container(self) -> None:
        """Drop the lease this request tried to resume, once the provider said it is gone."""
        if self.sandbox_containers is None or self.sandbox_container_lease is None:
            return
        try:
            await self.sandbox_containers.forget(self.sandbox_container_lease.container_id)
        except Exception:  # noqa: BLE001 - the next resume refuses it anyway
            logger.warning("could not drop gone container %s", self.sandbox_container_lease.container_id, exc_info=True)

    @property
    def tools_extracted(self) -> bool:
        return (
            self.sandbox_tool_entry is not None
            or self.web_search_tool_entry is not None
            or self.web_fetch_tool_entry is not None
        )

    @property
    def web_search_declared_name(self) -> str | None:
        """The ``name`` the caller gave its web-search declaration, if any.

        Used to retarget a forced ``tool_choice`` onto the backend's canonical tool
        name. ``None`` when no web-search entry was extracted or it carried no name.
        """
        name = (self.web_search_tool_entry or {}).get("name")
        return name if isinstance(name, str) and name else None

    @property
    def declared_gateway_tools(self) -> dict[str, dict[str, Any] | None]:
        """Each built-in tool this request runs, by name, with the caller's declaration of it."""
        declared = {
            WEB_SEARCH_TOOL_NAME: (self.web_search_tool_entry, self.use_web_search),
            WEB_FETCH_TOOL_NAME: (self.web_fetch_tool_entry, self.use_web_fetch),
            CODE_EXECUTION_TOOL_NAME: (self.sandbox_tool_entry, self.use_sandbox),
        }
        return {name: entry for name, (entry, in_use) in declared.items() if in_use}

    def native_tools(self, dialect: Dialect) -> frozenset[str]:
        """The built-in tools this request announces in ``dialect``'s own server-tool vocabulary.

        A caller who declared a tool in a provider's words is owed that provider's
        items back, and each tool's registry entry decides whether its declaration
        asks for them.
        """
        return frozenset(
            name
            for name, entry in self.declared_gateway_tools.items()
            if (rendering := native_rendering(name, dialect)) is not None and rendering.declared(entry)
        )

    @property
    def use_web_search(self) -> bool:
        return self.web.search_tool_entry is not None

    @property
    def web_search_tool_entry(self) -> dict[str, Any] | None:
        """The search declaration as the workspace's policy narrowed it."""
        return self.web.search_tool_entry

    @property
    def use_web_fetch(self) -> bool:
        return self.web.fetch_tool_entry is not None

    @property
    def web_fetch_tool_entry(self) -> dict[str, Any] | None:
        return self.web.fetch_tool_entry

    @property
    def web_fetch_policy(self) -> DomainPolicy:
        return self.web.fetch_policy

    @property
    def use_tool_loop(self) -> bool:
        return (
            bool(self.mcp_server_configs)
            or bool(self.mcp_sign_in)
            or self.use_sandbox
            or self.use_web_search
            or self.use_web_fetch
        )

    def build_web_backends(self) -> Sequence[WebSearchBackend | WebFetchBackend]:
        """Build the request's web tool backends.

        The search and fetch backends are members of the request's pool, sharing
        its call allowance. A request that declared only the fetch tool gets the
        fetch backend alone, on the instance its admission resolved.
        """
        search_tool_entry = self.web_search_tool_entry or {}
        return build_web_search_backends(
            self.config,
            self.web.in_loop_search,
            search_tool_entry=search_tool_entry,
            fetch=self.web.fetch,
            fetch_policy=self.web_fetch_policy,
            cap=self.web_call_cap,
            purpose_hint=_resolve_web_search_purpose_hint(search_tool_entry, self.config),
            web_provider_client=self.web_provider_client,
            tally=self.tally,
            trace=self.trace,
        )


@dataclass
class SharedToolUse:
    """What every attempt of one request spends together, whichever tools each is dispatched with."""

    tally: ToolUsageTally = field(default_factory=ToolUsageTally)
    # The rounds a streaming tool loop answered, which a request abandoned mid-loop still owes.
    rounds: LoopRounds = field(default_factory=LoopRounds)
    use_budget: ToolUseBudget | None = None
    round_gate: ReservationRoundGate | None = None
    # Sized by the deployment's ``web_search_max_calls`` when the request is admitted.
    web_call_cap: WebToolCallCap = field(kw_only=True)


def _tool_use_caps(search_entry: dict[str, Any] | None, fetch_entry: dict[str, Any] | None) -> dict[str, int]:
    """The ``max_uses`` caps the caller's declarations set, by tool name.

    A cap of ``0`` refuses every call; reading it as uncapped would answer a spend
    limit with unlimited spend.
    """
    caps = (
        (WEB_SEARCH_TOOL_NAME, read_web_search_max_uses(search_entry)),
        (WEB_FETCH_TOOL_NAME, read_web_fetch_max_uses(fetch_entry)),
    )
    return {name: cap for name, cap in caps if cap is not None}


def _web_tool_names(search_entry: dict[str, Any] | None, fetch_entry: dict[str, Any] | None) -> frozenset[str]:
    """The built-in web tools a request runs, from the declarations the workspace's policy narrowed."""
    declared = ((WEB_SEARCH_TOOL_NAME, search_entry), (WEB_FETCH_TOOL_NAME, fetch_entry))
    return frozenset(name for name, entry in declared if entry is not None)


def _request_use_budget(
    caps: dict[str, int], *, web_tools: frozenset[str], web_call_cap: WebToolCallCap
) -> ToolUseBudget | None:
    """The request's budget, where it has something to bound.

    That is a ``max_uses`` cap, or the request's ``web_tools`` under the ``web_call_cap`` they share.
    """
    if not caps and not web_tools:
        return None
    return ToolUseBudget(caps, call_cap=web_call_cap, call_capped=web_tools)


@dataclass(eq=False)
class CandidateVariant:
    """How the candidates that share one answer about a request's built-in tools are dispatched.

    ``tools`` is what they are dispatched with, or the refusal that skips them, and
    ``request_fields`` what they are sent, once the route has built it.
    """

    tools: ToolContext | HTTPException
    request_fields: dict[str, Any] | None = None


def _overlay_mandate(merged: dict[str, GuardrailConfig], mandated: Iterable[GuardrailConfig]) -> None:
    """Fold one mandated layer over the effective guardrail set, in place.

    Union by profile, with the stricter setting winning on every axis: a layer
    below may *add* guardrails and may tighten one, but can never weaken what a
    layer above mandated. `block` beats `monitor` for both `mode` and
    `on_unavailable`, since each is a choice between enforcing and observing.
    What a guardrail reads (`on`) is the union of the layers, so a layer below
    can widen it and never narrow it.

    The mandating entry also owns the URL and the validate kwargs for a profile
    it names, so a caller cannot point a mandated check at a service of their
    choosing.
    """
    for guardrail in mandated:
        below = merged.get(guardrail.profile)
        if below is None:
            merged[guardrail.profile] = guardrail
            continue
        merged[guardrail.profile] = guardrail.model_copy(
            update={
                "mode": "block" if "block" in (guardrail.mode, below.mode) else "monitor",
                "on": list(dict.fromkeys([*guardrail.on, *below.on])),
                "on_unavailable": (
                    "block" if "block" in (guardrail.on_unavailable, below.on_unavailable) else "monitor"
                ),
            }
        )


@dataclass(frozen=True)
class EffectiveGuardrails:
    """The guardrails a request runs, and what the runner needs to know about them.

    Four fields rather than a list, because three of the four answer questions
    the list cannot: which entries carry a credential, which came from a layer
    the caller does not control, and which are run by this process rather than
    sent anywhere. The second decides how a URL that fails its safety check is
    reported, so it has to survive the merge rather than be re-derived from a
    config the merge has already flattened.

    ``in_process`` maps a profile to the definition that serves it, and is its
    own field for the reason ``mandated`` is: after the merge such an entry's
    ``url`` is ``None``, which is exactly what a remote entry falling back to the
    deployment's guardrails service looks like.
    """

    configs: list[GuardrailConfig] | None
    credentials: dict[str, str]
    mandated: frozenset[str]
    in_process: dict[str, uuid.UUID]


def merge_guardrail_layers(
    ctx: RequestContext,
    requested: list[GuardrailConfig] | None,
    organization: Sequence[ResolvedOrganizationGuardrail],
    *,
    policy: Sequence[GuardrailConfig] | None = None,
) -> EffectiveGuardrails:
    """The effective guardrails for this request, and the credentials they need.

    Three layers fold in one order, each able to add a check or tighten one and
    none able to weaken what is already there: the caller's own request, then
    what the caller's organization mandates for this workspace (otari#654), then
    what the deployment's routing policy mandates. The operator's layer is last
    because it is the outermost one: where a policy and an organization name the
    same profile, the operator's entry owns the endpoint the check is sent to.

    That last point is also why a profile the policy layer claims loses its
    organization credential here, and its definition with it. The credential was
    stored for the endpoint the organization named; once the policy's URL has
    replaced it, sending the secret on would be sending it somewhere it was
    never meant for. A definition goes the same way for the same reason: an
    operator who named a URL meant the check to go there, not to be answered
    here.

    A caller's own credential is kept only for a profile no layer mandates: a
    mandate replaces the caller's entry, URL included, and the caller's secret
    was meant for the caller's URL.

    Returns the caller's own list unchanged, `None` included, when no layer
    mandated anything, alongside the caller's credentials, an empty mandated set
    and no in-process entries: that is the shape `RequestGuardrails` treats
    as "no guardrails ran", and it is what keeps a deployment that configures
    nothing behaving exactly as it did.
    """
    if policy is None:
        policy = ctx.plan.guardrails if ctx.plan is not None else []
    if not organization and not policy:
        return EffectiveGuardrails(requested, _caller_credentials(requested, frozenset()), frozenset(), {})

    # Caller entries first, so a mandating layer of the same profile overwrites them.
    merged: dict[str, GuardrailConfig] = {guardrail.profile: guardrail for guardrail in requested or []}
    credentials: dict[str, str] = {}
    mandated: set[str] = set()
    in_process: dict[str, uuid.UUID] = {}
    for entry in organization:
        _overlay_mandate(merged, (entry.config,))
        mandated.add(entry.config.profile)
        if entry.credential:
            credentials[entry.config.profile] = entry.credential
        if entry.definition_id is not None:
            in_process[entry.config.profile] = entry.definition_id
    if policy:
        _overlay_mandate(merged, policy)
        for guardrail in policy:
            mandated.add(guardrail.profile)
            credentials.pop(guardrail.profile, None)
            in_process.pop(guardrail.profile, None)
    credentials |= _caller_credentials(requested, mandated)
    return EffectiveGuardrails(list(merged.values()), credentials, frozenset(mandated), in_process)


def _caller_credentials(requested: list[GuardrailConfig] | None, mandated: Collection[str]) -> dict[str, str]:
    """The credentials the caller sent, keyed by profile, for the profiles no layer mandates.

    Keying by profile is sound because a request body may not name a profile
    twice when one of its entries carries a credential (``RequestedGuardrails``).
    """
    return {
        guardrail.profile: guardrail.credential.get_secret_value()
        for guardrail in requested or []
        if guardrail.credential is not None and guardrail.profile not in mandated
    }


def _in_process_guardrails(ctx: RequestContext, effective: EffectiveGuardrails) -> dict[str, InProcessGuardrail | None]:
    """The guardrails this worker already holds for the profiles the merge marked.

    One dictionary lookup per profile, with nothing awaited and nothing built:
    the runner holds what it holds, and a definition it does not is ``None``
    here. That value is what makes the profile unevaluable rather than a check
    the deployment's guardrails service is asked for, which it has never heard
    of.

    An empty map where the organization is unknown is the true answer rather
    than a fallback: an in-process entry can only come from
    :func:`_resolve_organization_guardrails`, which refuses the request before
    resolving anything when the organization is missing.
    """
    organization_id = ctx.organization_id
    if organization_id is None:
        return {}
    return {
        profile: guardrail_handle(organization_id, definition_id)
        for profile, definition_id in effective.in_process.items()
    }


# Profiles and arguments already reported as dropped, so a mandate stored before the rule is
# logged once per worker rather than on every request it runs on. Bounded, since tenants name them.
_DROPPED_ARGUMENTS_REPORTED: set[tuple[str, tuple[str, ...]]] = set()
_DROPPED_ARGUMENTS_REPORT_LIMIT = 1024


async def _held_to_the_catalog(service: str, guardrail: GuardrailConfig) -> GuardrailConfig:
    """A stored entry with what it sends the operator's service held to `held_arguments`."""
    if not reaches_service(guardrail.url, service) or not guardrail.validate_kwargs:
        return guardrail
    kept = held_arguments(guardrail.validate_kwargs, await tenant_arguments(service, guardrail.profile))
    if kept == guardrail.validate_kwargs:
        return guardrail
    dropped = (guardrail.profile, tuple(sorted(set(guardrail.validate_kwargs) - set(kept))))
    if (
        dropped not in _DROPPED_ARGUMENTS_REPORTED
        and len(_DROPPED_ARGUMENTS_REPORTED) < _DROPPED_ARGUMENTS_REPORT_LIMIT
    ):
        _DROPPED_ARGUMENTS_REPORTED.add(dropped)
        logger.warning("Guardrail %s keeps arguments its service's catalog does not admit; dropped %s", *dropped)
    return guardrail.model_copy(update={"validate_kwargs": kept})


async def _hold_tenant_arguments_to_the_catalog(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    requested: list[GuardrailConfig] | None,
    organization: list[ResolvedOrganizationGuardrail],
) -> tuple[list[GuardrailConfig] | None, list[ResolvedOrganizationGuardrail], list[GuardrailConfig]]:
    """Every layer's guardrails, with what they send the operator's service held to its catalog.

    An entry with no ``url`` of its own, or one naming that service (`reaches_service`), goes to the
    deployment's guardrails service, which answers with the operator's provider keys and may let an
    argument choose where they go (an ``api_base``), so it is sent only what `tenant_arguments`
    admits for the profile. A caller's
    entry asking for more is refused; the caller's entry for a profile another layer mandates is
    replaced whole, so it is not checked. An organization's mandate and a routing policy's entry
    are stored configuration, which an organization writes too, so they keep what
    `held_arguments` holds and the check still runs. Returned in the three layers'
    order: the caller's, the organization's, the routing policy's.
    """
    policy = list(ctx.plan.guardrails) if ctx.plan is not None else []
    service = deployment_guardrails_url(ctx.config)
    if service is None:
        return requested, organization, policy
    mandated = {guardrail.profile for guardrail in policy} | {entry.config.profile for entry in organization}
    for guardrail in requested or []:
        if reaches_service(guardrail.url, service) and guardrail.validate_kwargs and guardrail.profile not in mandated:
            refused = refused_arguments(guardrail.validate_kwargs, await tenant_arguments(service, guardrail.profile))
            if refused:
                raise adapter.error(
                    400,
                    f"Guardrail '{guardrail.profile}' goes to this deployment's guardrails service, which takes "
                    "only the validate_kwargs its catalog declares for the profile, and never model_id or "
                    f"system_prompt: {', '.join(refused)} cannot be sent. Name a url of your own to send "
                    "anything else.",
                    ErrorKind.INVALID_REQUEST,
                )
    held: list[ResolvedOrganizationGuardrail] = []
    for entry in organization:
        if entry.definition_id is None:
            entry = replace(entry, config=await _held_to_the_catalog(service, entry.config))
        held.append(entry)
    return requested, held, [await _held_to_the_catalog(service, guardrail) for guardrail in policy]


async def _resolve_organization_guardrails(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext
) -> list[ResolvedOrganizationGuardrail]:
    """The guardrails the request's organization mandates for its workspace.

    One read per request rather than a cached overlay, per the seam #655 settled
    and #678 wrote down. Unlike the MCP and code-execution resolves beside it,
    this one is unconditional: those run only when a request opts into the
    feature, and a mandate that only ran when the caller asked for it would not
    be a mandate. The cost is one indexed query on a table an organization edits
    by hand.

    A missing organization fails closed. ``workspace.organization_id`` is not
    nullable, so ``organization_for_workspace_id`` answers ``None`` only when the
    workspace row itself is missing, and treating that as "no organization to
    consult" would skip every mandate silently on the one input that proves the
    tenancy could not be resolved.
    """
    if ctx.organization_id is None:
        raise adapter.error(500, ORGANIZATION_GUARDRAILS_UNRESOLVABLE_DETAIL, ErrorKind.API)
    try:
        return await resolve_organization_guardrails(
            ctx.db, organization_id=ctx.organization_id, workspace_id=ctx.workspace_id
        )
    except (SecretBoxUnavailableError, SecretDecryptionError) as exc:
        # The operator's problem, not the caller's, and the underlying message
        # names the environment variable, so it stays in the log.
        logger.error(
            "Organization guardrail credential could not be decrypted for organization %s: %s",
            ctx.organization_id,
            exc,
        )
        raise adapter.error(500, ORGANIZATION_GUARDRAIL_CREDENTIAL_UNREADABLE_DETAIL, ErrorKind.API) from exc


@dataclass(frozen=True, kw_only=True)
class DeclaredTools:
    """The tools, servers and guardrails one request declared, in terms every wire format shares."""

    code_execution_header: str | None = None
    container_id: str | None = None
    # Read only when a guardrail checks content, so a request without one pays nothing for them.
    guardrail_targets: Callable[[], Sequence[RequestTarget]]
    guardrails: list[GuardrailConfig] | None
    max_tool_iterations: int | None
    mcp_server_ids: list[uuid.UUID] | None
    mcp_servers: list[McpServerConfig] | None
    tools: list[dict[str, Any]] | None
    tools_header: str | None
    web_fetch_header: str | None = None
    web_search_header: str | None = None

    def declares_any(self) -> bool:
        """Whether the request declares anything the gateway or the provider would run for it."""
        return bool(
            self.tools
            or self.mcp_servers
            or self.mcp_server_ids
            or self.tools_header
            or self.code_execution_header
            or self.web_fetch_header
            or self.web_search_header
            or self.container_id
        )


@dataclass(frozen=True, kw_only=True)
class ToolBackends:
    """What runs the tools a request may use."""

    ports: ToolPorts
    sandbox_containers: SandboxContainerRegistry | None = None
    sandbox_files: SandboxFileBridge | None = None
    # Resolved on the request's session, as for the model's funding gate; ``None``
    # where a test builds this by hand, and no tool is then gated on funds.
    billing: BillingPort | None = None


async def prepare_gateway_tools(
    *,
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    response: Response,
    declared: DeclaredTools,
    backends: ToolBackends,
) -> ToolContext:
    """Admit the gateway-run tools one request declared, handling the reservation release on a refusal.

    The steps run in a fixed order, so a request that breaks two rules always gets the same refusal.
    Every backend URL comes from the deployment and never from the request.

    A built-in tool declared in a provider's own words is decided for each candidate
    the request may be sent to (``decide_candidate_tools``), and the candidates that
    share one answer are admitted together. A refusal of one answer skips only its
    candidates, and refuses the request only where no candidate is left.

    NOTE: callers must not release the budget reservation after a refusal from here.
    """
    web_policy = _RequestWebPolicy(backends.ports.web_search_policy, ctx.workspace_id)
    unpriced_tool: PricedTool | None = None
    try:
        web_candidates = await _admit_web_declarations(adapter, ctx, declared, web_policy)
        guardrails = await _admit_guardrails(adapter, ctx, response, declared)
        mcp = await _admit_mcp_servers(adapter, ctx, declared, backends.ports.mcp_server)
        code = await _declare_code_execution(adapter, ctx, declared, backends)
        candidates = _combined(web_candidates, _decide_for_candidates(adapter, ctx, [code.provider_declaration()]))
        answers = await _admit_candidates(adapter, ctx, code, candidates, web_policy=web_policy)
        if not any(isinstance(answer, _AdmittedTools) for answer in answers.values()):
            refusal = answers[candidates[0].claimed]
            assert isinstance(refusal, _ToolRefusal)
            unpriced_tool = refusal.unpriced_tool
            raise refusal.error
    except TenancyError as exc:
        # The admission steps render their own refusals; this keeps the hold from leaking
        # should a new one escape them.
        await release_reservation(ctx)
        raise domain_error(adapter, exc) from exc
    except HTTPException:
        await release_reservation(ctx)
        # After the refund, which `log_gateway_rejection` requires of its callers.
        if unpriced_tool is not None:
            await _log_unpriced_tool_rejection(adapter, ctx, unpriced_tool)
        raise
    except DATABASE_ERRORS:
        # A database failure is not an HTTPException, so the reservation is released here too.
        # The rollback comes first, because a failed statement leaves the session unusable for the release.
        await ctx.uow.abandon()
        with contextlib.suppress(*DATABASE_ERRORS):
            await release_reservation(ctx)
        raise
    except asyncio.CancelledError:
        # The client disconnected during an admission step's I/O. Released as a database failure is,
        # rolling back first, because an interrupted statement leaves the session unusable.
        await ctx.uow.abandon()
        with contextlib.suppress(*DATABASE_ERRORS):
            await release_reservation(ctx)
        raise

    admitted = {claimed: answer for claimed, answer in answers.items() if isinstance(answer, _AdmittedTools)}
    if backends.billing is not None:
        unfunded = await _admit_tool_funding(adapter, ctx, backends.billing, admitted)
        answers = {**answers, **unfunded}
        admitted = {claimed: answer for claimed, answer in admitted.items() if claimed not in unfunded}

    # Gotcha: the connection must not be held across the provider call that follows.
    await release_session(ctx.db)

    caps: dict[str, int] = {}
    for answer in admitted.values():
        caps |= _tool_use_caps(answer.web_access.search_tool_entry, answer.web.fetch_tool_entry)
    web_call_cap = WebToolCallCap(effective_web_search_max_calls(ctx.config))
    web_tools = frozenset[str]().union(
        *(
            _web_tool_names(answer.web_access.search_tool_entry, answer.web.fetch_tool_entry)
            for answer in admitted.values()
        )
    )
    shared = SharedToolUse(
        use_budget=_request_use_budget(caps, web_tools=web_tools, web_call_cap=web_call_cap),
        web_call_cap=web_call_cap,
    )
    shared.tally.spend_gate = ReservationToolGate(ctx)
    shared.round_gate = ReservationRoundGate(ctx)

    def _tool_context(answer: _AdmittedTools) -> ToolContext:
        code, web, web_access = answer.code, answer.web, answer.web_access
        return ToolContext(
            config=ctx.config,
            workspace_id=ctx.workspace_id,
            mcp_server_configs=mcp.servers,
            mcp_sign_in=mcp.sign_in,
            use_sandbox=code.use_sandbox,
            sandbox_tool_entry=code.tool_entry,
            code_execution_port=backends.ports.code_execution,
            sandbox_exec_timeout_s=code.exec_timeout_s,
            sandbox_session_image=code.session_image,
            sandbox_allowed_tools=code.allowed_tools,
            sandbox_container_lease=code.container_lease,
            sandbox_containers=code.containers,
            web=web_access,
            remaining_user_tools=web.remaining_user_tools,
            max_tool_iterations=min(
                declared.max_tool_iterations or DEFAULT_MAX_TOOL_ITERATIONS,
                MAX_TOOL_ITERATIONS_CAP,
                # The workspace's code-exec max_iterations bounds the loop too (no-op when unset).
                code.max_iterations or MAX_TOOL_ITERATIONS_CAP,
            ),
            tools_header=declared.tools_header,
            trace=ctx.trace,
            sandbox_files=backends.sandbox_files,
            shared=shared,
            web_provider_client=backends.ports.web_provider_client,
            guardrails=guardrails,
            output_cap=terms.max_output_tokens if (terms := _terms_of(ctx)) is not None else None,
        )

    contexts = {claimed: _tool_context(answer) for claimed, answer in admitted.items()}
    reserved = frozenset[str]().union(*(context.reserved_tool_names for context in contexts.values()))
    for context in contexts.values():
        context.reserved_tool_names = reserved
    # The first candidate that can be served is the one the request's own fields are built for.
    tool_ctx = next(contexts[candidate.claimed] for candidate in candidates if candidate.claimed in contexts)
    if len(answers) > 1:
        variants = {
            claimed: CandidateVariant(tools=answer.error if isinstance(answer, _ToolRefusal) else contexts[claimed])
            for claimed, answer in answers.items()
        }
        tool_ctx.candidate_variants = {
            key: variants[candidate.claimed] for key, candidate in zip(_candidates(ctx), candidates, strict=True)
        }
    return tool_ctx


@dataclass(frozen=True)
class _DeclaredClaims:
    """The built-in tools the candidates that share one answer are sent, before the web policy applies."""

    code: AdmittedCodeExecution
    web: DeclaredWebTools


@dataclass(frozen=True)
class _AdmittedTools:
    """The built-in tools admitted for the candidates that share one answer about them."""

    code: AdmittedCodeExecution
    web: DeclaredWebTools
    web_access: AdmittedWebTools


@dataclass(frozen=True)
class _ToolRefusal:
    """Why the candidates that share one answer cannot be served.

    ``unpriced_tool`` is the tool ``require_pricing`` refused, logged as a rejection
    only where the refusal answers the request. ``admitted`` is the code execution
    admitted before the refusal, whose container claim the request gives back
    unless another candidate runs in that container.
    """

    error: HTTPException
    unpriced_tool: PricedTool | None = None
    admitted: AdmittedCodeExecution | None = None


def _decide_for_candidates(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, declarations: Iterable[ProviderToolDeclaration | None]
) -> list[CandidateTools]:
    """What each candidate of the request is sent for ``declarations``, head first."""
    candidates = _candidates(ctx)
    return decide_candidate_tools(
        [declaration for declaration in declarations if declaration is not None],
        providers=[provider for provider, _ in candidates],
        models=[model for _, model in candidates],
        dialect=adapter.name,
    )


def _combined(*decided: Sequence[CandidateTools]) -> list[CandidateTools]:
    """Each candidate's answers for every set of declarations, taken together, head first."""
    return [reduce(operator.or_, answers) for answers in zip(*decided, strict=True)]


async def _admit_candidates(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    code: DeclaredCodeExecution,
    candidates: Sequence[CandidateTools],
    *,
    web_policy: _RequestWebPolicy,
) -> dict[frozenset[str], _AdmittedTools | _ToolRefusal]:
    """The tools each set of claims among ``candidates`` is admitted with, or why it is refused, head's first.

    The checks admission makes for a whole request, made once for the candidates that
    share one answer. The web policy is read once, for every web tool the answers
    declare between them, and only after each answer's own checks. Nothing is logged
    for a refusal here: the walk records each candidate it skips, and the caller logs
    the one that answers the request.
    """
    beside_sandbox = any(CODE_EXECUTION_TOOL_NAME in candidate.claimed for candidate in candidates)
    claims: dict[frozenset[str], _DeclaredClaims | _ToolRefusal] = {}
    for candidate in candidates:
        if candidate.claimed not in claims:
            claims[candidate.claimed] = await _declare_claims(
                adapter, ctx, code, candidate.claimed, beside_sandbox=beside_sandbox
            )
    await _release_unused_claims(claims.values())
    requested = [
        tool
        for tool in (WebTool.SEARCH, WebTool.FETCH)
        if any(isinstance(claim, _DeclaredClaims) and tool in claim.web.requested_tools for claim in claims.values())
    ]
    answers: dict[frozenset[str], _AdmittedTools | _ToolRefusal] = {}
    for key, claim in claims.items():
        if isinstance(claim, _ToolRefusal):
            answers[key] = claim
        else:
            answers[key] = await _admit_claims(adapter, ctx, claim, web_policy=web_policy, requested=requested)
    return answers


async def _declare_claims(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    code: DeclaredCodeExecution,
    claimed: frozenset[str],
    *,
    beside_sandbox: bool,
) -> _DeclaredClaims | _ToolRefusal:
    """What a candidate is sent where Otari runs the provider keywords in ``claimed``, or why it cannot be."""
    try:
        admitted = await code.admit(claimed=CODE_EXECUTION_TOOL_NAME in claimed, beside_sandbox=beside_sandbox)
    except (CodeExecutionDeclarationError, CodeExecutionRefusedError, CodeExecutionContainerBusyError) as exc:
        return _ToolRefusal(domain_error(adapter, exc))
    web_claims = WebClaims(search=WEB_SEARCH_TOOL_NAME in claimed, fetch=WEB_FETCH_TOOL_NAME in claimed)
    try:
        web = extract_web_tools(admitted.tools_after_sandbox, config=ctx.config, claims=web_claims)
    except WebToolDeclarationError as exc:
        return _refuse_after_admission(adapter, admitted, exc)
    return _DeclaredClaims(code=admitted, web=web)


def _refuse_after_admission(
    adapter: FormatAdapter[Any, Any], admitted: AdmittedCodeExecution, error: TenancyError
) -> _ToolRefusal:
    """Refuse a candidate admission already ran for, keeping the admission so its claim can be given back."""
    return _ToolRefusal(domain_error(adapter, error), admitted=admitted)


async def _release_unused_claims(claims: Iterable[_DeclaredClaims | _ToolRefusal]) -> None:
    """Give back each container claim that only refused candidates took.

    Candidates resuming one container share one claim, so a claim is released only
    where no admitted candidate runs in that container. Left held, it would keep the
    caller's own next resume of the container busy until it expires.
    """
    held: dict[str, AdmittedCodeExecution] = {}
    in_use: set[str] = set()
    for claim in claims:
        admitted = claim.code if isinstance(claim, _DeclaredClaims) else claim.admitted
        if admitted is None or admitted.container_lease is None or admitted.containers is None:
            continue
        container_id = admitted.container_lease.container_id
        if isinstance(claim, _DeclaredClaims):
            in_use.add(container_id)
        else:
            held.setdefault(container_id, admitted)
    for container_id, admitted in held.items():
        if container_id in in_use or admitted.containers is None:
            continue
        try:
            await admitted.containers.release(container_id)
        except DATABASE_ERRORS as exc:
            logger.warning("could not release container claim %s: %s", container_id, describe_database_error(exc))


def _declares_mcp(declared: DeclaredTools) -> bool:
    """Whether the request asks to reach an MCP server, its own or one its IDs name."""
    return bool(declared.mcp_servers or declared.mcp_server_ids or declares_provider_mcp(declared.tools))


def _require_declared_tool_scopes(
    adapter: FormatAdapter[Any, Any], api_key: APIKey | None, declared: DeclaredTools
) -> None:
    """Hold ``api_key`` to a scope for each tool ``declared`` names, whoever would run it.

    Reads the key and the request body alone, so it needs none of the request's resolved state.

    Raises:
        HTTPException: the key lacks the scope one of the declared tools needs.
    """
    for tool in BUILTIN_TOOLS:
        if not tool.declares(declared.tools):
            continue
        if missing := _missing_scope(api_key, tool.key_scope, f"the {tool.name} tool"):
            raise domain_error(adapter, missing)
    if _declares_mcp(declared) and (missing := _missing_scope(api_key, KeyScope.MCP_EXECUTE, "calling MCP tools")):
        raise domain_error(adapter, missing)


def _missing_scope(api_key: APIKey | None, scope: KeyScope, what: str) -> KeyScopeMissingError | None:
    """Why ``api_key`` may not do ``what``, or ``None`` where it holds ``scope`` or no key made the request."""
    if api_key is None or scope in api_key.scopes:
        return None
    return KeyScopeMissingError(scope, what)


async def _admit_tool_funding(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    billing: BillingPort,
    admitted: Mapping[frozenset[str], _AdmittedTools],
) -> dict[frozenset[str], _ToolRefusal]:
    """Pass the gateway tools each answer may run on the deployment's account through the funding gate.

    The model's gate (:func:`_admit_or_refuse`) only sees the model call, so a
    request whose organization pays for its model would otherwise run searches
    and sandboxes on the deployment's account with nothing paid in. The gate is
    the same one, asked once per distinct set of tools, so a fallback whose tools
    cannot be funded is skipped (returned as refused) without refusing a head
    that needs none of them. Refuses the request only where no answer is left;
    the refusal names the tools, so a caller can tell it from the model's.
    Sets ``ctx.tool_funding``, which settlement charges those calls through.
    """
    paid_by_answer: dict[frozenset[str], list[Any]] = {}
    for claimed, answer in admitted.items():
        paid = [
            tool
            for tool in admitted_tools(code_execution=answer.code.use_sandbox, web=answer.web_access)
            if tool.deployment_paid
        ]
        if paid:
            paid_by_answer[claimed] = paid
    if not paid_by_answer:
        return {}
    funding: DeploymentCharge | None = None
    verdicts: dict[frozenset[str], InsufficientFundsError | None] = {}
    unfunded: dict[frozenset[str], _ToolRefusal] = {}
    last_refusal: tuple[str, InsufficientFundsError, str] | None = None
    for claimed, paid in paid_by_answer.items():
        tool_keys = frozenset(gateway_tool_pricing_key(tool.name) for tool in paid)
        if tool_keys not in verdicts:
            try:
                funding = (
                    await admit_deployment_paid(
                        billing,
                        deployment_paid=True,
                        organization_id=ctx.organization_id,
                        billed=None,
                        api_key_id=ctx.api_key_id,
                        user_id=ctx.user_id,
                        request_id=ctx.request_id,
                        tools=tool_keys,
                    )
                    or funding
                )
                verdicts[tool_keys] = None
            except InsufficientFundsError as exc:
                verdicts[tool_keys] = exc
            except Exception as exc:
                logger.error(
                    "BillingPort failed to admit deployment-paid gateway tools: organization=%s request_id=%s: %s",
                    ctx.organization_id,
                    ctx.request_id,
                    describe_port_error(exc),
                )
                await _discard_failed_funding_check(ctx.db)
                await _refuse_tool_funding(
                    ctx,
                    adapter,
                    gateway_tool_pricing_key(paid[0].name),
                    FUNDS_CHECK_UNAVAILABLE_DETAIL,
                    status.HTTP_503_SERVICE_UNAVAILABLE,
                )
                raise adapter.error(503, FUNDS_CHECK_UNAVAILABLE_DETAIL, ErrorKind.API) from exc
        refusal = verdicts[tool_keys]
        if refusal is not None:
            detail = unfunded_tool_detail(
                list(dict.fromkeys(tool.type for tool in paid)), refusal.public_message, declared=True
            )
            last_refusal = (gateway_tool_pricing_key(paid[0].name), refusal, detail)
            headers = error_headers(INSUFFICIENT_FUNDS, billing_url=refusal.action_url)
            unfunded[claimed] = _ToolRefusal(adapter.error(402, detail, ErrorKind.INVALID_REQUEST, headers=headers))
    if last_refusal is not None and len(unfunded) == len(admitted):
        tool_key, refused, detail = last_refusal
        logger.info(
            "Gateway tools refused for insufficient funds: organization=%s request_id=%s",
            ctx.organization_id,
            ctx.request_id,
        )
        await _refuse_tool_funding(
            ctx, adapter, tool_key, detail, status.HTTP_402_PAYMENT_REQUIRED, error_code=INSUFFICIENT_FUNDS
        )
        raise adapter.error(
            402,
            detail,
            ErrorKind.INVALID_REQUEST,
            headers=error_headers(INSUFFICIENT_FUNDS, billing_url=refused.action_url),
        ) from refused
    # The commit also lands any credit admission granted, so a request whose
    # admission did not commit is not served on it, as at the model's gate.
    if funding is not None and not await release_session(ctx.db):
        logger.error(
            "Could not commit a deployment-paid tool admission: organization=%s request_id=%s",
            ctx.organization_id,
            ctx.request_id,
        )
        await _refuse_tool_funding(
            ctx,
            adapter,
            gateway_tool_pricing_key(next(iter(paid_by_answer.values()))[0].name),
            FUNDS_CHECK_UNAVAILABLE_DETAIL,
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
        raise adapter.error(503, FUNDS_CHECK_UNAVAILABLE_DETAIL, ErrorKind.API)
    ctx.tool_funding = funding
    return unfunded


async def _refuse_tool_funding(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    tool_key: str,
    detail: str,
    status_code: int,
    error_code: str | None = None,
) -> None:
    """Release the reservation and record a request the tools' funding gate refused."""
    await release_reservation(ctx)
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=tool_key,
        requested_model=ctx.requested_model,
        provider=GATEWAY_TOOL_PRICING_PROVIDER,
        endpoint=adapter.endpoint,
        detail=detail,
        status_code=status_code,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
        safety_identifier=ctx.upstream_user,
        error_code=error_code,
    )


async def _admit_claims(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    claim: _DeclaredClaims,
    *,
    web_policy: _RequestWebPolicy,
    requested: Sequence[WebTool],
) -> _AdmittedTools | _ToolRefusal:
    """The tools a candidate is dispatched with, once the web policy and tool pricing allow them.

    ``requested`` is every web tool the request's candidates declare between them, which the policy is read for.
    """
    admitted, web = claim.code, claim.web
    try:
        web_access = await _admit_web_access(adapter, ctx, web, web_policy, requested)
    except HTTPException as exc:
        return _ToolRefusal(exc)
    priced = tools_to_price(
        code_execution=admitted.use_sandbox,
        code_execution_image=admitted.session_image,
        web=web_access,
        require_pricing=ctx.config.require_pricing,
        budget_exempt=ctx.reservation is not None and not ctx.reservation.counts_toward_budget,
    )
    if (unpriced := await _unpriced_tool(ctx, priced)) is not None:
        # The model gate's kind and code, so both no-pricing refusals have one wire shape per format.
        error = domain_error(
            adapter,
            GatewayToolPricingRequiredError(
                unpriced_tool_detail(unpriced.name, unpriced.rate_keys[0], enrichment=unpriced.enrichment)
            ),
        )
        return _ToolRefusal(error, unpriced_tool=unpriced)
    return _AdmittedTools(code=admitted, web=web, web_access=web_access)


class _RequestWebPolicy:
    """The workspace's web search policy, read at most once per request.

    It is read for every web tool the request's candidates declare between them, so
    a request whose candidates need different tools asks for the same tools, and as
    often, as one that decides them all alike.
    """

    def __init__(self, policies: WorkspaceWebSearchPolicies, workspace_id: uuid.UUID) -> None:
        self._policies = policies
        self._workspace_id = workspace_id
        self._read = False
        self._policy: ResolvedWebSearchConfig | None = None
        self._failure: WebSearchPolicyResolutionFailedError | None = None

    async def read(self, requested_tools: Sequence[WebTool]) -> ResolvedWebSearchConfig | None:
        """The policy, read for ``requested_tools`` the first time it is asked for.

        Raises:
            WebSearchPolicyResolutionFailedError: the policy could not be resolved.
        """
        if not self._read:
            try:
                self._policy = await self._policies.resolve(self._workspace_id, requested_tools)
            except WebSearchPolicyResolutionFailedError as exc:
                self._failure = exc
            self._read = True
        if self._failure is not None:
            raise self._failure
        return self._policy

    async def executors(self) -> WorkspaceWebExecutors:
        """Who the workspace pinned to run a provider's own search and fetch keywords."""
        return await self._policies.executors(self._workspace_id)


async def _admit_guardrails(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, response: Response, declared: DeclaredTools
) -> RequestGuardrails:
    """Run the request's guardrails over what it carries, with its organization's and its policy's merged in.

    A ``block`` flag on its input refuses the request, a flag on a tool result
    withholds that result, and a ``monitor`` flag annotates ``response``. The
    answer goes on checking the results of the tools the gateway runs.
    """
    # Merged here rather than in each route, so no completion endpoint can skip a mandate.
    requested, organization, policy = await _hold_tenant_arguments_to_the_catalog(
        adapter, ctx, declared.guardrails, await _resolve_organization_guardrails(adapter, ctx)
    )
    effective = merge_guardrail_layers(ctx, requested, organization, policy=policy)
    guardrails = RequestGuardrails(
        effective.configs,
        response=response,
        config=ctx.config,
        credentials=effective.credentials,
        mandated=effective.mandated,
        in_process=_in_process_guardrails(ctx, effective),
        trace=ctx.trace,
    )
    await guardrails.admit(declared.guardrail_targets() if guardrails.reads_request else ())
    return guardrails


async def _admit_mcp_servers(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, declared: DeclaredTools, servers: WorkspaceMcpServers
) -> AdmittedMcpServers:
    """The MCP servers the request may reach: its own, the stored ones its IDs name, and its workspace's attached ones.

    Only a request made with an API key that may call MCP tools gets the attached servers. The Playground
    names the servers it uses, and a master key belongs to no workspace.
    """
    provider_mcp = declares_provider_mcp(declared.tools)
    declares_mcp = _declares_mcp(declared)
    try:
        attach = (
            ctx.api_key is not None
            and not ctx.session
            and KeyScope.MCP_EXECUTE in ctx.api_key.scopes
            and await servers.any_attached(ctx.workspace_id, ctx.organization_id)
        )
        access = (
            await resolve_request_mcp_access(
                ctx.db, ctx.api_key, ctx.workspace_id, session_user_id=ctx.user_id if ctx.session else None
            )
            if declares_mcp or attach
            else McpAccess()
        )
        return await admit_mcp_servers(
            declared.mcp_servers,
            declared.mcp_server_ids,
            servers=servers,
            workspace_id=ctx.workspace_id,
            access=access,
            provider_mcp=provider_mcp,
            attach=attach,
        )
    except (
        McpServerDeclarationError,
        WorkspaceMcpServerNotFoundError,
        McpSignInRequiredError,
        McpServerConfigurationError,
        McpConnectionUnavailableError,
    ) as exc:
        raise domain_error(adapter, exc) from exc


async def _web_declarations(
    ctx: RequestContext, declared: DeclaredTools, web_policy: _RequestWebPolicy
) -> list[ProviderToolDeclaration]:
    """The provider web keywords the request declared, and who its workspace or it asked to run each.

    Raises:
        WebToolDeclarationError: a header cannot be read.
        WebSearchInterceptedError: the header hands the provider a search this deployment runs itself.
        WebToolExecutorPinnedError: the header asks for other than what the workspace pinned.
    """
    return await read_web_declarations(
        declared.tools,
        web_search_header=declared.web_search_header,
        web_fetch_header=declared.web_fetch_header,
        config=ctx.config,
        uniform=False,
        resolve_executors=web_policy.executors,
    )


async def _admit_web_declarations(
    adapter: FormatAdapter[Any, Any], ctx: RequestContext, declared: DeclaredTools, web_policy: _RequestWebPolicy
) -> list[CandidateTools]:
    """Who runs the request's provider web keywords on each candidate, head first.

    A declaration ambiguous whatever a candidate claims is refused here, before any network
    work and before any database read but the workspace's pins; one ambiguous for only some
    candidates refuses them alone.
    """
    try:
        candidates = _decide_for_candidates(adapter, ctx, await _web_declarations(ctx, declared, web_policy))
        distinct = dict.fromkeys(
            WebClaims(search=WEB_SEARCH_TOOL_NAME in candidate.claimed, fetch=WEB_FETCH_TOOL_NAME in candidate.claimed)
            for candidate in candidates
        )
        refusals: list[WebToolDeclarationError] = []
        for claims in distinct:
            try:
                validate_web_declarations(declared.tools, claims=claims)
            except WebToolDeclarationError as exc:
                refusals.append(exc)
        if refusals and len(refusals) == len(distinct):
            raise refusals[0]
    except (WebToolDeclarationError, WebSearchInterceptedError, WebToolExecutorPinnedError) as exc:
        raise domain_error(adapter, exc) from exc
    return candidates


async def _declare_code_execution(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    declared: DeclaredTools,
    backends: ToolBackends,
) -> DeclaredCodeExecution:
    """Read the request's code execution, refusing what no candidate could serve."""
    try:
        return await declare_code_execution(
            declared.tools,
            container_id=declared.container_id,
            code_execution_header=declared.code_execution_header,
            config=ctx.config,
            resolve_policy=lambda: _resolve_code_execution_policy(ctx, backends.ports.code_execution_policy),
            container_registry=backends.sandbox_containers,
        )
    except (CodeExecutionDeclarationError, CodeExecutionRefusedError) as exc:
        raise domain_error(adapter, exc) from exc


async def _admit_web_access(
    adapter: FormatAdapter[Any, Any],
    ctx: RequestContext,
    web: DeclaredWebTools,
    web_policy: _RequestWebPolicy,
    requested: Sequence[WebTool],
) -> AdmittedWebTools:
    """Narrow the declared web tools to what the workspace's web search policy permits, and resolve them.

    ``requested`` is what the policy is read for, where this is the first to read it.
    """
    if not web.declared_any:
        return NO_WEB_TOOLS
    try:
        admitted = admit_web_access(web, policy=await web_policy.read(requested), config=ctx.config)
    except WebSearchPolicyResolutionFailedError as exc:
        raise adapter.error(status.HTTP_503_SERVICE_UNAVAILABLE, exc.message, ErrorKind.API) from exc
    except (WebAccessRefusedError, WorkspaceWebSearchDomainsExcludedError) as exc:
        headers = error_headers(exc.error_code) if exc.error_code is not None else None
        raise adapter.error(403, exc.message, ErrorKind.PERMISSION, headers=headers) from exc
    except (
        WebSearchOptionRefusedError,
        WebSearchCredentialRefusedError,
        SearchToolMisconfiguredError,
        WebToolDeclarationError,
    ) as exc:
        raise domain_error(adapter, exc) from exc
    return admitted


def _caller_workspace_id(api_key: APIKey | None, session_principal: SessionPrincipal | None) -> uuid.UUID | None:
    """The workspace a file reference is resolved in: the key's, else the session's, else every one.

    ``None`` is the master key alone. A Playground request has no key but does
    have a workspace it proved membership of, and a member's file uploaded
    through a key in another of their workspaces must not resolve here.
    """
    if api_key is not None:
        return api_key.workspace_id
    if session_principal is not None:
        return session_principal.workspace_id
    return None


def _dispatch_provider_name(ctx: RequestContext) -> str | None:
    """The any-llm provider the request's first attempt dispatches to, if known.

    Resolved in the preamble. ``None`` when it could not be, which the executor reads as "not
    natively served", the answer that brings the code here rather than forwarding
    a declaration nobody may honor.
    """
    if ctx.resolved_provider is not None:
        return ctx.resolved_provider.provider.value
    return None


def _dispatch_model(ctx: RequestContext) -> str | None:
    """The bare model the request's first attempt dispatches to, found as :func:`_dispatch_provider_name` is."""
    if ctx.resolved_provider is not None:
        return ctx.resolved_provider.model
    return None


def _candidates(ctx: RequestContext) -> list[tuple[str | None, str | None]]:
    """The any-llm provider and bare model of every candidate the request may dispatch to, head first.

    A routing plan's attempts, which the dispatch walks on failure; otherwise just
    :func:`_dispatch_provider_name` and :func:`_dispatch_model`.
    """
    if ctx.plan is not None and len(ctx.plan.attempts) > 1:
        return [(attempt.provider.value, attempt.model) for attempt in ctx.plan.attempts]
    return [(_dispatch_provider_name(ctx), _dispatch_model(ctx))]


async def _resolve_code_execution_policy(
    ctx: RequestContext,
    policies: WorkspaceCodeExecutionPolicies,
) -> ResolvedCodeExecutionPolicy | None:
    """The workspace's code execution policy: the preamble's read where it made one, else a fresh one."""
    if ctx.code_execution_policy_loaded:
        return ctx.code_execution_policy
    return await policies.for_request(ctx.workspace_id)


def _single_candidate_implementation(ctx: RequestContext) -> LLMProvider | None:
    """The any-llm provider a request's only candidate was sent to.

    The deployment's upstream when the hosted rung served it, whose instance (a
    region's ``<name>@<slug>``, say) names no provider, else the one its selector resolved to.
    """
    if ctx.served_provider_type is not None:
        return LLMProvider(ctx.served_provider_type)
    return ctx.resolved_provider.provider if ctx.resolved_provider is not None else None


async def _copy_provider_files(
    ctx: RequestContext,
    files_bridge: SandboxFileBridge | None,
    files: list[ProviderFile],
    *,
    provider: LLMProvider | None,
    instance: Any,
    call_kwargs: Mapping[str, Any],
) -> None:
    """Copy the files a provider's own sandbox produced for this request into ``/v1/files``.

    ``provider`` and ``instance`` are the candidate that served and ``call_kwargs`` what it was sent, whose
    credential can read the files.
    """
    if files_bridge is None or not files or provider is None or not isinstance(instance, str):
        return
    await files_bridge.copy_provider_files(
        files, provider=provider.value, provider_instance=instance, call_kwargs=call_kwargs
    )


async def _copying_produced_files(
    stream: AsyncIterator[ChunkT],
    dialect: str,
    copy: Callable[[list[ProviderFile]], Awaitable[None]],
    files_bridge: SandboxFileBridge | None,
    report: UnavailableFiles | None = None,
) -> AsyncIterator[ChunkT]:
    """Track and try to copy the provider files an outgoing event cites before forwarding it."""
    try:
        async for chunk in stream:
            files = SandboxFileBridge.produced_files(dialect, chunk)
            if report is not None:
                report.record(files)
            if files_bridge is not None:
                await files_bridge.store_inline_outputs(dialect, chunk)
                if files:
                    await copy(files)
            yield chunk
    finally:
        await close_stream_quietly(stream)


async def _log_unpriced_tool_rejection(adapter: FormatAdapter[Any, Any], ctx: RequestContext, tool: PricedTool) -> None:
    """Record a request refused because ``tool`` has no price, under the row its calls lack.

    A search or fetch tool's refusal is recorded under the tool and its
    provider, and any other tool's under ``otari:<tool>``. Logged for the same
    reason the model gate logs its 402: an operator who turns require_pricing on
    has to be able to see that live traffic is being dropped, and by what.
    """
    rate_key = tool.rate_keys[0]
    if isinstance(rate_key, InstanceRateKey) and rate_key.legacy_key is not None:
        provider, model = rate_key.legacy_key.partition(":")[0], rate_key.name
    else:
        provider, model = GATEWAY_TOOL_PRICING_PROVIDER, gateway_tool_pricing_key(tool.name)
    logger.warning("Rejecting request: gateway tool '%s' has no pricing for %s", tool.name, describe_rate_key(rate_key))
    await log_gateway_rejection(
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        model=model,
        requested_model=ctx.requested_model,
        provider=provider,
        endpoint=adapter.endpoint,
        detail=unpriced_tool_detail(tool.name, rate_key, enrichment=tool.enrichment),
        status_code=status.HTTP_402_PAYMENT_REQUIRED,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
    )


async def _unpriced_tool(ctx: RequestContext, tools: Sequence[PricedTool]) -> PricedTool | None:
    """The first of ``tools`` no pricing row prices, looked up as settlement looks it up.

    Checked at admission, rather than mid-loop, so the caller pays nothing for a
    request that was never going to settle. Which tools are checked, and which
    requests skip the check, is :func:`tools_to_price`'s to say.
    """
    for tool in tools:
        rate = await resolve_tool_rate(
            ctx.db,
            tool.rate_keys,
            label=tool.label,
            deployment_paid=tool.deployment_paid,
            organization_id=ctx.organization_id,
        )
        if rate is None:
            return tool
    return None


# ---------------------------------------------------------------------------
# Usage logging and reservation settlement
# ---------------------------------------------------------------------------


def service_tier_on(result: object) -> str | None:
    """The service tier a provider's result or chunk names, if it names one.

    A Responses stream event names it on the response it carries.
    """
    tier = getattr(result, "service_tier", None)
    if tier is None:
        tier = getattr(getattr(result, "response", None), "service_tier", None)
    return tier if isinstance(tier, str) else None


def request_started(row: UsageLog) -> datetime:
    """When the request ``row`` records started: the row's stamp, less the time the request took."""
    return row.timestamp - timedelta(milliseconds=row.latency_ms or 0)


def _elapsed_ms(started_at: float | None) -> int | None:
    """Milliseconds elapsed since a monotonic ``started_at`` reading.

    Returns ``None`` when no start was captured (e.g. write paths with no
    meaningful request duration), so the usage log records NULL rather than a
    misleading zero.
    """
    if started_at is None:
        return None
    return round((time.monotonic() - started_at) * 1000)


def _ttft_ms(started_at: float | None, first_chunk_at: float | None) -> int | None:
    """Milliseconds between ``started_at`` and the first streamed chunk.

    Unlike ``_elapsed_ms`` this is not measured against "now": time-to-first-token
    is fixed the moment the first chunk arrives, and every settlement callback
    (on_complete, on_no_usage, on_error, on_incomplete) fires after the stream has
    finished, when "now" is the wrong end of the interval. None when no chunk ever
    arrived (a stream that failed before yielding anything has no TTFT to record).
    """
    if started_at is None or first_chunk_at is None:
        return None
    return round((first_chunk_at - started_at) * 1000)


def _dispatch_ms(ctx: RequestContext) -> int | None:
    """Milliseconds from request start to its first provider attempt, or None before one."""
    if ctx.dispatched_at is None:
        return None
    return round((ctx.dispatched_at - ctx.started_at) * 1000)


# Per-process memory of when each unpriced model was last warned about, so a busy
# unpriced model logs once per interval rather than once per request. Bounded:
# a full map drops expired entries, then the oldest if none had expired.
UNPRICED_WARNING_INTERVAL_S = 3600.0
_UNPRICED_WARNING_MAX_MODELS = 1024
_unpriced_warned_at: dict[str, float] = {}


def _evict_unpriced_warnings(now: float) -> None:
    """Make room in the full throttle map, keeping every live suppression it can."""
    expired = [ref for ref, at in _unpriced_warned_at.items() if now - at >= UNPRICED_WARNING_INTERVAL_S]
    for ref in expired:
        del _unpriced_warned_at[ref]
    if len(_unpriced_warned_at) >= _UNPRICED_WARNING_MAX_MODELS:
        del _unpriced_warned_at[min(_unpriced_warned_at, key=_unpriced_warned_at.__getitem__)]


def _warn_unpriced_model(model_ref: str, *, unit: str | None = None) -> None:
    """Warn that ``model_ref`` settled with no price, at most once per interval per model.

    ``unit`` names the rate it does have, where that rate is in a unit no
    completion meter reads yet.
    """
    now = time.monotonic()
    last = _unpriced_warned_at.get(model_ref)
    if last is not None and now - last < UNPRICED_WARNING_INTERVAL_S:
        return
    if last is None and len(_unpriced_warned_at) >= _UNPRICED_WARNING_MAX_MODELS:
        _evict_unpriced_warnings(now)
    _unpriced_warned_at[model_ref] = now
    if unit is not None:
        logger.warning(
            "'%s' is priced per %s, which no completion meter reads yet. Its tokens are recorded without cost and "
            "responses carry no inline cost; price it in tokens or per request. Repeats for it are suppressed for "
            "%d minutes.",
            # codeql[py/clear-text-logging-sensitive-data]
            model_ref,
            unit,
            int(UNPRICED_WARNING_INTERVAL_S // 60),
        )
        return
    logger.warning(
        "No pricing configured for '%s'. Its tokens are recorded without cost and responses carry no inline cost; "
        "set a price for this model. Repeats for it are suppressed for %d minutes.",
        # codeql[py/clear-text-logging-sensitive-data]
        model_ref,
        int(UNPRICED_WARNING_INTERVAL_S // 60),
    )


class LoggedUsage(NamedTuple):
    """What :func:`record_usage` wrote: the row's total cost and its rate's source.

    ``pricing_source`` is set only when the model's own tokens were priced, so a
    row whose cost is tool charges alone (an unpriced model that still ran a
    search) reports a cost with no source.

    ``deployment_paid_cost`` is the part of ``cost`` the deployment's account
    ran, which is what the organization's funds are charged: the model's cost
    when the model call was deployment-paid, plus each gateway-run tool call the
    deployment's account ran, whoever paid for the model call. ``None`` where
    neither part has a cost. ``deployment_paid_tools`` is that cost's gateway-run
    tool calls, per tool's pricing name.

    ``tool_cost`` is the part of ``cost`` that is per-call tool charges, zero
    where no tool was charged, and ``None`` where ``cost`` is or where the
    lookup of the tools' prices failed.
    """

    cost: Decimal | None
    pricing_source: SettledSource | None
    deployment_paid_cost: Decimal | None = None
    deployment_paid_tools: Mapping[str, ToolUse] = NO_TOOLS
    tool_cost: Decimal | None = None


async def record_usage(
    db: AsyncSession,
    log_writer: LogWriter,
    api_key_id: str | None,
    model: str,
    provider: str | None,
    endpoint: str,
    user_id: str | None = None,
    response: ChatCompletion | AsyncIterator[ChatCompletionChunk] | None = None,
    usage_override: CompletionUsage | None = None,
    provider_type: str | None = None,
    error: str | None = None,
    status_code: int | None = None,
    error_code: str | None = None,
    cost_override: Decimal | float | None = None,
    latency_ms: int | None = None,
    ttft_ms: int | None = None,
    dispatch_ms: int | None = None,
    counts_toward_budget: bool = True,
    attribution: RoutingAttribution | None = None,
    tool_tally: ToolUsageTally | None = None,
    workspace_id: uuid.UUID | None = None,
    request_id: str | None = None,
    tags: dict[str, str] | None = None,
    prices: RequestPrices | None = None,
    deployment_paid: bool = False,
    source_label: str | None = None,
    safety_identifier: str | None = None,
    upstream_attempt: bool = True,
    incomplete: bool = False,
    request_facts: PriceFacts = NO_FACTS,
    result_tier: str | None = None,
    stream_cut_by: StreamCutBy | None = None,
    answered: bool = False,
    requested_model: str | None = None,
    native_capture: NativeToolCapture | None = None,
) -> LoggedUsage:
    """Log API usage to the database and return the computed cost and its source.

    ``prices`` holds the rates the request already resolved; a model it priced is
    settled at that rate instead of being looked up again.

    Spend is not written here; the budget reservation reconcile path owns
    ``users.spend``. This returns the cost it computed so the caller can
    reconcile the reservation with the actual amount.

    ``tool_tally`` carries the request's gateway-run tool calls. Their cost is
    added *after* ``cost_override`` and independently of whether the model itself
    resolved pricing, because the two are separate charges: a request against an
    unpriced model can still owe for three searches, and a stream that reported no
    usage still ran the searches it ran.

    The tally is per *request*, not per attempt, so a request that failed over
    through a routing policy records every attempt's tool work on the row that
    settled it. Absorbed rows are written without a tally on purpose
    (:func:`log_absorbed_attempt` passes none): they describe an attempt that did
    not serve, and they never settle a reservation, so a charge placed there would
    be visible on the row and absent from ``users.spend``. One row owning the tool
    ledger also keeps the per-tool breakdown from counting the same search twice.

    Args:
        db: Database session
        log_writer: Queueing usage-log writer
        api_key_id: API key identifier (None if using master key)
        model: Model name
        provider: Provider name
        endpoint: Endpoint path
        user_id: User identifier for tracking
        response: Response object (if successful)
        usage_override: Usage data for streaming requests
        provider_type: any-llm implementation backing ``provider``, which keys
            the provider-reported latency lookup; falls back to ``provider``.
        error: Error message (if failed)
        status_code: HTTP status classifying the failure (see
            ``UsageLog.status_code``), or None when nothing was rejected over HTTP
        cost_override: Fixed amount to record when billing without provider usage
        latency_ms: Total server-side request duration in milliseconds, or None
            when the caller has no meaningful duration to record
        ttft_ms: Milliseconds from request start to the first streamed chunk, or
            None for a non-streaming request or a stream that never yielded one
        dispatch_ms: Milliseconds from request start to its first provider
            attempt, or None when no provider was called
        attribution: Which routing policy produced this row and where in its plan,
            or None for a request that named a plain model
        workspace_id: The workspace already resolved for this request (from
            ``resolve_workspace_id``/``RequestContext.workspace_id``), reused
            instead of re-deriving it. Every ``ctx``-bearing caller has this for
            free; only callers with no request context in scope (a gateway
            rejection logged before one exists, the vision side-call billed
            during normalization) omit it and pay ``workspace_for_key_id``'s own
            lookup, which is cheap for a keyed request (memoized on
            ``api_key_id``) and the same un-memoized cost a master-key request
            already pays once elsewhere -- passing it explicitly here is what
            avoids paying that twice on the same request.
        request_id: The ``Otari-Request-ID`` the caller was sent, stored as the
            row's ``request_group_id`` when ``attribution`` carries none, so every
            row a request writes is findable by the id the caller holds.
        tags: The caller's request tags (``RequestContext.tags``), stored as-is.
        deployment_paid: The request was admitted as deployment-paid
            (``RequestContext.deployment_charge`` is set), stored as-is, and
            priced from no override the organization wrote itself.
        source_label: The trace id of the session the request belongs to
            (``RequestContext.source_label``), so usage groups by the same
            session the Sessions page shows; None when it names no session.
        safety_identifier: The end-user identifier the provider call carried
            (``RequestContext.upstream_user``); None when it carried none.
        request_facts: What the request says about itself that a price's rules
            ask (``RequestContext.price_facts``). The row is priced at the tier
            the provider reports, never the one the request asked for.
        answered: The provider answered in full and ``error`` is the gateway's
            refusal of the answer, so the call is billed and counted as a success.
        requested_model: The model name the caller sent
            (``RequestContext.requested_model``), stored as-is; None where the
            row bills something other than the model the caller named.

    Returns:
        The computed cost for this request, or None when usage/pricing is absent,
        with the source of the model rate that priced it.

    """
    pricing_source: SettledSource | None = None
    usage_log = UsageLog(
        id=str(uuid.uuid4()),
        workspace_id=workspace_id if workspace_id is not None else await workspace_for_key_id(db, api_key_id),
        api_key_id=api_key_id,
        user_id=user_id,
        timestamp=datetime.now(UTC),
        model=model,
        provider=provider,
        endpoint=endpoint,
        status=_row_status(error=error, attribution=attribution, incomplete=incomplete),
        error_message=stored_error_message(error),
        stream_cut_by=stream_cut_by,
        status_code=status_code,
        error_code=error_code,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        dispatch_ms=dispatch_ms,
        counts_toward_budget=counts_toward_budget,
        policy_name=attribution.policy_name if attribution else None,
        selection_reason=attribution.selection_reason if attribution else None,
        attempt_position=attribution.position if attribution else None,
        attempt_count=attribution.attempt_count if attribution else None,
        request_group_id=attribution.request_group_id if attribution else request_id,
        routing_plan=attribution.routing_plan if attribution else None,
        tags=tags,
        deployment_paid=deployment_paid,
        source_label=source_label,
        requested_model=requested_model,
        safety_identifier=safety_identifier,
    )

    usage_data = usage_override
    if not usage_data and response and isinstance(response, ChatCompletion) and response.usage:
        usage_data = response.usage

    if usage_data:
        usage_log.prompt_tokens = usage_data.prompt_tokens
        usage_log.completion_tokens = usage_data.completion_tokens
        usage_log.total_tokens = usage_data.total_tokens
        usage_log.cache_read_tokens = cache_read_tokens_of(usage_data)
        usage_log.cache_write_tokens = cache_write_tokens_of(usage_data)
        usage_log.cache_write_1h_tokens = cache_write_1h_tokens_of(usage_data)
        usage_log.reasoning_tokens = reasoning_tokens_of(usage_data)
        # Which convention those cache counts were reported under, recorded rather
        # than left to be inferred from the numbers later (mozilla-ai/otari#690).
        usage_log.cache_tokens_in_prompt = cache_tokens_in_prompt_of(usage_data)
        usage_log.provider_latency_ms = provider_latency_ms_of(usage_data, provider_type or provider)

        record_tokens(
            str(provider or ""),
            model,
            usage_data.prompt_tokens,
            usage_data.completion_tokens,
        )

    # A model priced per request owes its flat rate for a successful call whether
    # or not the provider reported usage, and for a stream the client left, which
    # the provider was answering and bills; a failed call owes nothing. So the
    # rate is resolved for those even without usage. A model priced per token is
    # priced only from reported usage, as it always has been.
    succeeded = (error is None or answered) and not incomplete
    owes_request = succeeded or stream_cut_by == "client"
    resolved: ResolvedPricing | None = None
    # The tier the provider served at: its usage's, else its result's or a streamed chunk's, never the one asked for.
    served_tier = service_tier_of(usage_data) if usage_data else None
    if served_tier is None and isinstance(response, ChatCompletion):
        served_tier = response.service_tier
    if served_tier is None:
        served_tier = result_tier
    # Likewise the region it ran in, which only its usage reports.
    served_region = usage_data.inference_geo if usage_data else None
    facts = replace(
        request_facts,
        service_tier=served_tier,
        region=served_region,
        at=request_facts.at or request_started(usage_log),
    )
    if usage_data or owes_request or cost_override is not None:
        # The organization comes off the key, via the workspace already resolved
        # for the row above, so a settled cost uses the same rate the admission
        # gate estimated against. Both lookups are memoized on immutable columns,
        # so this is dictionary reads rather than queries after the first request
        # on a key.
        if prices is not None:
            resolved = await prices.resolve(db, provider, model, deployment_paid=deployment_paid)
        else:
            resolved = await resolve_model_pricing(
                db,
                provider,
                model,
                as_of=usage_log.timestamp,
                organization_id=await organization_for_workspace_id(db, usage_log.workspace_id),
                deployment_paid=deployment_paid,
            )
        # A charge the provider stated settles the call where no rate anybody chose
        # would: an aggregator's price moves with the upstream it routed to.
        reported = (
            charged_as_reported(provider_reported_cost_of(usage_data, provider_type or provider_key(provider)))
            if usage_data and provider and (resolved is None or is_estimated_rate(resolved))
            else None
        )
        priced: tuple[Decimal, dict[str, int], list[ChargeLine]] | None = None
        if reported is not None:
            pricing_source = REPORTED_SOURCE
            usage_log.cost = reported.cost
            usage_log.pricing_source = REPORTED_SOURCE
        elif resolved is not None:
            priced = price_completion(resolved.pricing, usage_data, succeeded=owes_request, facts=facts)
            if priced is None and usage_data and not priced_per_request(resolved.pricing):
                _warn_unpriced_model(f"{provider}:{model}" if provider else model, unit=resolved.pricing.unit)
        elif usage_data:
            _warn_unpriced_model(f"{provider}:{model}" if provider else model)
        if resolved is not None and priced is not None:
            cost, meters, breakdown = priced
            pricing_source = resolved.source
            usage_log.cost = cost
            usage_log.billing_meters = meters
            usage_log.pricing_breakdown = breakdown
            usage_log.pricing_source, usage_log.pricing_reference, usage_log.pricing_effective_at = pricing_provenance(
                resolved
            )

    # When the caller bills a fixed amount without provider usage (e.g. the
    # stream-missing-usage estimate policy), record that amount on the log row
    # so usage_logs.cost stays consistent with the spend that was reconciled.
    # No rate entry produced that amount, so the row names none. A rate no
    # completion meter reads held nothing, so the row keeps no cost.
    if cost_override is not None and estimate_settles(resolved.pricing if resolved is not None else None):
        usage_log.cost = to_usd(cost_override)
        usage_log.pricing_source = None
        usage_log.pricing_reference = None
        usage_log.pricing_effective_at = None

    provider_searches = provider_web_searches_of(usage_data) if usage_data else 0
    if provider_searches and provider:
        # On a copy, so a settlement retried after a failure does not count the provider's searches twice.
        tool_tally = tool_tally.copy() if tool_tally is not None else ToolUsageTally()
        tool_tally.record_provider_searches(
            provider_type or provider_key(provider),
            billed_provider_searches(model, provider_searches),
            deployment_paid=deployment_paid,
            per_request=bills_searches_per_request(model),
        )

    # Gateway-run tool calls are a separate charge from the model's tokens, so they
    # are folded in last: after the token branch (which may not have run at all) and
    # after cost_override (which replaces the token cost, not the whole bill).
    model_cost = usage_log.cost if deployment_paid else None
    tool_cost, paid_tools = await _apply_tool_charges(
        db,
        usage_log,
        tool_tally,
        model_search_rate=model_search_rate(
            resolved.pricing,
            resolved.source,
            # The search is priced at the context the completion's tokens are.
            facts=replace(facts, context=billable_usage_of(usage_data).total_input_tokens if usage_data else None),
        )
        if resolved is not None
        else None,
    )
    if usage_log.cost is not None:
        usage_log.calculated_at = usage_log.timestamp
    else:
        usage_log.tool_cost = None
    deployment_paid_cost = (
        None if model_cost is None and tool_cost is None else (model_cost or Decimal(0)) + (tool_cost or Decimal(0))
    )
    usage_log.deployment_paid_cost = deployment_paid_cost

    # Emitted once here rather than inside the pricing branch so the cost metric
    # tracks the row's total, including tool charges on an unpriced model. A priced
    # row that happens to cost 0 still reports, matching the previous behavior; only
    # a row with no cost at all (None) is skipped.
    if usage_log.cost is not None:
        # The metrics registry speaks float; the row keeps the exact amount.
        record_cost(str(provider or ""), model, float(usage_log.cost))

    # A gateway refusal writes a row too, but no provider was called for it.
    if upstream_attempt:
        record_attempt(
            str(provider or ""),
            model,
            failed=not succeeded,
            status_code=status_code,
            fallback=attribution is not None and attribution.position > 1,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            completion_tokens=usage_log.completion_tokens,
        )

    # Bound only once nothing can raise before the row is queued, so a replacement row can take the capture.
    if native_capture is not None:
        native_capture.bind(usage_log.id)
    await log_writer.put(usage_log)
    return LoggedUsage(usage_log.cost, pricing_source, deployment_paid_cost, paid_tools, usage_log.tool_cost)


async def bills_per_request(
    db: AsyncSession,
    *,
    provider: str | None,
    model: str,
    api_key_id: str | None,
    workspace_id: uuid.UUID | None,
    prices: RequestPrices | None = None,
    deployment_paid: bool = False,
) -> bool:
    """Whether ``model`` is priced per request at the rate :func:`record_usage` will settle it at.

    Such a model owes its flat rate for a successful call whether or not the
    provider reported usage, so a caller deciding what to do about missing usage
    asks this first.
    """
    if prices is not None:
        resolved = await prices.resolve(db, provider, model, deployment_paid=deployment_paid)
    else:
        if workspace_id is None:
            workspace_id = await workspace_for_key_id(db, api_key_id)
        resolved = await resolve_model_pricing(
            db,
            provider,
            model,
            organization_id=await organization_for_workspace_id(db, workspace_id),
            deployment_paid=deployment_paid,
        )
    return resolved is not None and priced_per_request(resolved.pricing)


def _cost_only(
    record: Callable[_P, Coroutine[Any, Any, LoggedUsage]],
) -> Callable[_P, Coroutine[Any, Any, Decimal | None]]:
    async def cost_only(*args: _P.args, **kwargs: _P.kwargs) -> Decimal | None:
        return (await record(*args, **kwargs)).cost

    return cost_only


log_usage = _cost_only(record_usage)
"""Log API usage to the database and return the computed cost (see :func:`record_usage`)."""


def inline_settlement(logged: LoggedUsage) -> SettledCost | None:
    """The inline cost a response carries for ``logged``, if any.

    A priced result carries ``cost_usd`` and ``pricing_source``, and
    ``tool_cost_usd`` unless looking up its tools' prices failed; anything else
    (unpriced model, fixed-amount estimate, no usage) carries none of them.
    """
    if logged.cost is None or logged.pricing_source is None:
        return None
    return SettledCost(
        cost_usd=f"{quantize_cost(logged.cost):.6f}",
        pricing_source=logged.pricing_source,
        tool_cost_usd=None if logged.tool_cost is None else f"{quantize_cost(logged.tool_cost):.6f}",
    )


def _attach_settled_cost(adapter: FormatAdapter[ResultT, Any], result: ResultT, logged: LoggedUsage) -> None:
    """Put a priced non-streaming result's cost on its usage object, never failing the response."""
    settlement = inline_settlement(logged)
    if settlement is None:
        return
    try:
        attached = adapter.attach_cost(result, settlement)
    except Exception as exc:
        logger.warning("Failed to attach inline cost: %s", exc)
        attached = False
    record_inline_cost_settlement("attached" if attached else "unattached")


async def _apply_tool_charges(
    db: AsyncSession,
    usage_log: UsageLog,
    tally: ToolUsageTally | None,
    *,
    model_search_rate: ModelSearchRate | None = None,
) -> tuple[Decimal | None, Mapping[str, ToolUse]]:
    """Fold a request's gateway-run tool calls onto its usage row, returning the part the deployment's account ran.

    Writes the counts under the reserved ``tools`` meter namespace, appends one
    charge line per tool and label, and adds their cost to the row's total and
    records it as the row's ``tool_cost`` (zero where nothing was charged).
    ``None`` where the deployment's account ran nothing with a cost, beside that
    part's calls and cost per gateway-run tool. ``model_search_rate`` prices the
    searches the model's provider ran where the operator priced no row for them.

    Never raises. Settlement must not turn an accounting problem into a failed
    response; the precedent is :func:`log_gateway_rejection`. A pricing lookup that
    fails still leaves the counts on the row, so the work stays visible even when
    it could not be priced.
    """
    if tally is None or tally.is_empty():
        usage_log.tool_cost = Decimal(0)
        return None, NO_TOOLS

    tool_meters = tally.meters()
    if tally.overflowed:
        logger.warning(
            "Tool usage tally exceeded %d distinct tool names; the remainder is recorded under '%s'.",
            MAX_TOOL_NAMES,
            OVERFLOW_TOOL_NAME,
        )

    def commit_meters() -> None:
        meters = dict(usage_log.billing_meters or {})
        meters[TOOL_METER_NAMESPACE] = tool_meters
        usage_log.billing_meters = meters

    calls = tally.label_calls()
    if not calls:
        commit_meters()
        usage_log.tool_cost = Decimal(0)
        return None, NO_TOOLS
    try:
        charges = await price_tool_calls(
            db,
            calls,
            as_of=usage_log.timestamp,
            organization_id=await organization_for_workspace_id(db, usage_log.workspace_id),
            model_search_rate=model_search_rate,
        )
    except DATABASE_ERRORS as exc:
        logger.error(
            "Failed to price gateway tool calls; counts recorded without cost: %s", describe_database_error(exc)
        )
        commit_meters()
        return None, NO_TOOLS

    # The rate is stored per row, not just the cost, so per-tool spend stays
    # aggregatable in SQL (the row's own ``cost`` mixes tokens and tools) and a
    # historical row keeps the rate it was billed at after a price change.
    for tool_name, unit_rate in charges.unit_rates.items():
        if tool_name in tool_meters:
            tool_meters[tool_name]["unit_rate"] = float(unit_rate)
    commit_meters()

    if charges.lines:
        usage_log.pricing_breakdown = list(usage_log.pricing_breakdown or []) + charges.lines
    usage_log.tool_cost = charges.total
    if charges.total:
        usage_log.cost = (usage_log.cost or Decimal(0)) + charges.total
    for unpriced in charges.unpriced:
        logger.warning(
            "Gateway tool '%s' ran %d time(s) as '%s' with no reported cost and no pricing; recorded without cost. "
            "Price it with POST /api/v1/pricing using %s.",
            unpriced.tool,
            unpriced.calls,
            unpriced.label,
            describe_rate_key(unpriced.rate_key),
        )
    tools = {
        name: ToolUse(calls=calls, amount=amount) for name, (calls, amount) in charges.deployment_paid_tools.items()
    }
    return charges.deployment_paid_total or None, tools


def _settled_tokens(usage: CompletionUsage | None) -> int:
    """The measured total a token ceiling settles against, or zero when unreported."""
    return max(int(usage.total_tokens or 0), 0) if usage is not None else 0


def _handle_counts_toward_budget(reservation: ReservationHandle | None) -> bool:
    """Row-level budget flag for a settled request, derived from its reservation.

    A missing reservation (a path that reserved nothing) is treated as
    counting: only an explicit budget-exempt handle marks the row false.
    """
    return reservation.counts_toward_budget if reservation is not None else True


async def charge_deployment_paid(
    charge: DeploymentCharge | None,
    db: AsyncSession,
    cost: Decimal | None,
    *,
    tools: Mapping[str, ToolUse],
    provider: Any,
    model: str,
    expects_cost: bool,
    tool_funding: DeploymentCharge | None = None,
    key: str | None = None,
) -> None:
    """Settle what the deployment's account ran on ``db``, before the request's reservation settles.

    ``cost`` is the row's ``LoggedUsage.deployment_paid_cost``, and ``tools`` its
    ``deployment_paid_tools``. ``charge`` is set
    when the model call was deployment-paid, and ``tool_funding`` when a gateway
    tool was admitted to run on the deployment's account; either charges it, so
    tool calls are charged whoever paid for the model call. ``expects_cost``
    speaks for the model alone, so a request whose model the organization pays for
    is never reported as unpriced. One charge per settled request: a tool loop's
    rounds settle as one row, and so as one charge. ``key`` is that charge's
    idempotency key, for a caller that may settle it again.
    """
    funding = charge if charge is not None else tool_funding
    if funding is None:
        return
    await funding.settle(
        cost,
        tools=tools,
        model=model,
        description=f"{provider}:{model}",
        expects_cost=expects_cost and charge is not None,
        savepoint=db.begin_nested,
        key=key,
    )


async def release_reservation(ctx: RequestContext) -> None:
    """Refund the request's budget reservation, if one was taken.

    No-op for requests that reserved nothing. Use this
    before raising on any path that rejects the request after
    :func:`resolve_request_context` pre-debited the estimate; otherwise the
    held amount shrinks the user's budget until the reservation sweep reclaims
    it, which is the only thing that ever gives it back (the budget reset zeroes
    spend and leaves the hold in place).

    When ``ctx.tool_charge`` is set, its failure row already carries what the request
    ran (gateway-run tool calls, tool-loop rounds a provider answered), so the
    reservation is *reconciled* to that amount rather than refunded: a refund releases
    the hold without recording spend, which would leave the charge visible in the
    activity log and missing from the budget it should have consumed.
    """
    if ctx.rate_limit_grant is not None:
        await ctx.rate_limit_grant.settle(ctx.tool_charge_tokens)
    billable = bool(ctx.tool_charge or ctx.tool_charge_tokens)
    if ctx.reservation is None:
        if not billable and ctx.sponsorship_claimed:
            await _hand_back_sponsorship(ctx)
            await release_session(ctx.db)
        return
    if billable:
        await reconcile_reservation(ctx.db, ctx.reservation, ctx.tool_charge, actual_tokens=ctx.tool_charge_tokens)
        return
    # The refund commits what is written before it, so the claim goes back with the hold.
    await _hand_back_sponsorship(ctx)
    await refund_reservation(ctx.db, ctx.reservation)


async def throttle_early_rejection(raw_request: Request, user_id: str) -> bool:
    """Charge a pre-rate-limit refusal to ``user_id``'s bucket, reporting the verdict.

    The user/key mismatch gate is the one rejection that fires *before*
    ``check_rate_limit`` on both request scaffolds (every other gate that logs,
    the allow-list, the budget, an unresolvable selector, sits after it). Logging
    it unconditionally would therefore let a valid key loop mismatched requests
    and append a usage row per request without ever being throttled: DB write
    amplification plus an inflated error count on its own key. Consuming a slot
    here makes that loop self-limiting.

    Returns True when the request is now over the limit, meaning the caller must
    skip the row (the same outcome a throttled request already gets at the gates
    below, which never run). The 429 is deliberately swallowed rather than
    raised: the mismatch keeps answering 403, because which error a client sees
    must not depend on how the gateway chose to record it.
    """
    try:
        await check_rate_limit(raw_request, user_id)
    except HTTPException:
        return True
    return False


async def log_gateway_rejection(
    *,
    db: AsyncSession,
    log_writer: LogWriter,
    api_key_id: str | None,
    user_id: str | None,
    model: str,
    provider: str | None,
    endpoint: str,
    detail: str,
    status_code: int,
    started_at: float | None,
    request_id: str | None = None,
    tags: dict[str, str] | None = None,
    safety_identifier: str | None = None,
    requested_model: str | None = None,
    source_label: str | None = None,
    error_code: str | None = None,
) -> None:
    """Record a request the gateway itself refused before any provider was called.

    Gateway-side rejections used to raise without writing anything, so an
    operator had no way to see that live traffic was being dropped: the activity
    log showed nothing and the dashboard's failure count read 0 for the duration
    of the incident. The row carries ``status="error"`` (what the count and its
    drill-down read) and no cost, so it makes the drop visible and countable
    without ever moving spend or the budget.

    Callers own the reservation: refund it before calling this, exactly as the
    pre-existing rejection sites do. Nothing here touches the budget.

    ``status_code`` is the status the caller is about to return, and it is
    required rather than optional: a rejection row without one classifies as
    ``unknown`` in the failure taxonomy (``errors_by_status_code``), which is
    indistinguishable from a pre-column historical row. It is always statically
    known here, since these are the gateway's own refusals rather than upstream
    faults, so there is nothing to infer from an exception.

    ``counts_toward_budget`` is always True. The dashboard classifies
    ``counts_toward_budget=False`` rows as imported usage and offers them for
    bulk delete and set-price, which must never happen to a row the gateway
    wrote itself. There is no cost on these rows for the flag to gate, so
    pinning it True is safe even for a key flagged ``exclude_from_budget``.

    Some rejections deliberately stay unlogged, and for three different reasons.
    An authentication failure (401) is refused before any user is known: the
    column is nullable, so a NULL-user row would insert fine, but it could not be
    attributed, acted on, or filtered, and writing one would let an
    unauthenticated caller append to the usage table. ``user_id=None`` is
    therefore a no-op here. A 404 for a user that does not exist is skipped for a
    harder reason: ``usage_logs.user_id`` is a foreign key to ``users``, so that
    row could not be inserted at all. A rate-limit rejection (429) is skipped
    because a throttle is expected, self-limiting behavior rather than dropped
    traffic; the client-driven gates that do log (a selector that no longer
    resolves, a model outside an allow-list) are neither self-limiting nor
    expected, which is why the asymmetry is deliberate.

    Every gate that does log sits behind ``check_rate_limit``, so the rows a
    single key can append are bounded by its user's RPM. The one gate that fires
    earlier, the user/key mismatch, charges the bucket itself through
    :func:`throttle_early_rejection` to keep that bound.

    Writing the row is best-effort. Every caller logs and then re-raises the
    rejection it was already going to return, so an exception escaping here
    would replace a clean 403 or 400 with a 500 and make an unhealthy log writer
    look like a broken gateway to the client. Observability must not change the
    response contract, so a failure is swallowed and reported to the gateway log
    instead. ``SingleLogWriter`` already absorbs ``SQLAlchemyError`` itself, so
    what this catches is the rest (session setup or teardown, a writer whose
    queue is gone). Nothing leaks by dropping the row: every call site refunds
    its reservation before calling this, never after.
    """
    if user_id is None:
        return
    try:
        await log_usage(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            model=model,
            provider=provider,
            endpoint=endpoint,
            user_id=user_id,
            error=detail,
            status_code=status_code,
            error_code=error_code,
            latency_ms=_elapsed_ms(started_at),
            counts_toward_budget=True,
            request_id=request_id,
            tags=tags,
            safety_identifier=safety_identifier,
            upstream_attempt=False,
            requested_model=requested_model,
            source_label=source_label,
        )
    except Exception:
        # Deliberately broad, and deliberately not re-raised: see the docstring.
        # asyncio.CancelledError derives from BaseException, so a cancelled
        # request still unwinds rather than being swallowed here. Logged with the
        # traceback, because a swallowed exception is the only evidence an
        # operator gets that the writer or its session is unhealthy.
        logger.exception("Failed to record gateway rejection for %s on %s", user_id, endpoint)


async def _log_failure_and_refund(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    provider: Any,
    model: str,
    error: str,
    status_code: int | None = None,
    attribution: RoutingAttribution | None = None,
    tool_tally: ToolUsageTally | None = None,
    usage: CompletionUsage | None = None,
    charge_key: str | None = None,
    error_code: str | None = None,
    native_capture: NativeToolCapture | None = None,
) -> None:
    """Record a request-level failure and release its reservation.

    ``attribution`` carries the routing context onto the error row. A failed
    request is precisely when an operator most needs to know which policy was
    involved and how far down its chain the request got, so leaving it off would
    blank out the attribution on the rows that matter most.

    When gateway-run tool calls happened before the failure, their cost is
    reconciled rather than refunded: ``refund_reservation`` releases the hold
    *without* writing spend, which would leave the cost visible on the row and
    absent from ``users.spend``. ``usage`` is settled the same way: the tokens
    of the tool-loop rounds the provider answered before the failure.

    A row that cannot be written leaves nothing to settle, so the hold is refunded
    rather than left for the sweeper, whether the failure is the row's own or one
    raised on the way out.
    """
    if ctx.rate_limit_grant is not None:
        await ctx.rate_limit_grant.settle(_settled_tokens(usage))
    settled = False
    try:
        logged = await record_usage(
            request_facts=ctx.price_facts,
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            model=model,
            provider=provider,
            endpoint=adapter.endpoint,
            user_id=ctx.user_id,
            usage_override=usage,
            native_capture=native_capture,
            error=error,
            status_code=status_code,
            error_code=error_code,
            latency_ms=_elapsed_ms(ctx.started_at),
            dispatch_ms=_dispatch_ms(ctx),
            counts_toward_budget=_handle_counts_toward_budget(ctx.reservation),
            attribution=attribution,
            tool_tally=tool_tally,
            workspace_id=ctx.workspace_id,
            request_id=ctx.request_id,
            tags=ctx.tags,
            source_label=ctx.source_label,
            requested_model=ctx.requested_model,
            safety_identifier=ctx.upstream_user,
            prices=ctx.prices,
            deployment_paid=ctx.deployment_charge is not None,
        )
        if ctx.reservation is not None:
            if cost := logged.cost:
                await charge_deployment_paid(
                    ctx.deployment_charge,
                    ctx.db,
                    logged.deployment_paid_cost,
                    tools=logged.deployment_paid_tools,
                    provider=provider,
                    model=model,
                    expects_cost=False,
                    tool_funding=ctx.tool_funding,
                    key=charge_key,
                )
                await reconcile_reservation(ctx.db, ctx.reservation, cost, actual_tokens=_settled_tokens(usage))
            elif tokens := _settled_tokens(usage):
                # A free model's answered rounds still count against a token ceiling, as a stream's do.
                await reconcile_reservation(ctx.db, ctx.reservation, Decimal(0), actual_tokens=tokens)
            else:
                await _hand_back_sponsorship(ctx)
                await refund_reservation(ctx.db, ctx.reservation)
            settled = True
    finally:
        if not settled and ctx.reservation is not None:
            await _hand_back_sponsorship(ctx)
            await refund_reservation(ctx.db, ctx.reservation)


async def _settle_answer(
    ctx: RequestContext,
    provider: Any,
    model: str,
    logged: LoggedUsage,
    usage: CompletionUsage | None,
    *,
    key: str,
    missing_usage: MissingUsageSettlement | None = None,
) -> None:
    """Charge and settle the answer ``logged`` recorded, in the transaction the reservation's settlement commits.

    Charged under ``key``, so settling it again after a commit that raised charges it once. ``missing_usage``
    is how an answer the provider returned without usage settles (see :func:`_missing_usage_settlement`);
    ``None`` for a row whose cost and tokens are what the call itself reported.
    """
    if ctx.reservation is None:
        return
    if missing_usage is not None and missing_usage.allow_free and not logged.cost:
        await refund_reservation(ctx.db, ctx.reservation)
        return
    if missing_usage is None:
        settled_tokens = _settled_tokens(usage)
    elif missing_usage.allow_free:
        # "Free" is about the tokens the provider never reported, not about gateway
        # tool calls the row records and the request owes for.
        settled_tokens = 0
    else:
        # The provider reported no count, and zero is certainly not what this used. The serving model's own
        # size rather than the hold, which a fallover's top-ups grew past it, and which is nothing at all on
        # the per-user leg for a user whose only ceiling is scoped.
        settled_tokens = missing_usage.settled_tokens
    await charge_deployment_paid(
        ctx.deployment_charge,
        ctx.db,
        logged.deployment_paid_cost,
        tools=logged.deployment_paid_tools,
        provider=provider,
        model=model,
        expects_cost=missing_usage is None,
        tool_funding=ctx.tool_funding,
        key=key,
    )
    await reconcile_reservation(ctx.db, ctx.reservation, logged.cost or Decimal(0), actual_tokens=settled_tokens)


async def _discard_uncommitted(ctx: RequestContext) -> None:
    """Roll back what a failed settlement wrote, so the failure path settles the request once."""
    try:
        await ctx.db.rollback()
    except DATABASE_ERRORS as exc:
        logger.warning("Could not roll back a failed settlement: %s", describe_database_error(exc))


async def _release_after_failure(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    provider: Any,
    model: str,
    exc: BaseException,
    *,
    error: str,
    status_code: int,
    tool_tally: ToolUsageTally,
    logged: bool,
    native_capture: NativeToolCapture | None = None,
) -> None:
    """Release the reservation of a request that ``exc`` ended, billing first what its tool loop ran.

    A refusal of the gateway's own (an ``HTTPException``) or an unreachable
    sandbox can end a tool loop after the provider answered rounds and the
    gateway ran tools, which the provider and the tools' accounts billed. Those
    are recorded and charged as any failure's answered rounds are. ``logged``
    says a plan's failure row already did, so it is not written twice.
    """
    usage = answered_rounds_usage(adapter, exc)
    if logged or (usage is None and tool_tally.is_empty()):
        await release_reservation(ctx)
        return
    await _log_failure_and_refund(
        ctx,
        adapter,
        provider,
        model,
        error,
        status_code,
        attribution=_failure_attribution(ctx),
        tool_tally=tool_tally,
        usage=usage,
        error_code=error_code_of(exc.headers) if isinstance(exc, HTTPException) else None,
        native_capture=native_capture,
    )


# ---------------------------------------------------------------------------
# Backend dispatch (the single copy of the mcp / sandbox / web_search ladder)
# ---------------------------------------------------------------------------


def _round_gate_of(tool_ctx: ToolContext) -> RoundGate | None:
    """The round gate in force for this request, or ``None``."""
    return tool_ctx.round_gate if tool_ctx.round_gate is not None and tool_ctx.round_gate.in_force else None


def _container_loop_option(adapter: FormatAdapter[Any, Any], backend: Any) -> dict[str, Any]:
    """The lease the Messages loop reports on its response, presence-encoded like the rest.

    Only the Messages dialect has a field for it, Anthropic's ``container``. The
    Responses items already carry the id, and every dialect gets the headers.
    """
    lease = getattr(backend, "lease", None)
    # An isinstance check rather than a None check: a test double stands in for
    # the backend here, and an attribute it never defined is not a lease.
    if not isinstance(lease, ContainerLease) or adapter.name != "messages":
        return {}
    return {"container": lease}


def _container_headers(lease: ContainerLease | None) -> dict[str, str]:
    """The response headers that name the held sandbox, for dialects with no field for it."""
    if lease is None:
        return {}
    return {
        "Otari-Container-Id": lease.container_id,
        "Otari-Container-Expires-At": lease.expires_at.isoformat(),
    }


def _declared_tool_names(tools: list[dict[str, Any]] | None) -> frozenset[str]:
    """The names of the tools a request declares for its client to run, in any of the three formats."""
    names: set[str] = set()
    for tool in tools or []:
        function = tool.get("function")
        name = function.get("name") if isinstance(function, dict) else tool.get("name")
        if isinstance(name, str):
            names.add(name)
    return frozenset(names)


@dataclass(frozen=True)
class _OpenedTools:
    """The tool backends one request opened, as the pool its tool loop drives."""

    pool: ToolBackend
    # The entered sandbox, whose lease the Messages loop reports. ``None`` without one.
    sandbox: SandboxBackend | None


async def _open_tool_backends(
    adapter: FormatAdapter[Any, Any], tool_ctx: ToolContext, stack: AsyncExitStack
) -> _OpenedTools:
    """Open each tool backend the request declared on ``stack``, combined into one pool when there are several.

    The MCP servers open first, so a request whose servers shadow a built-in tool any
    of its attempts runs here is refused before a sandbox is leased. The built-in
    backends come first in the pool, so a call that more than one backend owns reaches
    the gateway's own.
    """
    mcp: MCPClientPool | None = None
    if tool_ctx.mcp_server_configs:
        try:
            mcp = await stack.enter_async_context(
                MCPClientPool(
                    tool_ctx.mcp_server_configs,
                    tally=tool_ctx.tally,
                    trace=tool_ctx.trace,
                    ceded_tool_names=tool_ctx.reserved_tool_names | _declared_tool_names(tool_ctx.remaining_user_tools),
                    contacts=mcp_server_contacts,
                )
            )
        except McpConnectionUnavailableError as exc:
            raise domain_error(adapter, exc) from exc
        except McpServerDeclarationError as exc:
            # A request's own server whose allowed_tools names a tool it does not offer.
            raise domain_error(adapter, exc) from exc
        try:
            refuse_shadowed_builtin_tools(mcp, tool_ctx.reserved_tool_names)
        except McpServerDeclarationError as exc:
            raise domain_error(adapter, exc) from exc
    backends: list[ToolBackend] = []
    if tool_ctx.use_web_search or tool_ctx.use_web_fetch:
        backends.extend([await stack.enter_async_context(backend) for backend in tool_ctx.build_web_backends()])
    sandbox: SandboxBackend | None = None
    if tool_ctx.use_sandbox:
        sandbox = await stack.enter_async_context(tool_ctx.build_sandbox_backend())
        backends.append(sandbox)
    if mcp is not None:
        backends.append(mcp)
    # A server that refused the user's token at connect time, whose sign-in is over, gets a stand-in too.
    signed_out = [
        McpSignInNeeded(
            server_id=exc.mcp_server_id,
            name=cfg.name,
            purpose_hint=cfg.purpose_hint,
            user_id=exc.user_id,
            reason=McpSignInReason.NOT_SIGNED_IN,
        )
        for cfg, exc in (mcp.signed_out if mcp is not None else [])
    ]
    if tool_ctx.mcp_sign_in or signed_out:
        taken = {tool["function"]["name"] for backend in backends for tool in backend.openai_tools}
        backends.append(
            McpSignInBackend(
                [*tool_ctx.mcp_sign_in, *signed_out],
                mint=lambda server_id, user_id: McpConnectionService.sign_in_link(
                    tool_ctx.config, server_id=server_id, user_id=user_id, workspace_id=tool_ctx.workspace_id
                ),
                link_prefix=McpConnectionService.sign_in_link_prefix(tool_ctx.config),
                taken=taken | tool_ctx.reserved_tool_names | _declared_tool_names(tool_ctx.remaining_user_tools),
            )
        )
    if (guardrails := tool_ctx.guardrails) is not None and guardrails.guards_tools:
        backends = [screened_backend(backend, guardrails) for backend in backends]
    return _OpenedTools(pool=backends[0] if len(backends) == 1 else CombinedToolBackend(backends), sandbox=sandbox)


# The connect timeout the anthropic and openai SDKs default to. Only the response
# needs the long budget; a short connect keeps failover off a dead provider fast.
_PROVIDER_CONNECT_TIMEOUT_S = 5.0
# Providers whose one set of call kwargs reaches both OpenAI's SDK (httpx) and
# Anthropic's (httpx2). Neither SDK accepts the other's ``Timeout``, so they get
# plain seconds, and a long connect with it.
_BOTH_SDK_PROVIDERS = frozenset({LLMProvider.DEEPSEEK, LLMProvider.META})


def _with_provider_timeout(kwargs: dict[str, Any], config: GatewayConfig) -> dict[str, Any]:
    """``kwargs`` with ``provider_request_timeout_seconds``, when the provider takes a per-request timeout.

    Without one the anthropic SDK refuses a non-streaming call whose ``max_tokens``
    could outlast its default limit. A ``native`` provider's SDK takes a
    ``Timeout`` (httpx2's for Anthropic's SDK, httpx's otherwise), so its
    connect stays short; a ``mapped`` one converts a float into its own
    setting. any-llm rejects any timeout for an ``unsupported`` provider, and
    for a pre-built client it cannot rebuild (Bedrock's bearer-token shape), so
    those keep their client's own timeout, as does a client the operator gave a
    ``timeout`` in ``client_args``.
    """
    client_args = kwargs.get("client_args") or {}
    if "timeout" in client_args or "client" in client_args:
        return kwargs
    provider = kwargs.get("provider")
    try:
        if provider is None:
            provider, _ = AnyLLM.split_model_provider(kwargs["model"])
        provider_class = AnyLLM.get_provider_class(provider)
        support = provider_class.TIMEOUT_SUPPORT
    except (KeyError, TypeError, ValueError, ImportError, AttributeError, AnyLLMError):
        # Unresolvable here means unresolvable in any-llm too, which reports it.
        return kwargs
    seconds = config.provider_request_timeout_seconds
    connect = min(seconds, _PROVIDER_CONNECT_TIMEOUT_S)
    if support == "native" and issubclass(provider_class, BaseAnthropicProvider):
        return {**kwargs, "timeout": httpx2.Timeout(seconds, connect=connect)}
    if support == "native" and LLMProvider(provider) not in _BOTH_SDK_PROVIDERS:
        return {**kwargs, "timeout": httpx.Timeout(seconds, connect=connect)}
    if support in ("native", "mapped"):
        return {**kwargs, "timeout": seconds}
    return kwargs


async def dispatch_non_stream(
    *,
    adapter: FormatAdapter[ResultT, Any],
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    on_first_response: Callable[[], None] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> ResultT:
    """Non-streaming dispatch: plain provider call, or the tool loop over every
    backend the request declared (MCP pool / sandbox / web retrieval), opened for
    the duration of the loop. ``on_dispatch`` runs once the backends are open,
    right before the first provider call.
    """
    call_kwargs = clamp_output_cap(
        _with_provider_timeout(call_kwargs, tool_ctx.config), tool_ctx.output_cap, adapter.name
    )
    if not tool_ctx.use_tool_loop:
        if on_dispatch is not None:
            on_dispatch()
        options = {"native_capture": native_capture} if native_capture is not None else {}
        return await adapter.call_provider(call_kwargs, **options)

    async with AsyncExitStack() as stack:
        opened = await _open_tool_backends(adapter, tool_ctx, stack)
        kwargs = adapter.inject_hints(call_kwargs, opened.pool.purpose_hints(), header=tool_ctx.tools_header)
        if on_dispatch is not None:
            on_dispatch()
        return await adapter.run_tool_loop(
            kwargs,
            opened.pool,
            tool_ctx.max_tool_iterations,
            on_first_response,
            native_tools=tool_ctx.native_tools(adapter.name),
            use_budget=tool_ctx.use_budget,
            round_gate=_round_gate_of(tool_ctx),
            native_capture=native_capture,
            **_container_loop_option(adapter, opened.sandbox),
        )


class _ToolBackendKind(StrEnum):
    """The kind of tool backend a streamed request holds open, as its log lines name it."""

    MCP = "MCP"
    SANDBOX = "sandbox"
    WEB_RETRIEVAL = "web retrieval"
    COMBINED = "combined"

    @classmethod
    def of(cls, tool_ctx: ToolContext) -> _ToolBackendKind:
        declared = [
            kind
            for kind, used in (
                (cls.MCP, bool(tool_ctx.mcp_server_configs) or bool(tool_ctx.mcp_sign_in)),
                (cls.SANDBOX, tool_ctx.use_sandbox),
                (cls.WEB_RETRIEVAL, tool_ctx.use_web_search or tool_ctx.use_web_fetch),
            )
            if used
        ]
        return declared[0] if len(declared) == 1 else cls.COMBINED


async def _close_tool_backend(closing: Awaitable[object], kind: _ToolBackendKind) -> None:
    """Await a tool backend's close, logging an ordinary failure rather than raising it.

    A failed close must not replace or cut off what the stream produced, but a cancellation still propagates.
    """
    try:
        await closing
    except BaseExceptionGroup as group:
        ordinary, fatal = group.split(Exception)
        if ordinary is not None:
            logger.warning("The %s tool backend failed to close: %s", kind, failure_class(ordinary))
        if fatal is not None:
            raise fatal from None
    except Exception as exc:
        logger.warning("The %s tool backend failed to close: %s", kind, failure_class(exc))


async def _enter_tool_backends(
    adapter: FormatAdapter[Any, Any], tool_ctx: ToolContext, stack: AsyncExitStack
) -> _OpenedTools:
    """:func:`_open_tool_backends`, closing whatever it entered on ``stack`` when it raises."""
    try:
        # May raise SandboxNotReachableError or a refusal.
        return await _open_tool_backends(adapter, tool_ctx, stack)
    except BaseException as exc:
        await _close_tool_backend(stack.__aexit__(type(exc), exc, exc.__traceback__), _ToolBackendKind.of(tool_ctx))
        raise


async def _opening_backend_stream(
    adapter: FormatAdapter[Any, ChunkT],
    kwargs: dict[str, Any],
    tool_ctx: ToolContext,
    on_first_response: Callable[[], None] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncIterator[ChunkT]:
    """The tool loop's stream, opening its backends on the first read."""
    stack = AsyncExitStack()
    opened = await _enter_tool_backends(adapter, tool_ctx, stack)
    if on_dispatch is not None:
        on_dispatch()
    async with contextlib.aclosing(
        _eager_backend_stream(adapter, kwargs, opened, stack, tool_ctx, on_first_response, native_capture)
    ) as stream:
        async for event in stream:
            yield event


async def _eager_backend_stream(
    adapter: FormatAdapter[Any, ChunkT],
    kwargs: dict[str, Any],
    opened: _OpenedTools,
    stack: AsyncExitStack,
    tool_ctx: ToolContext,
    on_first_response: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncGenerator[ChunkT]:
    # The backends on ``stack`` were entered by the caller; this generator
    # closes them once the stream finishes or errors, and hands them the error
    # so a backend can abandon work nobody will read.
    kind = _ToolBackendKind.of(tool_ctx)
    try:
        hinted = adapter.inject_hints(kwargs, opened.pool.purpose_hints(), header=tool_ctx.tools_header)
        stream = adapter.open_tool_loop_stream(
            hinted,
            opened.pool,
            tool_ctx.max_tool_iterations,
            native_tools=tool_ctx.native_tools(adapter.name),
            use_budget=tool_ctx.use_budget,
            round_gate=_round_gate_of(tool_ctx),
            native_capture=native_capture,
            on_first_response=on_first_response,
            rounds=tool_ctx.rounds,
            **_container_loop_option(adapter, opened.sandbox),
        )
        try:
            async for event in stream:
                yield event
        finally:
            await close_stream_quietly(stream)
    except BaseException as exc:
        await _close_tool_backend(stack.__aexit__(type(exc), exc, exc.__traceback__), kind)
        raise
    await _close_tool_backend(stack.aclose(), kind)


async def open_stream(
    *,
    adapter: FormatAdapter[Any, ChunkT],
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    on_first_response: Callable[[], None] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncIterator[ChunkT]:
    """Open the upstream stream for a single-attempt streaming request.

    A provider stream, and a tool loop, is held for its first chunk
    (:func:`hold_for_first_chunk`), so a provider failure before any output raises
    here, where a routing walk can still fall over. A tool loop calls
    ``on_first_response`` once its first provider round has ended, since the
    gateway's tools may run before anything reaches the hold.

    The tool backends open before the response commits, so a backend-unreachable
    error or a refused MCP tool name surfaces as an HTTP error rather than landing
    in the SSE channel after a 200 OK. With a hold, opening counts toward its
    window, so a slow MCP server cannot keep the headers waiting past it; a backend
    slower than that still opens, and its failure arrives as an error event.

    When a guardrail reads the answer, the stream is held for it on its way
    out (:func:`guarded_stream`). ``on_dispatch`` runs once any backends are
    open, right before the first provider call.
    """
    stream = await _open_unguarded_stream(
        adapter, tool_ctx, call_kwargs, on_first_response, on_dispatch, native_capture
    )
    guardrails = tool_ctx.guardrails
    if guardrails is None or not guardrails.reads_answer:
        return stream
    return guarded_stream(stream, guardrails, adapter.name, adapter.extract_stream_usage)


async def _open_unguarded_stream(
    adapter: FormatAdapter[Any, ChunkT],
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    on_first_response: Callable[[], None] | None,
    on_dispatch: Callable[[], None] | None = None,
    native_capture: NativeToolCapture | None = None,
) -> AsyncIterator[ChunkT]:
    kwargs = adapter.prepare_stream_kwargs(clamp_output_cap(call_kwargs, tool_ctx.output_cap, adapter.name))

    if not tool_ctx.use_tool_loop:
        if on_dispatch is not None:
            on_dispatch()
        options = {"native_capture": native_capture} if native_capture is not None else {}
        stream = await adapter.open_provider_stream(kwargs, **options)
        if native_capture is not None:
            stream = native_capture.stream(stream)
        return await hold_for_first_chunk(stream, tool_ctx.config)

    if tool_ctx.config.streaming_first_chunk_hold_ms > 0:
        return await hold_for_first_chunk(
            _opening_backend_stream(adapter, kwargs, tool_ctx, on_first_response, on_dispatch, native_capture),
            tool_ctx.config,
        )
    stack = AsyncExitStack()
    opened = await _enter_tool_backends(adapter, tool_ctx, stack)
    # The response's timing headers are built before this generator is first read,
    # so the dispatch is noted now that the backends are open rather than on that read.
    if on_dispatch is not None:
        on_dispatch()
    return _eager_backend_stream(adapter, kwargs, opened, stack, tool_ctx, on_first_response, native_capture)


# ---------------------------------------------------------------------------
# Streaming settlement (the single copy of the callback bundle)
# ---------------------------------------------------------------------------


_RESPONSES_OUTPUT_DELTAS = (
    "output_text.delta",
    "function_call_arguments.delta",
    "custom_tool_call_input.delta",
    "reasoning_text.delta",
    "reasoning_summary_text.delta",
)
# The field of a Messages content_block_delta that carries each kind of output.
_MESSAGES_DELTA_FIELDS = {"text_delta": "text", "input_json_delta": "partial_json", "thinking_delta": "thinking"}


def _streamed_text_chars(chunk: Any) -> int:
    """Characters of output a Chat chunk, a Responses event or a Messages event carries.

    Text, tool-call arguments and reasoning all count, since the provider bills each as output.
    """
    if choices := getattr(chunk, "choices", None):
        deltas = [getattr(choice, "delta", None) for choice in choices]
        parts = [
            part
            for delta in deltas
            for part in (
                getattr(delta, "content", None),
                getattr(getattr(delta, "reasoning", None), "content", None),
                *(
                    getattr(getattr(call, "function", None), "arguments", None)
                    for call in getattr(delta, "tool_calls", None) or []
                ),
            )
        ]
    elif str(getattr(chunk, "type", "")).endswith(_RESPONSES_OUTPUT_DELTAS):
        parts = [getattr(chunk, "delta", None)]
    elif getattr(chunk, "type", None) == "content_block_delta" and (delta := getattr(chunk, "delta", None)) is not None:
        field = _MESSAGES_DELTA_FIELDS.get(getattr(delta, "type", None) or "")
        parts = [getattr(delta, field, None)] if field else []
    else:
        return 0
    return sum(len(part) for part in parts if isinstance(part, str))


def _is_final_usage(chunk: Any) -> bool:
    """Whether a chunk that carries usage carries the provider's last word on it.

    A Chat chunk's usage is final on an empty-choices usage chunk or one that finishes a choice, a Messages
    event's on ``message_delta`` (``message_start`` reports only the input), and a Responses event's on the
    event that ends the response.
    """
    kind = str(getattr(chunk, "type", ""))
    if kind:
        return kind in {"message_delta", "response.completed", "response.incomplete", "response.failed"}
    choices = getattr(chunk, "choices", None)
    return not choices or any(getattr(choice, "finish_reason", None) for choice in choices)


def build_streaming_response(
    *,
    adapter: FormatAdapter[Any, ChunkT],
    stream: AsyncIterator[ChunkT],
    provider: Any,
    model: str,
    config: GatewayConfig,
    db: AsyncSession,
    log_writer: LogWriter,
    report_refusal: Callable[[BaseException], None],
    api_key_id: str | None,
    user_id: str | None,
    rate_limit_info: RateLimitInfo | None,
    reservation: ReservationHandle | None,
    started_at: float | None = None,
    dispatch_ms: Callable[[], int | None] = lambda: None,
    request_id: str | None = None,
    display_model: str | None = None,
    attribution: RoutingAttribution | None = None,
    tool_tally: ToolUsageTally | None = None,
    workspace_id: uuid.UUID | None = None,
    organization_id: uuid.UUID | None = None,
    provider_type: str | None = None,
    extra_headers: dict[str, str] | None = None,
    rate_limit_grant: RateLimitGrant | None = None,
    tags: dict[str, str] | None = None,
    prices: RequestPrices | None = None,
    tool_loop: bool = False,
    deployment_charge: DeploymentCharge | None = None,
    tool_funding: DeploymentCharge | None = None,
    source_label: str | None = None,
    safety_identifier: str | None = None,
    automatic_observation: AutomaticObservation | None = None,
    prompt_chars: int | None = None,
    estimate_inputs: EstimateInputs | None = None,
    uow: UnitOfWork | None = None,
    price_facts: PriceFacts = NO_FACTS,
    requested_model: str | None = None,
    terminal_prefix: TerminalPrefix | None = None,
    loop_rounds: LoopRounds | None = None,
    native_capture: NativeToolCapture | None = None,
) -> StreamingResponse:
    """Wrap an already-opened upstream stream in an SSE response.

    ``attribution`` is carried onto every usage row these callbacks write, so a
    streamed request through a routing policy is as legible after the fact as a
    non-streamed one. Without it the serving row of a streamed fallover would
    carry no ``request_group_id``, and the absorbed attempt it belongs to would be
    an orphan.

    This is the only place the streaming settlement callbacks are built, so
    every format gets identical reservation handling:

    * ``on_complete``: write the usage log and reconcile the reservation
      against actual cost.
    * ``on_no_usage``: stream finished without usage data; settle per
      ``stream_missing_usage_policy`` instead of silently billing $0.
    * ``on_error``: report/log the failure and refund the reservation. A stream
      the upstream ended without the format's completion event lands here too
      (:class:`IncompleteStreamError`), so the caller gets an SSE error instead of
      an empty 200. ``tool_loop`` only labels that case's log line.
    * ``on_incomplete``: client disconnected mid-stream; refund so the
      reservation does not leak, after billing what it owes, the tool-loop
      rounds in ``loop_rounds`` among it.

    A stream that fails or is abandoned after the provider reported usage (an
    Anthropic ``message_start`` carries the input tokens) still owes for those
    tokens, so ``on_error`` and ``on_incomplete`` price what was reported rather
    than recording the request as free. Every row carries ``request_id`` as its
    ``request_group_id``, which is what lets a caller whose stream never delivered
    a cost look it up by ``Otari-Request-ID`` afterwards.

    ``deployment_charge`` charges a deployment-paid request's settled cost to
    its organization wherever a callback reconciles the reservation, and marks
    every row a callback writes ``deployment_paid``. ``tool_funding`` charges the
    gateway tool calls the deployment's account ran when the model call was not
    deployment-paid (see :func:`charge_deployment_paid`).

    ``estimate_inputs`` is the request's size as admission priced it, which a
    stream the provider ended without usage settles at (see
    :func:`_missing_usage_settlement`).
    """
    deployment_paid = deployment_charge is not None

    async def _charge(logged: LoggedUsage, *, expects_cost: bool) -> None:
        await charge_deployment_paid(
            deployment_charge,
            db,
            logged.deployment_paid_cost,
            tools=logged.deployment_paid_tools,
            provider=provider,
            model=model,
            expects_cost=expects_cost,
            tool_funding=tool_funding,
        )

    # Provider-latency lookup is keyed by implementation, not instance name. The caller names the one the
    # candidate resolved to, since a hosted region's name or an organization key's slug is not that
    # implementation, and models.dev lists the model under the implementation.
    provider_type = provider_type or config.provider_instance_type(provider_key(provider))

    first_chunk_at: float | None = None
    # Usage the provider reported before the stream ended, whether or not it ended
    # cleanly. The generator hands only a completed stream's usage to a callback.
    reported_usage: CompletionUsage | None = None
    # The tier the provider reported on any chunk, for a stream whose usage names none.
    streamed_tier: str | None = None
    streamed_chars = 0
    # Whether reported_usage includes the provider's final report, as opposed to only the input it
    # announced when the stream began.
    usage_is_final = False

    def _on_first_chunk() -> None:
        nonlocal first_chunk_at
        first_chunk_at = time.monotonic()
        if automatic_observation is not None:
            automatic_observation.first_response(waited_on_gateway=tool_loop)

    def _extract_usage(chunk: ChunkT) -> CompletionUsage | None:
        nonlocal reported_usage, streamed_chars, streamed_tier, usage_is_final
        streamed_chars += _streamed_text_chars(chunk)
        streamed_tier = service_tier_on(chunk) or streamed_tier
        chunk_usage = adapter.extract_stream_usage(chunk)
        if chunk_usage:
            reported_usage = chunk_usage if reported_usage is None else merge_stream_usage(reported_usage, chunk_usage)
            usage_is_final = usage_is_final or _is_final_usage(chunk)
        return chunk_usage

    async def _on_complete(usage_data: CompletionUsage) -> SettledCost | None:
        if automatic_observation is not None:
            automatic_observation.finish(success=True)
        if rate_limit_grant is not None:
            await rate_limit_grant.settle(_settled_tokens(usage_data))
        logged = await record_usage(
            request_facts=price_facts,
            result_tier=streamed_tier,
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            model=model,
            provider=provider,
            provider_type=provider_type,
            endpoint=adapter.endpoint,
            user_id=user_id,
            usage_override=usage_data,
            native_capture=native_capture,
            latency_ms=_elapsed_ms(started_at),
            ttft_ms=_ttft_ms(started_at, first_chunk_at),
            dispatch_ms=dispatch_ms(),
            counts_toward_budget=_handle_counts_toward_budget(reservation),
            attribution=attribution,
            tool_tally=tool_tally,
            workspace_id=workspace_id,
            request_id=request_id,
            tags=tags,
            source_label=source_label,
            requested_model=requested_model,
            safety_identifier=safety_identifier,
            prices=prices,
            deployment_paid=deployment_paid,
        )
        if reservation is not None:
            await _charge(logged, expects_cost=True)
            await reconcile_reservation(
                db, reservation, logged.cost or Decimal(0), actual_tokens=_settled_tokens(usage_data)
            )
        return inline_settlement(logged)

    async def _on_no_usage() -> None:
        if automatic_observation is not None:
            automatic_observation.finish(success=True)
        # Stream completed but the provider sent no usage data: settle the
        # reservation per stream_missing_usage_policy instead of billing $0.
        if reservation is None:
            return
        # A model priced per request is billed by the request, not by the usage
        # it reports, so a completed stream without usage is an ordinary success.
        if await bills_per_request(
            db,
            provider=provider,
            model=model,
            api_key_id=api_key_id,
            workspace_id=workspace_id,
            prices=prices,
            deployment_paid=deployment_paid,
        ):
            logged = await record_usage(
                request_facts=price_facts,
                result_tier=streamed_tier,
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                model=model,
                provider=provider,
                provider_type=provider_type,
                native_capture=native_capture,
                endpoint=adapter.endpoint,
                user_id=user_id,
                latency_ms=_elapsed_ms(started_at),
                ttft_ms=_ttft_ms(started_at, first_chunk_at),
                dispatch_ms=dispatch_ms(),
                counts_toward_budget=reservation.counts_toward_budget,
                attribution=attribution,
                tool_tally=tool_tally,
                workspace_id=workspace_id,
                request_id=request_id,
                tags=tags,
                source_label=source_label,
                requested_model=requested_model,
                safety_identifier=safety_identifier,
                prices=prices,
                deployment_paid=deployment_paid,
            )
            await _charge(logged, expects_cost=True)
            await reconcile_reservation(db, reservation, logged.cost or Decimal(0), actual_tokens=0)
            return
        settlement = (
            await _missing_usage_settlement(
                uow=uow,
                db=db,
                config=config,
                provider=provider,
                model=model,
                estimate_inputs=estimate_inputs,
                prices=prices,
                organization_id=organization_id,
                deployment_paid=deployment_paid,
                provider_type=provider_type,
            )
            if uow is not None
            else MissingUsageSettlement(cost_override=None, error=None, allow_free=False)
        )
        if settlement.allow_free:
            logged = await record_usage(
                request_facts=price_facts,
                result_tier=streamed_tier,
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                model=model,
                provider=provider,
                endpoint=adapter.endpoint,
                user_id=user_id,
                latency_ms=_elapsed_ms(started_at),
                ttft_ms=_ttft_ms(started_at, first_chunk_at),
                dispatch_ms=dispatch_ms(),
                counts_toward_budget=reservation.counts_toward_budget,
                attribution=attribution,
                tool_tally=tool_tally,
                workspace_id=workspace_id,
                request_id=request_id,
                tags=tags,
                source_label=source_label,
                requested_model=requested_model,
                safety_identifier=safety_identifier,
                deployment_paid=deployment_paid,
                native_capture=native_capture,
            )
            # "Free" is about the tokens the provider never reported, not about
            # tool calls the gateway definitely ran and owes for. Reconcile the whole
            # row: the tool calls already held themselves, so settling the model alone
            # would leave their cost recorded on the row and absent from spend.
            if logged.cost:
                await _charge(logged, expects_cost=False)
                await reconcile_reservation(db, reservation, logged.cost)
            else:
                await refund_reservation(db, reservation)
            return
        # 'estimate' and 'fail' both charge what the request is estimated to have
        # cost; 'fail' also records the request as errored. status_code stays NULL:
        # the stream itself completed (the caller got a 200), so no HTTP status
        # classifies this, and stamping one would fake a rejection that never
        # happened. A non-streamed answer without usage settles the same way, from
        # the same helper (``missing_usage_settlement``).
        try:
            logged = await record_usage(
                request_facts=price_facts,
                result_tier=streamed_tier,
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                model=model,
                provider=provider,
                endpoint=adapter.endpoint,
                user_id=user_id,
                error=settlement.error,
                cost_override=settlement.cost_override,
                latency_ms=_elapsed_ms(started_at),
                ttft_ms=_ttft_ms(started_at, first_chunk_at),
                dispatch_ms=dispatch_ms(),
                counts_toward_budget=reservation.counts_toward_budget,
                attribution=attribution,
                tool_tally=tool_tally,
                workspace_id=workspace_id,
                request_id=request_id,
                tags=tags,
                source_label=source_label,
                requested_model=requested_model,
                safety_identifier=safety_identifier,
                deployment_paid=deployment_paid,
                native_capture=native_capture,
            )
        except Exception:
            # The row resolves its rate before it is written, so a lookup that
            # fails leaves nothing to settle, and the hold would otherwise wait
            # for the sweeper.
            await refund_reservation(db, reservation)
            raise
        # The row cost the model's estimate plus any tool cost record_usage adds on
        # top, and reconcile is the only writer of spend: settle the row's whole cost,
        # or the tool calls it records never reach the budget. The token axis settles
        # at the estimate too, since the provider reported no count and zero is
        # certainly not what this used.
        await _charge(logged, expects_cost=False)
        await reconcile_reservation(
            db,
            reservation,
            reservation.estimate if logged.cost is None else logged.cost,
            # The serving model's own size, which the hold grew past on a fallover and does not reach at all
            # for a user whose only ceiling is scoped.
            actual_tokens=settlement.settled_tokens,
        )

    async def _on_error(exc: BaseException) -> None:
        report_refusal(exc)
        if automatic_observation is not None:
            _finish_failed(automatic_observation, exc)
        if isinstance(exc, IncompleteStreamError):
            # codeql[py/clear-text-logging-sensitive-data]
            logger.warning(
                "Upstream stream ended without completing provider=%s model=%s endpoint=%s chunks=%d "
                "first_chunk_forwarded=%s tool_loop=%s gateway_tools_ran=%s request_id=%s",
                provider,
                model,
                adapter.endpoint,
                exc.chunks_received,
                first_chunk_at is not None,
                tool_loop,
                tool_tally is not None and not tool_tally.is_empty(),
                request_id,
            )
        # A stream the provider cut after it started answering owes for the output already sent,
        # which the provider never reported: bill an estimate. The row stays an error.
        provider_cut = (
            first_chunk_at is not None and not isinstance(exc, _GATEWAY_SIDE_FAILURES) and is_provider_cut(exc)
        )
        # A tool loop's hidden rounds never reach the client's stream, so their usage
        # rides on the failure instead; the provider billed them all the same. What the
        # stream did report (an Anthropic round's message_start) only fills in around it.
        answered = answered_rounds_usage(adapter, exc)
        # The round a bridged stream was cut in reported usage no event carried; it adds to the rounds before it.
        cut_round = cut_round_of(exc)
        if cut_round is not None and (cut_usage := adapter.extract_usage(cut_round)) is not None:
            answered = cut_usage if answered is None else summed_stream_usage(answered, cut_usage)
        reported = (
            reported_usage
            if answered is None
            else answered
            if reported_usage is None
            else merge_stream_usage(reported_usage, answered)
        )
        cut = (
            settle_cut_stream(
                policy=config.stream_missing_usage_policy,
                prompt_chars=prompt_chars,
                streamed_chars=streamed_chars,
                reported_usage=reported,
                usage_is_final=usage_is_final and answered is None,
            )
            if provider_cut
            else None
        )
        billed_usage = cut if cut is not None else reported
        if isinstance(exc, AnswerRefused) and exc.usage is not None:
            # The provider answered in full and a guardrail refused it; the answer is owed.
            billed_usage = exc.usage
        if rate_limit_grant is not None:
            await rate_limit_grant.settle(_settled_tokens(billed_usage))
        failure = UpstreamFailure(exc)
        logged = await record_usage(
            request_facts=price_facts,
            result_tier=streamed_tier,
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            model=model,
            provider=provider,
            endpoint=adapter.endpoint,
            user_id=user_id,
            usage_override=billed_usage,
            native_capture=native_capture,
            error=failure.logged_message,
            status_code=failure.logged_status,
            stream_cut_by="provider" if provider_cut else None,
            answered=isinstance(exc, AnswerRefused),
            latency_ms=_elapsed_ms(started_at),
            ttft_ms=_ttft_ms(started_at, first_chunk_at),
            dispatch_ms=dispatch_ms(),
            counts_toward_budget=_handle_counts_toward_budget(reservation),
            attribution=attribution,
            tool_tally=tool_tally,
            workspace_id=workspace_id,
            request_id=request_id,
            tags=tags,
            source_label=source_label,
            requested_model=requested_model,
            safety_identifier=safety_identifier,
            prices=prices,
            deployment_paid=deployment_paid,
        )
        if reservation is not None:
            # A stream that died after reporting tokens or running searches still
            # owes for them, and a refund would release the hold without recording
            # that spend. This is also where the streaming tool-iteration cap
            # lands, since the cap is raised inside the generator.
            await _charge(logged, expects_cost=billed_usage is not None)
            # Tokens settle even at no cost, so a free model's tokens still reach the token ceiling.
            failed_tokens = _settled_tokens(billed_usage)
            if logged.cost or failed_tokens:
                await reconcile_reservation(db, reservation, logged.cost or Decimal(0), actual_tokens=failed_tokens)
            else:
                await refund_reservation(db, reservation)

    async def _on_incomplete() -> None:
        if automatic_observation is not None:
            automatic_observation.finish()
        # Client disconnected mid-stream: release the reservation.
        #
        # Tokens the provider already reported and tool work already done are still
        # owed. Without this, disconnecting after the searches have run is an
        # unlimited supply of unbilled, unrecorded searches, which is the abuse this
        # metering exists to close. A row is written only when there is something to
        # bill: reported usage, tool work, a per-request rate, or, under the 'estimate'
        # policy, the request and the text streamed so far.
        # The rounds a tool loop continued past forwarded no usage, and the client
        # leaving closed the loop with nothing raised to carry them, so they are
        # read off the loop. The provider's final report already counts them.
        answered = None if usage_is_final or loop_rounds is None else rounds_usage(adapter, loop_rounds.answered())
        reported = (
            reported_usage
            if answered is None
            else answered
            if reported_usage is None
            else merge_stream_usage(reported_usage, answered)
        )
        row = settle_abandoned_stream(
            policy=config.stream_missing_usage_policy,
            prompt_chars=prompt_chars,
            streamed_chars=streamed_chars,
            reported_usage=reported,
            usage_is_final=usage_is_final and answered is None,
            has_tool_work=tool_tally is not None and not tool_tally.is_empty(),
            per_request=await bills_per_request(
                db,
                provider=provider,
                model=model,
                api_key_id=api_key_id,
                workspace_id=workspace_id,
                prices=prices,
                deployment_paid=deployment_paid,
            ),
        )
        if rate_limit_grant is not None:
            await rate_limit_grant.settle(_settled_tokens(row.usage if row else None))
        if reservation is None:
            return
        if row is not None:
            logged = await record_usage(
                request_facts=price_facts,
                result_tier=streamed_tier,
                db=db,
                log_writer=log_writer,
                api_key_id=api_key_id,
                model=model,
                provider=provider,
                endpoint=adapter.endpoint,
                user_id=user_id,
                usage_override=row.usage,
                native_capture=native_capture,
                error=row.error,
                incomplete=row.incomplete,
                stream_cut_by="client",
                latency_ms=_elapsed_ms(started_at),
                ttft_ms=_ttft_ms(started_at, first_chunk_at),
                dispatch_ms=dispatch_ms(),
                counts_toward_budget=_handle_counts_toward_budget(reservation),
                attribution=attribution,
                tool_tally=tool_tally,
                workspace_id=workspace_id,
                request_id=request_id,
                tags=tags,
                source_label=source_label,
                requested_model=requested_model,
                safety_identifier=safety_identifier,
                prices=prices,
                deployment_paid=deployment_paid,
            )
            await _charge(logged, expects_cost=row.usage is not None)
            abandoned_tokens = _settled_tokens(row.usage)
            if logged.cost or abandoned_tokens:
                await reconcile_reservation(db, reservation, logged.cost or Decimal(0), actual_tokens=abandoned_tokens)
                return
        await refund_reservation(db, reservation)

    def _attach_inline_cost(value: Any, settlement: SettledCost) -> bool:
        if value is None:
            record_inline_cost_settlement("unattached")
            return False
        attached = adapter.attach_cost(value, settlement)
        record_inline_cost_settlement("attached" if attached else "unattached")
        return attached

    # StreamingResponse builds its own response object, so headers we want on
    # the wire have to be passed in here; assigning to the dependency-injected
    # ``Response`` object does not propagate to streaming responses.
    headers: dict[str, str] = dict(rate_limit_headers(rate_limit_info)) if rate_limit_info else {}
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id
    if extra_headers:
        headers.update(extra_headers)

    body = streaming_generator(
        stream=stream,
        format_chunk=adapter.format_chunk,
        extract_usage=_extract_usage,
        fmt=adapter.stream_format,
        on_complete=_on_complete,
        on_error=_on_error,
        label=f"{provider}:{model}",
        on_no_usage=_on_no_usage,
        on_incomplete=_on_incomplete,
        display_model=display_model,
        keepalive_interval_seconds=config.streaming_keepalive_interval_ms / 1000,
        is_cost_carrier=adapter.is_stream_cost_carrier,
        attach_settlement=_attach_inline_cost,
        on_first_chunk=_on_first_chunk,
        error_payload=lambda exc: adapter.stream_error_payload(exc, provider),
        is_external_failure=lambda exc: UpstreamFailure(exc).is_external,
        completes_stream=adapter.stream_completion(),
        terminal_prefix=terminal_prefix,
    )
    return StreamingResponse(
        native_capture.closing(body) if native_capture is not None else body,
        media_type="text/event-stream",
        headers=headers,
    )


def _failure_log(failure: UpstreamFailure) -> Callable[..., None]:
    """The log call for a failed completion: a warning for a fault outside the gateway, an error for Otari's own.

    The deployment answers a provider's outage, quota or refusal with an error
    response and a usage row, so it is not an error of the deployment's.
    """
    return logger.warning if failure.is_external else logger.error


async def _prepared(
    adapter: FormatAdapter[Any, Any], prepare_kwargs: PrepareKwargs | None, instance: str, call_kwargs: dict[str, Any]
) -> dict[str, Any]:
    """What the only candidate of a request with no fallover is sent.

    Raises:
        HTTPException: the candidate cannot serve the request, or it was refused.
    """
    if prepare_kwargs is None:
        return call_kwargs
    try:
        return await prepare_kwargs(instance, call_kwargs)
    except CandidateCannotServe as exc:
        raise exc.refusal from exc
    except TenancyError as exc:
        raise domain_error(adapter, exc) from exc


_GATEWAY_SIDE_FAILURES: tuple[type[BaseException], ...] = (
    HTTPException,
    asyncio.CancelledError,
    MaxToolIterationsExceeded,
    SandboxNotReachableError,
)


def _automatic_unhealthy(exc: BaseException) -> bool:
    """Identify upstream failures that trigger cooldown, excluding local refusals and cancellation."""
    if isinstance(exc, _GATEWAY_SIDE_FAILURES):
        return False
    kind, code = upstream_exception_shape(exc)
    return (
        isinstance(exc, IncompleteStreamError)
        or is_provider_credential_rejection(exc)
        or kind in {"timeout", "conn_err"}
        or code in (402, 429)
        or (code is not None and code >= 500)
    )


def _finish_failed(observation: AutomaticObservation, exc: BaseException) -> None:
    """Report a failed call to automatic routing, as an outage, a failed credential or a model not served."""
    observation.finish(
        unhealthy=_automatic_unhealthy(exc),
        account=AutomaticRouter.is_account_failure(exc),
        missing=AutomaticRouter.is_missing_model(exc),
    )


def _candidate_admission(ctx: RequestContext) -> AdmitAttempt:
    """Admit each candidate of a walk under the budgets and rate limits that bind it.

    Each candidate is skipped when ``require_pricing`` refuses its model, then moves the reservation onto its
    provider's budgets, and then passes the rate limits.
    """
    admit_model = _model_admission(ctx)

    async def _admit(attempt: Attempt) -> DropAdmission | None:
        """Apply candidate budgets and rate limits, forgetting affinity when admission refuses it."""
        try:
            await _refuse_unpriced(ctx, attempt)
            await move_reservation_for_attempt(ctx, attempt)
            return await admit_model(attempt) if admit_model is not None else None
        except CandidateCannotServe:
            if ctx.plan is not None and ctx.plan.automatic is not None:
                ctx.plan.automatic.forget(attempt)
            raise

    return _admit


_STORED_STATE_FIELDS = ("previous_response_id", "conversation")


def names_stored_provider_state(call_kwargs: Mapping[str, Any]) -> str | None:
    """The field by which a Responses call continues state stored on the provider's account, or ``None``.

    That is ``previous_response_id``, ``conversation``, or an ``item_reference``
    in the input. Each names a response, conversation or item by an id the
    provider minted on the account that served it, not on an Otari tenant.
    """
    for name in _STORED_STATE_FIELDS:
        if call_kwargs.get(name):
            return name
    extra_body = call_kwargs.get("extra_body")
    inputs = [call_kwargs.get("input_data"), extra_body.get("input") if isinstance(extra_body, Mapping) else None]
    for input_data in inputs:
        if isinstance(input_data, list) and any(
            isinstance(item, dict) and item.get("type") == "item_reference" for item in input_data
        ):
            return "item_reference"
    return None


def refuse_provider_state_on_deployment_credential(
    adapter: FormatAdapter[Any, Any], call_kwargs: dict[str, Any], *, deployment_paid: bool
) -> dict[str, Any]:
    """Refuse to send a caller-chosen id for provider-side state on a credential the deployment owns.

    A provider ``container``, a raw file or skill id, a stored response or
    conversation, or a referenced input item is addressed on the provider account
    that minted it, not on an Otari workspace. The deployment's own account is
    shared by every organization it serves, so forwarding an id the caller picked
    would let one workspace reach another's state. The id cannot be namespaced, so
    the candidate is refused. A replayed ``shell_call`` input item that names the
    container it ran in is not one of these: it is rewritten out of the returned
    kwargs, because continuing a turn means echoing the item back.

    Returns:
        ``call_kwargs``, or a copy of it with each replayed item's container taken
        off, which is what the candidate is sent. The input reaches a provider through
        ``input_data`` and, for a Codex turn, through the raw body's ``input``, so both
        are rewritten. The caller's dict is left as it was, because the request is
        logged as sent.

    Raises:
        CandidateCannotServe: ``deployment_paid`` and ``call_kwargs`` names provider-side state.
    """
    if not deployment_paid:
        return call_kwargs
    if names_provider_container(call_kwargs):
        raise CandidateCannotServe(domain_error(adapter, ContainerOnManagedCredentialError()))
    if (name := names_stored_provider_state(call_kwargs)) is not None:
        raise CandidateCannotServe(domain_error(adapter, StoredStateOnManagedCredentialError(name)))
    stripped = dict(call_kwargs)
    input_data = stripped.get("input_data")
    if isinstance(input_data, list):
        stripped["input_data"] = without_replayed_shell_environments(input_data)
    extra_body = stripped.get("extra_body")
    if isinstance(extra_body, Mapping) and "input" in extra_body:
        stripped["extra_body"] = {**extra_body, "input": without_replayed_shell_environments(extra_body["input"])}
    return stripped


def without_replayed_shell_environments(input_data: Any) -> Any:
    """An inbound Responses ``input`` with the environment each replayed ``shell_call`` carries taken off it.

    Continuing a turn means echoing the previous ``response.output`` back, and a
    ``shell_call`` (where the Codex dialect puts a call) names the container it ran
    in. That id is the provider's, so sending it back asks the provider's account,
    which a shared one cannot honor on the caller's behalf; the item says where the
    earlier call ran, not where this one should. A ``code_interpreter_call`` item's
    ``container_id`` is left as it is: the provider's schema requires it, so taking
    it off would refuse the turn. Only touches a list, and copies the items it
    rewrites, so what the caller sent is left as it was.
    """
    if not isinstance(input_data, list):
        return input_data
    if not any(isinstance(item, dict) and _replayed_shell_call(item) for item in input_data):
        return input_data
    # Rebuilt rather than copied on write: a request model's dump may be shared with another model.
    return [
        {key: value for key, value in item.items() if key != "environment"}
        if isinstance(item, dict) and _replayed_shell_call(item)
        else item
        for item in input_data
    ]


def _replayed_shell_call(item: Mapping[Any, Any]) -> bool:
    """Whether an input item is a ``shell_call`` carrying the environment it was answered with."""
    return item.get("type") == "shell_call" and "environment" in item


def _failover_kwargs(
    adapter: FormatAdapter[Any, Any], tool_ctx: ToolContext, ctx: RequestContext
) -> Callable[[Attempt, dict[str, Any]], dict[str, Any]]:
    """Builds each candidate's kwargs for a plan that can fall over, from the request fields its tools need.

    Raising :class:`CandidateCannotServe` for a candidate whose built-in tools were refused,
    or that would carry a caller's provider-side state on the deployment's credential,
    so the walk skips it before admitting it, and any-llm's ``MissingApiKeyError`` for a
    candidate nothing declares a credential for, so the walk passes it over as it does
    any candidate missing a key.
    """
    config = ctx.config

    def _build(attempt: Attempt, base_request_fields: dict[str, Any]) -> dict[str, Any]:
        require_declared_credential(config, attempt.instance, attempt.provider, attempt.kwargs)
        fields = tool_ctx.request_fields_for(attempt.provider.value, attempt.model, base_request_fields)
        fields = with_request_fields(config, attempt.instance, fields, ctx.request_extras)
        call_kwargs = with_failover_retries(attempt.provider, adapter.local_attempt_kwargs(attempt, fields))
        call_kwargs = refuse_provider_state_on_deployment_credential(
            adapter, call_kwargs, deployment_paid=attempt.deployment_paid
        )
        return _without_unused_reasoning(attempt, call_kwargs)

    return _build


# Where each format carries its reasoning hint: Chat Completions, Responses and Messages.
_REASONING_FIELDS = ("reasoning_effort", "reasoning", "thinking")
_ENCRYPTED_REASONING = "reasoning.encrypted_content"


def _without_unused_reasoning(attempt: Attempt, call_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Leave the reasoning hint off a fallback candidate that models.dev says does not reason.

    The caller of a routing policy did not pick the candidate, and the hint has
    nothing to tune on such a model, so it is sent the request without it rather
    than counted as failed for it. That covers a Responses ``include`` asking for
    encrypted reasoning and a Messages ``output_config.effort`` (carried as
    ``output_format``) too; the rest of either is kept. A model models.dev does
    not describe is sent the fields as asked. The model is looked up under the
    provider it is dispatched to, because an instance's name (a hosted
    provider's, an owned endpoint's) need not name one.
    """
    include = call_kwargs.get("include")
    kept_include = [item for item in include if item != _ENCRYPTED_REASONING] if isinstance(include, list) else include
    output_format = call_kwargs.get("output_format")
    kept_output_format = (
        {key: value for key, value in output_format.items() if key != "effort"}
        if isinstance(output_format, dict)
        else output_format
    )
    if (
        kept_include == include
        and kept_output_format == output_format
        and all(call_kwargs.get(field) is None for field in _REASONING_FIELDS)
    ):
        return call_kwargs
    entry = metadata_entry(cached_models_dev_catalog(), attempt.provider.value, attempt.model)
    if entry is None or entry.reasoning:
        return call_kwargs
    logger.debug(
        "Dropped the reasoning hint for a model that does not reason instance=%s model=%s",
        attempt.instance,
        attempt.model,
    )
    sent = {
        key: value for key, value in call_kwargs.items() if key not in (*_REASONING_FIELDS, "include", "output_format")
    }
    if kept_include:
        sent["include"] = kept_include
    if kept_output_format:
        sent["output_format"] = kept_output_format
    return sent


def _model_admission(ctx: RequestContext) -> AdmitAttempt | None:
    """Admits each candidate of a walk under the ``per: model`` rate limits, skipping a full one."""
    grant = ctx.rate_limit_grant
    if grant is None:
        return None

    async def _admit(attempt: Attempt) -> Callable[[bool], Awaitable[None]] | None:
        try:
            hold = await grant.admit_model(attempt.instance, attempt.model, name_model=False)
        except HTTPException as refusal:
            raise CandidateCannotServe(refusal) from refusal
        return hold.drop if hold is not None else None

    return _admit


async def _admitted_and_prepared(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    prepare_kwargs: PrepareKwargs | None,
    instance: str,
    model: str,
    call_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Admit the only candidate of a request under the ``per: model`` rate limits, then prepare its kwargs.

    Admitted first, so a full model is not prepared for; a candidate that then
    cannot be prepared keeps nothing it was admitted with.

    Raises:
        HTTPException: 429 when a rule naming the model is full.
    """
    hold = None
    if ctx.rate_limit_grant is not None:
        # A policy's target is not the caller's to see; a model the caller named is.
        hold = await ctx.rate_limit_grant.admit_model(instance, model, name_model=ctx.plan is None)
    try:
        try:
            call_kwargs = refuse_provider_state_on_deployment_credential(
                adapter, call_kwargs, deployment_paid=ctx.deployment_paid
            )
        except CandidateCannotServe as exc:
            raise exc.refusal from exc
        return await _prepared(adapter, prepare_kwargs, instance, call_kwargs)
    except BaseException:
        if hold is not None:
            await hold.drop(sent=False)
        raise


async def run_single_attempt_stream(
    *,
    adapter: FormatAdapter[Any, ChunkT],
    ctx: RequestContext,
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    provider: Any,
    model: str,
    display_model: str | None = None,
    base_request_fields: dict[str, Any] | None = None,
    prepare_kwargs: PrepareKwargs | None = None,
    response: Response | None = None,
    report_unavailable_files: bool = False,
    provider_type: str | None = None,
) -> StreamingResponse:
    """Open a single-attempt stream and wrap it with settlement callbacks.

    Pre-stream failures settle here: gateway-side backend failures map to a
    502 with a backend-specific detail (clearer than a fake provider outage),
    provider failures go through the adapter's error mapping, and in both
    cases any budget reservation is refunded before the error surfaces.

    With a multi-candidate ``ctx.plan``, the *open* is what walks the candidates.
    The open includes :func:`open_stream`'s wait for the first chunk, so a
    provider that fails before any output falls over too. That is the honest
    boundary for streaming failover: nothing has been flushed to the client yet,
    so trying the next provider is transparent. Once the stream is committed, a
    failure mid-body cannot fall over, because the client has already received
    part of a response from a different model; those errors end the stream in an
    error event.

    Deliberately not included: falling over because the first *chunk* was slow.
    The wait for it has no deadline that fails the attempt; when it outlasts
    ``streaming_first_chunk_hold_ms`` the stream is committed and keeps waiting
    (see the first-chunk regression test).
    """
    # The tools and kwargs of the candidate last opened, which is the one that served once the walk returns.
    served_tools = tool_ctx
    served_kwargs = call_kwargs
    # Provided by the caller only for a plan, whose walk names each candidate's own implementation; the
    # single-attempt path records the one it resolved to, which a hosted alternate region's name is not.
    streamed_provider_type = provider_type
    # Set once a plan's failure row has billed what its loop ran, so the release below does not bill it again.
    exhausted_logged = False
    observation: AutomaticObservation | None = None
    native_capture: NativeToolCapture | None = None
    native_attempt: Attempt | None = None
    try:
        if (
            ctx.plan is not None
            and (len(ctx.plan.attempts) > 1 or ctx.plan.automatic is not None)
            and base_request_fields is not None
        ):

            async def _open_candidate(
                attempt: Attempt,
                attempt_kwargs: dict[str, Any],
                mark_locked_in: Callable[[], None],
            ) -> AsyncIterator[ChunkT]:
                nonlocal \
                    served_tools, \
                    served_kwargs, \
                    observation, \
                    streamed_provider_type, \
                    native_capture, \
                    native_attempt
                native_capture = None
                native_attempt = attempt
                if attempt.position > 1:
                    await top_up_reservation_for_attempt(ctx, attempt)
                served_tools = tool_ctx.for_candidate(attempt.provider.value, attempt.model)
                served_kwargs = attempt_kwargs
                # The candidate that serves is the one whose settlement prices it, whatever the caller named.
                streamed_provider_type = attempt.provider.value
                native_capture = NativeToolCapture.for_provider(attempt.provider.value, trace=ctx.trace)
                observation = ctx.plan.automatic.start(attempt) if ctx.plan and ctx.plan.automatic else None
                try:
                    _mark_dispatched(
                        ctx,
                        attempt.instance,
                        attempt.model,
                        deployment_paid=attempt.deployment_paid,
                        provider_type=attempt.provider.value,
                    )
                    return await open_stream(
                        adapter=adapter,
                        tool_ctx=served_tools,
                        call_kwargs=attempt_kwargs,
                        on_first_response=mark_locked_in,
                        on_dispatch=_on_dispatch(ctx),
                        native_capture=native_capture,
                    )
                except BaseException as exc:
                    if observation is not None:
                        _finish_failed(observation, exc)
                    raise

            absorbed_rows: list[asyncio.Task[None]] = []
            # Each absorbed failure is a candidate sent the request before the one that served.
            sent = 1

            async def _absorbed(attempt: Attempt, exc: BaseException, _total: int) -> None:
                nonlocal sent
                sent += 1
                await _write_absorbed_row(
                    absorbed_rows, log_absorbed_attempt(ctx, adapter, attempt, exc, native_capture=native_capture)
                )

            async def _skipped(attempt: Attempt, refusal: HTTPException) -> None:
                await _write_absorbed_row(absorbed_rows, log_skipped_attempt(ctx, adapter, attempt, refusal))

            # The walk reports which candidate it stopped on, so the failure row
            # names the provider that actually failed rather than the end of the plan.
            stopped_on: list[Attempt] = []

            try:
                chosen, stream = await walk_attempts(
                    attempts=ctx.plan.attempts,
                    base_request_fields=base_request_fields,
                    run_attempt=_open_candidate,
                    max_tool_iterations=tool_ctx.max_tool_iterations,
                    policy_name=ctx.plan.policy_name,
                    build_kwargs=_failover_kwargs(adapter, tool_ctx, ctx),
                    credential_attempt=ctx.credential_candidate,
                    prepare_kwargs=prepare_kwargs,
                    admit_attempt=_candidate_admission(ctx),
                    on_absorbed=_absorbed,
                    on_skipped=_skipped,
                    on_terminal=stopped_on.append,
                )
            except HTTPException as exhausted:
                exhausted_logged = True
                await log_exhausted_plan(
                    ctx,
                    adapter,
                    exhausted,
                    stopped_on[0] if stopped_on else None,
                    tool_tally=tool_ctx.tally,
                    native_capture=native_capture if stopped_on and native_attempt is stopped_on[0] else None,
                )
                # The walk raises from the failure that ended it, on the candidate it stopped on.
                if exhausted.__cause__ is not None and stopped_on:
                    with_provider_failure(exhausted, exhausted.__cause__, stopped_on[0].instance)
                raise
            finally:
                await _absorbed_rows_written(absorbed_rows)
            provider, model, display_model = chosen.instance, chosen.model, chosen.display_model
            served_provider: LLMProvider | None = chosen.provider
            uses_deployment_credential = chosen.deployment_paid
            stream_attribution = _attribution_for(ctx, chosen)
            served_by = _served_by_headers(ctx, provider, model, chosen, sent)
        else:
            call_kwargs = await _admitted_and_prepared(ctx, adapter, prepare_kwargs, provider, model, call_kwargs)
            served_kwargs = call_kwargs
            served_provider = _single_candidate_implementation(ctx)
            _mark_dispatched(ctx, provider, model, deployment_paid=ctx.deployment_paid)
            # What the dispatch resolved to, which a hosted alternate region's instance name is not.
            streamed_provider_type = ctx.served_provider_type
            native_capture = NativeToolCapture.for_provider(
                provider_key(_single_candidate_implementation(ctx) or provider), trace=ctx.trace
            )
            stream = await open_stream(
                adapter=adapter,
                tool_ctx=tool_ctx,
                call_kwargs=call_kwargs,
                on_dispatch=_on_dispatch(ctx),
                native_capture=native_capture,
            )
            uses_deployment_credential = ctx.deployment_paid
            # A single-candidate policy still names a policy and a reason, and
            # both belong on the row.
            stream_attribution = _attribution_for(ctx, ctx.plan.head) if ctx.plan is not None else None
            served_by = _served_by_headers(ctx, provider, model, None, 1)
    except asyncio.CancelledError:
        if native_capture is not None:
            native_capture.finish()
        raise
    except HTTPException as exc:
        await _release_after_failure(
            ctx,
            adapter,
            provider,
            model,
            exc,
            error=str(exc.detail),
            status_code=exc.status_code,
            tool_tally=tool_ctx.tally,
            logged=exhausted_logged,
            native_capture=native_capture,
        )
        raise
    except SandboxNotReachableError as exc:
        # codeql[py/clear-text-logging-sensitive-data]
        logger.error("Sandbox unreachable for %s:%s: %s", provider, model, exc)
        refusal = _sandbox_error(adapter, exc, tool_ctx=served_tools)
        await _release_after_failure(
            ctx,
            adapter,
            provider,
            model,
            exc,
            error=str(refusal.detail),
            status_code=refusal.status_code,
            tool_tally=tool_ctx.tally,
            logged=False,
            native_capture=native_capture,
        )
        if isinstance(exc, SandboxSessionGoneError):
            await served_tools.forget_container()
        raise refusal from exc
    except Exception as exc:
        ctx.unavailable_model_reporter.report(
            exc, instance=provider, model=model, uses_deployment_credential=ctx.deployment_paid
        )
        failure = UpstreamFailure(exc)
        await _log_failure_and_refund(
            ctx,
            adapter,
            provider,
            model,
            failure.logged_message,
            failure.logged_status,
            attribution=_failure_attribution(ctx),
            tool_tally=tool_ctx.tally,
            usage=answered_rounds_usage(adapter, exc),
            native_capture=native_capture,
        )
        # codeql[py/clear-text-logging-sensitive-data]
        _failure_log(failure)("Stream creation failed for %s:%s: %s", provider, model, exc)
        raise with_provider_failure(
            adapter.provider_error(exc, _model_as_named(provider, model, display_model)), exc, provider
        ) from exc

    files_bridge = tool_ctx.sandbox_files
    file_report = UnavailableFiles(adapter.name, files_bridge) if report_unavailable_files else None
    if files_bridge is not None or file_report is not None:

        async def _copy(files: list[ProviderFile]) -> None:
            await _copy_provider_files(
                ctx, files_bridge, files, provider=served_provider, instance=provider, call_kwargs=served_kwargs
            )

        stream = _copying_produced_files(stream, adapter.name, _copy, files_bridge, file_report)

    return build_streaming_response(
        adapter=adapter,
        stream=stream,
        provider=provider,
        model=model,
        price_facts=ctx.price_facts,
        config=ctx.config,
        db=ctx.db,
        extra_headers=(
            _container_headers(served_tools.container_lease)
            | _end_user_headers(ctx)
            | _guardrail_headers(response)
            | served_by
        ),
        log_writer=ctx.log_writer,
        report_refusal=partial(
            ctx.unavailable_model_reporter.report,
            instance=provider,
            model=model,
            uses_deployment_credential=uses_deployment_credential,
        ),
        api_key_id=ctx.api_key_id,
        user_id=ctx.user_id,
        rate_limit_info=ctx.rate_limit_info,
        reservation=ctx.reservation,
        rate_limit_grant=ctx.rate_limit_grant,
        prices=ctx.prices,
        started_at=ctx.started_at,
        dispatch_ms=lambda: _dispatch_ms(ctx),
        workspace_id=ctx.workspace_id,
        organization_id=ctx.organization_id,
        provider_type=streamed_provider_type,
        native_capture=native_capture,
        request_id=ctx.request_id,
        display_model=display_model,
        attribution=stream_attribution,
        tool_tally=tool_ctx.tally,
        tags=ctx.tags,
        source_label=ctx.source_label,
        requested_model=ctx.requested_model,
        terminal_prefix=TerminalPrefix(file_report.ends_stream, file_report.terminal_prefix)
        if file_report is not None
        else None,
        safety_identifier=ctx.upstream_user,
        tool_loop=served_tools.use_tool_loop,
        loop_rounds=served_tools.rounds if served_tools.use_tool_loop else None,
        deployment_charge=ctx.deployment_charge,
        tool_funding=ctx.tool_funding,
        automatic_observation=observation,
        prompt_chars=None
        if served_tools.use_tool_loop or ctx.estimate_inputs is None
        else ctx.estimate_inputs.prompt_chars,
        estimate_inputs=ctx.estimate_inputs,
        uow=ctx.uow,
    )


def _sandbox_error(
    adapter: FormatAdapter[Any, Any], exc: SandboxNotReachableError, *, tool_ctx: ToolContext | None = None
) -> HTTPException:
    if isinstance(exc, SandboxSessionGoneError) and tool_ctx is not None and tool_ctx.sandbox_container_lease:
        # The provider was asked for the container the caller named and no
        # longer has it: the caller's id is stale, which is a request to fix,
        # not a backend outage to retry.
        container_id = tool_ctx.sandbox_container_lease.container_id
        detail = CONTAINER_GONE_DETAIL_TEMPLATE.format(container_id=container_id)
        return adapter.error(400, detail, ErrorKind.INVALID_REQUEST)
    if isinstance(exc, SandboxUnavailableError):
        headers = {"Retry-After": exc.retry_after} if exc.retry_after is not None else None
        return adapter.error(503, SANDBOX_UNAVAILABLE_DETAIL, ErrorKind.API, headers)
    return adapter.error(502, SANDBOX_UNREACHABLE_DETAIL, ErrorKind.API)


def _routing_plan_record(plan: CompiledPlan | None) -> dict[str, Any] | None:
    """Why ``plan`` looked the way it did, or None when it has nothing to say.

    Stored on every row the request writes, so a client holding one attempt still
    knows what the plan left out. Null for the common case (nothing dropped, no
    decline), which keeps the payload of an ordinary routed row unchanged.

    The reasons are not reconstructable from the policy after the fact: they depend
    on the caller's allow-list, its country, and what its providers resolve to.
    """
    if plan is None:
        return None
    ordering = plan.router_ordering
    # An empty ordering is a decline, and its rationale is the only record of why
    # the policy's default target served instead.
    declined = ordering.rationale if ordering is not None and not ordering.selectors else None
    if not plan.dropped and declined is None:
        return None
    return RoutingPlanRecord(
        declined=declined,
        dropped=[
            DroppedCandidateRecord(selector=item.selector, reason=item.reason, detail=item.detail)
            for item in plan.dropped
        ],
    ).model_dump(exclude_none=True)


def _attribution_for(ctx: RequestContext, attempt: Attempt, *, absorbed: bool = False) -> RoutingAttribution | None:
    """Attribution for a row produced by ``attempt``, or None when unrouted."""
    if ctx.plan is None or ctx.request_group_id is None:
        return None
    return RoutingAttribution(
        policy_name=ctx.plan.policy_name,
        selection_reason=attempt.selection_reason,
        position=attempt.position,
        attempt_count=len(ctx.plan.attempts),
        request_group_id=ctx.request_group_id,
        absorbed=absorbed,
        routing_plan=_routing_plan_record(ctx.plan),
    )


def _failure_attribution(ctx: RequestContext, stopped_on: Attempt | None = None) -> RoutingAttribution | None:
    """Attribution for a request that failed outright.

    Attributed to the candidate the walk actually stopped on, which the walker
    reports through ``on_terminal``. Defaulting to the end of the plan would be
    wrong for every early stop: a 400/401/403/422 or a tool-loop lock-in on the
    first candidate ends the request there, and naming the last candidate would
    blame a provider that was never called, in a row that feeds the by-provider
    breakdown and the error taxonomy.
    """
    if ctx.plan is None:
        return None
    return _attribution_for(ctx, stopped_on or ctx.plan.attempts[-1])


async def log_exhausted_plan(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    exc: HTTPException,
    stopped_on: Attempt | None = None,
    tool_tally: ToolUsageTally | None = None,
    native_capture: NativeToolCapture | None = None,
) -> None:
    """Record the failure of a plan whose every candidate failed.

    The walker maps an exhausted chain to a final ``HTTPException``, which would
    otherwise take the caller's "already mapped, do not log" path and leave the
    request with no usage row at all: a failed request naming a policy would be
    invisible in the activity log, while the same failure on a plain model is
    recorded. This writes the row and deliberately does **not** refund, so the
    caller's existing single refund site stays the only one.

    ``tool_tally`` is what makes an exhausted plan still owe for the searches it
    ran, as the tool-loop rounds the provider answered owe their tokens, including
    in the case that cannot fail over at all: once a tool loop has
    produced an assistant message the plan locks to that provider (see
    ``_attempts``), so a failure inside the loop is terminal and this is the only
    row the request gets. The charge is recorded on ``ctx`` for the caller's single
    release site to reconcile; the part the deployment's account ran is charged to
    the organization's funds here, and lands with that reconcile.
    """
    if ctx.plan is None:
        return
    last = stopped_on or ctx.plan.attempts[-1]
    if stopped_on is not None and exc.__cause__ is not None:
        ctx.unavailable_model_reporter.report(
            exc.__cause__,
            instance=stopped_on.instance,
            model=stopped_on.model,
            uses_deployment_credential=stopped_on.deployment_paid,
        )
    answered = answered_rounds_usage(adapter, exc.__cause__)
    # Rounds the locked candidate answered ran on its account, so they are funded as a served request is.
    funded = ctx.deployment_charge if answered is not None else None
    logged = await record_usage(
        request_facts=ctx.price_facts,
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        model=last.model,
        provider=last.instance,
        endpoint=adapter.endpoint,
        user_id=ctx.user_id,
        usage_override=answered,
        native_capture=native_capture,
        error=str(exc.detail),
        status_code=exc.status_code,
        error_code=error_code_of(exc.headers),
        latency_ms=_elapsed_ms(ctx.started_at),
        dispatch_ms=_dispatch_ms(ctx),
        counts_toward_budget=_handle_counts_toward_budget(ctx.reservation),
        attribution=_failure_attribution(ctx, last),
        tool_tally=tool_tally,
        workspace_id=ctx.workspace_id,
        tags=ctx.tags,
        source_label=ctx.source_label,
        requested_model=ctx.requested_model,
        safety_identifier=ctx.upstream_user,
        prices=ctx.prices,
        deployment_paid=funded is not None,
    )
    ctx.tool_charge = logged.cost or Decimal(0)
    ctx.tool_charge_tokens = _settled_tokens(answered)
    if ctx.reservation is not None:
        await charge_deployment_paid(
            funded,
            ctx.db,
            logged.deployment_paid_cost,
            tools=logged.deployment_paid_tools,
            provider=last.instance,
            model=last.model,
            expects_cost=False,
            tool_funding=ctx.tool_funding,
        )


async def log_absorbed_attempt(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    attempt: Attempt,
    exc: BaseException,
    *,
    native_capture: NativeToolCapture | None = None,
) -> None:
    """Record a failed attempt the policy recovered from.

    Written as ``status="absorbed"`` so it is visible in the activity log without
    counting toward any error metric: the request is still going to be served by a
    later candidate, and a working fallback chain must not read as an outage.
    Failures here are swallowed. Losing an audit row is bad; turning a request the
    gateway is about to serve successfully into a 500 because the audit write failed
    is worse.

    Deliberately passes no ``tool_tally``: gateway-run tool calls are billed once,
    on the row that settles the request's reservation, so this row carries the
    attempt's tokens and none of the tool ledger. See :func:`log_usage`.
    """
    ctx.unavailable_model_reporter.report(
        exc, instance=attempt.instance, model=attempt.model, uses_deployment_credential=attempt.deployment_paid
    )
    failure = UpstreamFailure(exc)
    await _log_absorbed_row(
        ctx, adapter, attempt, failure.logged_message, failure.logged_status, native_capture=native_capture
    )


# Starts the error of an absorbed row for a candidate that was skipped rather than
# called, which is how the activity log tells "skipped" from "failed".
SKIPPED_ATTEMPT_PREFIX = "Skipped: "


async def log_skipped_attempt(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    attempt: Attempt,
    refusal: HTTPException,
) -> None:
    """Record a candidate the walk skipped, such as a model a ``per: model`` rate limit had no room on.

    An absorbed row like a recovered failure, so it counts toward no request or
    error total. Its error starts with :data:`SKIPPED_ATTEMPT_PREFIX`.
    """
    await _log_absorbed_row(
        ctx, adapter, attempt, f"{SKIPPED_ATTEMPT_PREFIX}{refusal.detail}", refusal.status_code, dispatched=False
    )


# Absorbed rows being written, held so a request that ends first (its client gone)
# cannot leave its write to be garbage collected half done.
_ABSORBED_ROW_WRITES: set[asyncio.Task[None]] = set()


async def _absorbed_rows_written(pending: list[asyncio.Task[None]]) -> None:
    """Wait for a walk's absorbed rows; ``asyncio.wait`` leaves them running if this wait is cancelled."""
    if pending:
        await asyncio.wait(pending)


async def _write_absorbed_row(pending: list[asyncio.Task[None]], write: Coroutine[Any, Any, None]) -> None:
    """Write an absorbed row beside the next attempt rather than before it.

    The row carries the request's workspace, so its write needs none of the
    request's session and runs on its own. The walk awaits it before the
    request answers, so the row is there when the response is.
    """
    task = asyncio.create_task(write)
    _ABSORBED_ROW_WRITES.add(task)
    task.add_done_callback(_ABSORBED_ROW_WRITES.discard)
    pending.append(task)


async def _log_absorbed_row(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    attempt: Attempt,
    error: str,
    status_code: int,
    *,
    dispatched: bool = True,
    native_capture: NativeToolCapture | None = None,
) -> None:
    try:
        await log_usage(
            db=ctx.db,
            log_writer=ctx.log_writer,
            api_key_id=ctx.api_key_id,
            model=attempt.model,
            provider=attempt.instance,
            endpoint=adapter.endpoint,
            user_id=ctx.user_id,
            error=error,
            status_code=status_code,
            native_capture=native_capture,
            latency_ms=_elapsed_ms(ctx.started_at),
            # A skipped candidate never reached a provider, whenever its row is written.
            dispatch_ms=_dispatch_ms(ctx) if dispatched else None,
            counts_toward_budget=False,
            attribution=_attribution_for(ctx, attempt, absorbed=True),
            workspace_id=ctx.workspace_id,
            tags=ctx.tags,
            source_label=ctx.source_label,
            requested_model=ctx.requested_model,
            safety_identifier=ctx.upstream_user,
        )
    except Exception:
        logger.warning(
            "Could not record absorbed attempt %d for policy %s",
            attempt.position,
            ctx.plan.policy_name if ctx.plan else "?",
            exc_info=True,
        )


async def run_non_stream(
    *,
    adapter: FormatAdapter[ResultT, Any],
    ctx: RequestContext,
    tool_ctx: ToolContext,
    call_kwargs: dict[str, Any],
    response: Response,
    provider: Any,
    model: str,
    display_model: str | None = None,
    base_request_fields: dict[str, Any] | None = None,
    prepare_kwargs: PrepareKwargs | None = None,
) -> ResultT:
    """Non-streaming dispatch with reservation settlement.

    Success applies the rate-limit headers to ``response``, writes the usage
    log (per the adapter's no-usage policy), and reconciles the reservation
    against actual cost; every failure path refunds the reservation before
    mapping the error to the format's wire envelope. An answer the provider
    returned without usage data settles per ``stream_missing_usage_policy``
    (:func:`gateway.services.budgets.missing_usage_settlement`), as a stream without
    usage does.

    ``display_model`` (a configured alias) relabels the result's ``model`` field
    before returning, so the body names the alias rather than its target; billing
    and logging above still key on the resolved target ``model``/``provider``.

    When ``ctx.plan`` holds more than one candidate (the caller named a routing
    policy with an ``on_failure`` chain) the dispatch walks them, and
    ``provider`` / ``model`` / ``display_model`` are rebound to whichever
    candidate actually served. Settlement below is untouched: it stays the single
    place a reservation is reconciled or refunded, now keyed on the serving
    attempt rather than on the head candidate. A single-candidate plan takes the
    original path unchanged, so a plain model, an alias, and a one-target policy
    are byte-identical here. ``base_request_fields`` is the credential-free
    request payload each candidate's kwargs are built from; without it, only the
    prebuilt ``call_kwargs`` can be dispatched and no fallover is possible.
    """
    # The tools and kwargs of the candidate last dispatched, which is the one that served once the walk returns.
    served_tools = tool_ctx
    served_kwargs = call_kwargs
    # Set once a plan's failure row has billed what its loop ran, so the release below does not bill it again.
    exhausted_logged = False
    # What the provider served, once it answered, and whether its settlement has committed: a
    # failure in between still owes for the answer, and one after it owes nothing more.
    served_usage: CompletionUsage | None = None
    settled = False
    # Keys the answer's charge, so a settlement retried after a commit that raised charges it once.
    answer_key = str(uuid.uuid4())
    # The answer's row, once the writer has it: a failed settlement then charges it rather than writing another.
    published: LoggedUsage | None = None
    native_capture: NativeToolCapture | None = None
    native_attempt: Attempt | None = None
    try:
        if (
            ctx.plan is not None
            and (len(ctx.plan.attempts) > 1 or ctx.plan.automatic is not None)
            and base_request_fields is not None
        ):

            async def _run_candidate(
                attempt: Attempt,
                attempt_kwargs: dict[str, Any],
                mark_locked_in: Callable[[], None],
            ) -> ResultT:
                nonlocal served_tools, served_kwargs, native_capture, native_attempt
                native_capture = None
                native_attempt = attempt
                if attempt.position > 1:
                    await top_up_reservation_for_attempt(ctx, attempt)
                served_tools = tool_ctx.for_candidate(attempt.provider.value, attempt.model)
                served_kwargs = attempt_kwargs
                native_capture = NativeToolCapture.for_provider(attempt.provider.value, trace=ctx.trace)
                observation = ctx.plan.automatic.start(attempt) if ctx.plan and ctx.plan.automatic else None
                try:
                    _mark_dispatched(
                        ctx,
                        attempt.instance,
                        attempt.model,
                        deployment_paid=attempt.deployment_paid,
                        provider_type=attempt.provider.value,
                    )
                    result = await dispatch_non_stream(
                        adapter=adapter,
                        tool_ctx=served_tools,
                        call_kwargs=attempt_kwargs,
                        on_first_response=mark_locked_in,
                        on_dispatch=_on_dispatch(ctx),
                        native_capture=native_capture,
                    )
                except BaseException as exc:
                    if observation is not None:
                        _finish_failed(observation, exc)
                    raise
                if observation is not None:
                    observation.finish(success=True)
                return result

            absorbed_rows: list[asyncio.Task[None]] = []
            # Each absorbed failure is a candidate sent the request before the one that served.
            sent = 1

            async def _absorbed(attempt: Attempt, exc: BaseException, _total: int) -> None:
                nonlocal sent
                sent += 1
                await _write_absorbed_row(
                    absorbed_rows, log_absorbed_attempt(ctx, adapter, attempt, exc, native_capture=native_capture)
                )

            async def _skipped(attempt: Attempt, refusal: HTTPException) -> None:
                await _write_absorbed_row(absorbed_rows, log_skipped_attempt(ctx, adapter, attempt, refusal))

            # The walk reports which candidate it stopped on, so the failure row
            # names the provider that actually failed rather than the end of the plan.
            stopped_on: list[Attempt] = []

            try:
                chosen, result = await walk_attempts(
                    attempts=ctx.plan.attempts,
                    base_request_fields=base_request_fields,
                    run_attempt=_run_candidate,
                    max_tool_iterations=tool_ctx.max_tool_iterations,
                    policy_name=ctx.plan.policy_name,
                    build_kwargs=_failover_kwargs(adapter, tool_ctx, ctx),
                    credential_attempt=ctx.credential_candidate,
                    prepare_kwargs=prepare_kwargs,
                    admit_attempt=_candidate_admission(ctx),
                    on_absorbed=_absorbed,
                    on_skipped=_skipped,
                    on_terminal=stopped_on.append,
                )
            except HTTPException as exhausted:
                exhausted_logged = True
                await log_exhausted_plan(
                    ctx,
                    adapter,
                    exhausted,
                    stopped_on[0] if stopped_on else None,
                    tool_tally=tool_ctx.tally,
                    native_capture=native_capture if stopped_on and native_attempt is stopped_on[0] else None,
                )
                # The walk raises from the failure that ended it, on the candidate it stopped on.
                if exhausted.__cause__ is not None and stopped_on:
                    with_provider_failure(exhausted, exhausted.__cause__, stopped_on[0].instance)
                raise
            finally:
                await _absorbed_rows_written(absorbed_rows)
            provider, model, display_model = chosen.instance, chosen.model, chosen.display_model
            served_provider: LLMProvider | None = chosen.provider
            attribution = _attribution_for(ctx, chosen)
            served_by = _served_by_headers(ctx, provider, model, chosen, sent)
        else:
            call_kwargs = await _admitted_and_prepared(ctx, adapter, prepare_kwargs, provider, model, call_kwargs)
            served_kwargs = call_kwargs
            served_provider = _single_candidate_implementation(ctx)
            _mark_dispatched(ctx, provider, model, deployment_paid=ctx.deployment_paid)
            native_capture = NativeToolCapture.for_provider(provider_key(served_provider or provider), trace=ctx.trace)
            result = await dispatch_non_stream(
                adapter=adapter,
                tool_ctx=tool_ctx,
                call_kwargs=call_kwargs,
                on_dispatch=_on_dispatch(ctx),
                native_capture=native_capture,
            )
            # A single-candidate policy still has a name and a selection reason, and
            # both belong on the row: "served by its default target" is the answer to
            # the same question a fallover answers differently.
            attribution = _attribution_for(ctx, ctx.plan.head) if ctx.plan is not None else None
            served_by = _served_by_headers(ctx, provider, model, None, 1)
        response.headers.update(served_by)
        if ctx.rate_limit_info:
            for key, value in rate_limit_headers(ctx.rate_limit_info).items():
                response.headers[key] = value
        for key, value in _container_headers(served_tools.container_lease).items():
            response.headers[key] = value
        usage_data = adapter.extract_usage(result)
        served_usage = usage_data
        # Before the row is written, so an answer a guardrail refuses is recorded as
        # refused, and still billed: the provider answered in full.
        refused: AnswerRefused | None = None
        guardrails = served_tools.guardrails
        if guardrails is not None and guardrails.reads_answer:
            try:
                await finish_result(guardrails, adapter.name, result)
            except AnswerRefused as exc:
                refused = exc
        if ctx.rate_limit_grant is not None:
            await ctx.rate_limit_grant.settle(_settled_tokens(usage_data))
        logged = LoggedUsage(None, None)
        # A model priced per request owes for the call whatever it reported, so
        # an answer without usage settles as an ordinary success.
        per_request = await bills_per_request(
            ctx.db,
            provider=provider,
            model=model,
            api_key_id=ctx.api_key_id,
            workspace_id=ctx.workspace_id,
            prices=ctx.prices,
            deployment_paid=ctx.deployment_charge is not None,
        )
        # An answer the provider returned without usage data settles per
        # ``stream_missing_usage_policy``, exactly as a stream without usage does,
        # and a guardrail-refused one still owes for the answer it refused. ``None``
        # where the row keeps what it has: an answer with usage, or one priced per
        # request, which owes its flat rate whatever it reported.
        missing_usage = (
            await _missing_usage_settlement(
                uow=ctx.uow,
                db=ctx.db,
                config=ctx.config,
                provider=provider,
                model=model,
                estimate_inputs=ctx.estimate_inputs,
                prices=ctx.prices,
                organization_id=ctx.organization_id,
                deployment_paid=ctx.deployment_charge is not None,
                # The implementation the dispatched candidate resolved to, which a hosted region's name or an
                # organization key's slug is not.
                provider_type=ctx.serving[3] if ctx.serving is not None else None,
            )
            if usage_data is None and ctx.reservation is not None and not per_request
            else None
        )
        error = UpstreamFailure(refused).logged_message if refused is not None else None
        status_code = refused.status_code if refused is not None else None
        # A request whose provider reported no usage still owes for the tool
        # calls it ran, so a non-empty tally forces the row that
        # ``log_success_without_usage = False`` would otherwise suppress.
        if (
            usage_data is not None
            or refused is not None
            or adapter.log_success_without_usage
            or not tool_ctx.tally.is_empty()
            or per_request
            or missing_usage is not None
        ):
            logged = await record_usage(
                request_facts=ctx.price_facts,
                result_tier=service_tier_on(result),
                native_capture=native_capture,
                db=ctx.db,
                log_writer=ctx.log_writer,
                api_key_id=ctx.api_key_id,
                model=model,
                provider=provider,
                provider_type=(
                    (ctx.serving[3] if ctx.serving is not None else ctx.served_provider_type)
                    or ctx.config.provider_instance_type(provider_key(provider))
                ),
                endpoint=adapter.endpoint,
                user_id=ctx.user_id,
                usage_override=usage_data,
                # ``fail`` bills the estimate under a row that names no failure of
                # the caller's, as a stream's row does. A refusal keeps its own.
                error=missing_usage.error if missing_usage is not None and refused is None else error,
                status_code=status_code,
                cost_override=missing_usage.cost_override if missing_usage is not None else None,
                answered=refused is not None,
                latency_ms=_elapsed_ms(ctx.started_at),
                dispatch_ms=_dispatch_ms(ctx),
                requested_model=ctx.requested_model,
                counts_toward_budget=_handle_counts_toward_budget(ctx.reservation),
                attribution=attribution,
                tool_tally=tool_ctx.tally,
                workspace_id=ctx.workspace_id,
                request_id=ctx.request_id,
                tags=ctx.tags,
                source_label=ctx.source_label,
                safety_identifier=ctx.upstream_user,
                prices=ctx.prices,
                deployment_paid=ctx.deployment_charge is not None,
            )
            published = logged
        await _settle_answer(
            ctx,
            provider,
            model,
            logged,
            usage_data,
            key=answer_key,
            missing_usage=missing_usage,
        )
        settled = True
        if refused is not None:
            raise refused
        _attach_settled_cost(adapter, result, logged)
        bridge = tool_ctx.sandbox_files
        report_files = eligible_for_file_header(adapter.name, result, response)
        if bridge is not None or report_files:
            files = SandboxFileBridge.produced_files(adapter.name, result)
            file_report = UnavailableFiles(adapter.name, bridge) if files and report_files else None
            if file_report is not None:
                file_report.record(files)
            if bridge is not None:
                await bridge.store_inline_outputs(adapter.name, result)
                await _copy_provider_files(
                    ctx, bridge, files, provider=served_provider, instance=provider, call_kwargs=served_kwargs
                )
            if file_report is not None:
                await file_report.add_header(response)
        if display_model is not None:
            relabel_model(result, display_model)
        return result
    except AnswerRefused:
        # Settled above, as the answer it refused.
        raise
    except HTTPException as e:
        await _release_after_failure(
            ctx,
            adapter,
            provider,
            model,
            e,
            error=str(e.detail),
            status_code=e.status_code,
            tool_tally=tool_ctx.tally,
            logged=exhausted_logged,
            native_capture=native_capture,
        )
        raise
    except MaxToolIterationsExceeded as e:
        # Gateway-owned cap, not an upstream provider failure. 422 lets
        # callers distinguish a runaway tool loop from a real outage.
        logger.warning("Tool loop iteration cap hit: cap=%d", served_tools.max_tool_iterations)
        await _log_failure_and_refund(
            ctx,
            adapter,
            provider,
            model,
            str(e),
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            attribution=_failure_attribution(ctx),
            tool_tally=tool_ctx.tally,
            usage=answered_rounds_usage(adapter, e),
            native_capture=native_capture,
        )
        raise adapter.error(422, str(e), ErrorKind.INVALID_REQUEST) from e
    except SandboxNotReachableError as e:
        # Sandbox is gateway-side infra, not an LLM provider. Clearer detail
        # so operators don't chase a provider outage that's really the
        # sandbox container being down.
        # codeql[py/clear-text-logging-sensitive-data]
        logger.error("Sandbox unreachable for %s:%s: %s", provider, model, e)
        refusal = _sandbox_error(adapter, e, tool_ctx=served_tools)
        await _release_after_failure(
            ctx,
            adapter,
            provider,
            model,
            e,
            error=str(refusal.detail),
            status_code=refusal.status_code,
            tool_tally=tool_ctx.tally,
            logged=False,
            native_capture=native_capture,
        )
        if isinstance(e, SandboxSessionGoneError):
            await served_tools.forget_container()
        raise refusal from e
    except Exception as e:
        ctx.unavailable_model_reporter.report(
            e, instance=provider, model=model, uses_deployment_credential=ctx.deployment_paid
        )
        failure = UpstreamFailure(e)
        usage = answered_rounds_usage(adapter, e)
        if (served_usage is not None or published is not None) and not settled:
            # The provider answered and settling the answer failed here. What the
            # settlement wrote is uncommitted, so it is discarded and the answer
            # billed once below.
            await _discard_uncommitted(ctx)
            usage = served_usage
        if published is not None and not settled:
            # The answer's row is already written and cannot be retracted, so only its charge is redone.
            await _settle_answer(ctx, provider, model, published, served_usage, key=answer_key)
        else:
            await _log_failure_and_refund(
                ctx,
                adapter,
                provider,
                model,
                failure.logged_message,
                failure.logged_status,
                attribution=_failure_attribution(ctx),
                # A settled request already paid for its tools and its answer.
                tool_tally=None if settled else tool_ctx.tally,
                usage=None if settled else usage,
                charge_key=answer_key,
                native_capture=native_capture,
            )
        # codeql[py/clear-text-logging-sensitive-data]
        _failure_log(failure)("Provider call failed for %s:%s: %s", provider, model, e)
        raise with_provider_failure(
            adapter.provider_error(e, _model_as_named(provider, model, display_model)), e, provider
        ) from e
    finally:
        if native_capture is not None:
            native_capture.finish()
