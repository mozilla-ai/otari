from __future__ import annotations

import hashlib
import json
import sys
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, ParamSpec, Protocol, TypeVar

if TYPE_CHECKING:
    from gateway.api.routes._pipeline_admission import ReservationRoundGate

import httpx
from any_llm.types.completion import (
    CompletionUsage,
)
from fastapi import HTTPException, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    ToolPorts,
)
from gateway.api.routes._attempts import (
    CandidateCannotServe,
)
from gateway.api.routes._guardrail_targets import RequestTarget
from gateway.api.routes._guardrails import RequestGuardrails
from gateway.api.routes._helpers import (
    GUARDRAILS_RESULT_HEADER,
)
from gateway.api.routes._sponsorship import ENCRYPTED_REASONING, REASONING_FIELDS, SponsorshipDecline
from gateway.api.routes._tools import (
    _resolve_sandbox_purpose_hint,
    _resolve_web_search_purpose_hint,
)
from gateway.core.config import (
    ATTEMPT_COUNT_HEADER,
    DEPLOYMENT_PAID_HEADER,
    END_USER_BUDGET_HEADER,
    FALLBACK_HEADER,
    MODEL_HEADER,
    PROVIDER_HEADER,
    RESPONSE_DURATION_HEADER,
    SERVER_TIMING_HEADER,
    SPONSORED_HEADER,
    GatewayConfig,
)
from gateway.core.error_codes import (
    BUDGET_EXCEEDED,
    COUNTRY_NOT_SUPPORTED,
    ErrorKind,
    error_headers,
)
from gateway.core.settings.tools import effective_web_search_max_calls
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.budget_exceptions import (
    SpendCeilingExceededError,
)
from gateway.exceptions.inference_exceptions import StoredStateOnManagedCredentialError
from gateway.exceptions.tools_exceptions import (
    ContainerOnManagedCredentialError,
)
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Histogram
from gateway.metrics import Counter as PrometheusCounter
from gateway.models.api_keys import APIKey
from gateway.models.guardrails import GuardrailConfig
from gateway.models.mcp import McpServerConfig
from gateway.models.money import as_float
from gateway.models.pricing import SettledSource
from gateway.models.tools import (
    ResolvedCodeExecutionPolicy,
)
from gateway.models.usage import UsageLog
from gateway.ports.billing_port import (
    NO_TOOLS,
    BillingPort,
    Sponsorship,
    ToolUse,
)
from gateway.ports.code_execution_port import CodeExecutionPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.rate_limit import (
    RateLimitGrant,
    RateLimitInfo,
)
from gateway.schemas.inference import SettledCost
from gateway.schemas.usage_and_telemetry import (
    DroppedCandidateRecord,
    OfferingRatesRecord,
    PlanAttemptRecord,
    RoutingPlanRecord,
)
from gateway.services.budgets import (
    EstimateInputs,
    ReservationHandle,
)
from gateway.services.catalog import metadata_entry
from gateway.services.code_execution import (
    ContainerLease,
    SandboxContainerRegistry,
    names_provider_container,
)
from gateway.services.files import SandboxFileBridge
from gateway.services.inference import (
    DeploymentCharge,
    UnavailableModelReporter,
    UnidentifiedEndUserError,
    end_user_identifier,
    provider_failure,
)
from gateway.services.log_writer import LogWriter
from gateway.services.mcp_loop import (
    AnsweredRounds,
    LoopRounds,
    RoundGate,
    ToolBackend,
)
from gateway.services.memory import MemoryToolBackend
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.pricing import (
    NO_FACTS,
    PriceFacts,
)
from gateway.services.pricing_service import (
    RequestPrices,
)
from gateway.services.provider_kwargs import (
    ResolvedProvider,
    provider_key,
)
from gateway.services.providers import (
    CountryGate,
)
from gateway.services.routing import (
    CompiledPlan,
    RoutingSignal,
)
from gateway.services.sandbox_backend import (
    CODE_EXECUTION_TOOL_NAME,
    DEFAULT_EXEC_TIMEOUT_S,
    SandboxBackend,
    SandboxNotReachableError,
    SandboxSessionGoneError,
    SandboxUnavailableError,
)
from gateway.services.tool_usage import (
    ToolUsageTally,
)
from gateway.services.tools import (
    CONTAINER_GONE_DETAIL_TEMPLATE,
    NO_WEB_TOOLS,
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    AdmittedFileSearch,
    AdmittedWebTools,
    Dialect,
    FileSearchSource,
    McpSignInNeeded,
    ToolUseBudget,
    WebFetchBackend,
    WebSearchBackend,
    WebSearchDefaults,
    WebToolCallCap,
    anthropic_code_execution_is_free,
    build_web_search_backends,
    is_caller_function_tool,
    native_rendering,
    read_web_fetch_max_uses,
    read_web_search_max_uses,
)
from gateway.services.traces import (
    NativeToolCapture,
    RequestTrace,
    SessionRef,
)
from gateway.services.web_retrieval_policy import DomainPolicy
from gateway.streaming import (
    StreamFormat,
)
from gateway.types.attempt import Attempt
from gateway.types.offering_rates import OfferingRates
from gateway.types.session_principal import SessionPrincipal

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
    if prompt_tokens:
        TOKENS.labels(provider=provider, model=model, type="input").inc(prompt_tokens)
    if completion_tokens:
        TOKENS.labels(provider=provider, model=model, type="output").inc(completion_tokens)


def record_cost(provider: str, model: str, cost: float) -> None:
    REQUEST_COST_DOLLARS.labels(provider=provider, model=model).observe(cost)


def record_inline_cost_settlement(outcome: str) -> None:
    INLINE_COST_SETTLEMENTS.labels(outcome=outcome).inc()


API_KEY_VALIDATION_FAILED_DETAIL = "API key validation failed"


API_KEY_NO_USER_DETAIL = "API key has no associated user"


NO_UPSTREAM_USER_DETAIL = (
    "This request has no workspace and user, so Otari cannot send the provider the end-user identifier it requires"
)


ORGANIZATION_GUARDRAILS_UNRESOLVABLE_DETAIL = "Organization guardrails could not be resolved for this request"


ORGANIZATION_GUARDRAIL_CREDENTIAL_UNREADABLE_DETAIL = (
    "A configured organization guardrail's credential could not be read"
)


HOSTED_CREDENTIAL_UNUSABLE_DETAIL = "No upstream provider is available to serve this model"


SANDBOX_UNREACHABLE_DETAIL = (
    "code_execution sandbox unreachable. Check the sandbox URL in the dashboard's "
    "Tools settings, or OTARI_SANDBOX_URL, and that the container is running."
)


SANDBOX_UNAVAILABLE_DETAIL = "code_execution sandbox temporarily unavailable. Retry later."


def _model_as_named(provider: Any, model: str, display_model: str | None) -> str:
    if display_model is not None:
        return display_model
    return f"{provider_key(provider)}:{model}" if provider else model


def answered_rounds_usage(adapter: FormatAdapter[Any, Any], exc: BaseException | None) -> CompletionUsage | None:
    return rounds_usage(adapter, AnsweredRounds.of(exc))


def rounds_usage(adapter: FormatAdapter[Any, Any], answered: AnsweredRounds | None) -> CompletionUsage | None:
    if answered is None:
        return None
    if answered.result is not None:
        return adapter.extract_usage(answered.result)
    reported = (adapter.extract_stream_usage(event) for event in reversed(answered.events))
    return next((usage for usage in reported if usage is not None), None)


def with_provider_failure(error: HTTPException, exc: BaseException, provider: str | None) -> HTTPException:
    failure = provider_failure(exc, provider)
    if failure is None or error.status_code < status.HTTP_500_INTERNAL_SERVER_ERROR:
        return error
    error.headers = {**(error.headers or {}), **failure.as_headers()}
    return error


class FormatAdapter(Protocol, Generic[ResultT, ChunkT]):
    """Methods must resolve provider-call and tool-loop functions as module globals of the route
    module at call time so tests can monkeypatch them.
    """

    name: Dialect
    endpoint: str
    stream_format: StreamFormat

    def stream_completion(self) -> Callable[[Any], bool] | None: ...

    def error(
        self,
        status_code: int,
        message: str,
        kind: ErrorKind = ErrorKind.API,
        headers: dict[str, str] | None = None,
    ) -> HTTPException: ...

    def provider_error(self, exc: BaseException, model: str | None = None) -> HTTPException: ...

    def stream_error_payload(self, exc: BaseException, provider: str | None = None) -> str:
        """The status line is already on the wire, so this event is the only place the caller learns
        what kind of failure ended the stream.
        """
        ...

    def format_chunk(self, chunk: ChunkT) -> str: ...

    def extract_stream_usage(self, chunk: ChunkT) -> CompletionUsage | None: ...

    def extract_usage(self, result: ResultT) -> CompletionUsage | None: ...

    def attach_cost(self, value: ResultT | ChunkT, settlement: SettledCost) -> bool: ...

    def is_stream_cost_carrier(self, chunk: ChunkT) -> bool: ...

    # Chat and responses write a usage row for a successful non-streaming call without usage;
    # messages skips it.
    log_success_without_usage: bool

    async def call_provider(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> ResultT: ...

    async def open_provider_stream(
        self, kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
    ) -> AsyncIterator[ChunkT]: ...

    def prepare_stream_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]: ...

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
    ) -> dict[str, Any]: ...

    def local_attempt_kwargs(
        self,
        attempt: Attempt,
        base_request_fields: dict[str, Any],
    ) -> dict[str, Any]:
        """The shape is format-specific: the responses format splits provider from model and
        rebuilds its Codex extra-body for the candidate being tried.
        """
        ...


_DOMAIN_ERROR_KINDS = {
    status.HTTP_403_FORBIDDEN: ErrorKind.PERMISSION,
    status.HTTP_404_NOT_FOUND: ErrorKind.NOT_FOUND,
}


def domain_error(adapter: FormatAdapter[Any, Any], exc: TenancyError) -> HTTPException:
    """A 4xx message is written for the caller and sent as it is; a 5xx message describes the
    deployment, so it goes to the log.
    """
    if exc.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
        logger.error("Request failed: %s", exc.message)
        return adapter.error(exc.status_code, "Internal server error", ErrorKind.API)
    headers = error_headers(exc.error_code) if exc.error_code is not None else {}
    if isinstance(exc, KeyScopeMissingError):
        headers = {**headers, **exc.headers}
    return adapter.error(
        exc.status_code,
        exc.message,
        _DOMAIN_ERROR_KINDS.get(exc.status_code, ErrorKind.INVALID_REQUEST),
        headers=headers or None,
    )


def _country_refusal(
    adapter: FormatAdapter[Any, Any], detail: str, *, code: str = COUNTRY_NOT_SUPPORTED
) -> HTTPException:
    return adapter.error(status.HTTP_403_FORBIDDEN, detail, ErrorKind.PERMISSION, headers=error_headers(code))


class RequestContext:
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
        sponsorship_declined: SponsorshipDecline | None = None,
    ) -> None:
        self.config = config
        self.requested_model = requested_model
        self.sponsorship = sponsorship
        self.sponsorship_declined = sponsorship_declined
        self.sponsorship_note: tuple[bool, str | None] = (False, None)
        self.sponsorship_claimed = False
        self.sponsorship_billing: BillingPort | None = None
        self.sponsorship_released = False
        self.api_key = api_key
        self.session = session
        self.trace = trace
        self.request_id = request_id
        self.db = db
        self.uow = uow
        self.log_writer = log_writer
        self.unavailable_model_reporter = unavailable_model_reporter
        self.api_key_id = api_key_id
        # Resolved once: a master-key workspace comes from ``default_workspace_id``, never memoized,
        # so per-lookup resolution costs two reads each.
        self.organization_id = organization_id
        self.user_id = user_id
        self.upstream_user = upstream_user
        self.country_gate = country_gate
        self.tags = tags
        self.source_label = source_label
        # Reused for the rare fallback resolve in resolve_dispatch_provider, so an unparseable gate
        # selector still gets organization-scoped keys.
        self.workspace_id = workspace_id
        self.rate_limit_info = rate_limit_info
        self.rate_limit_grant = rate_limit_grant
        self.reservation = reservation
        # Recording it here lets the release site reconcile instead of refunding, since
        # refund_reservation releases the hold without writing spend.
        self.tool_charge: Decimal = Decimal(0)
        self.tool_charge_tokens = 0
        # A fallover's top-up holds it on top of the next candidate's estimate, since those calls
        # are billed whichever attempt wins.
        self.tool_hold: Decimal = Decimal(0)
        self.deployment_charge: DeploymentCharge | None = None
        self.tool_funding: DeploymentCharge | None = None
        self.deployment_paid = False
        self.stored_state_refusal: HTTPException | None = None
        self.started_at = started_at
        # Splits ``Server-Timing`` into the gateway's time and the provider's.
        self.dispatched_at: float | None = None
        self.serving: tuple[str, str, bool, str] | None = None
        # The implementation served, which a hosted alternate region's instance name is not.
        self.served_provider_type: str | None = None
        self.request_extras: dict[str, Any] = {}
        # Reused for dispatch so the provider-kwargs build is not redone, which for Vertex AI re-
        # parses service-account credentials from disk.
        self.resolved_provider = resolved_provider
        self.credential_candidate: Callable[[Attempt], Awaitable[Attempt]] | None = None
        self.model_provider: ModelProviderPort | None = None
        # ``loaded`` tells no row apart from not consulted.
        self.code_execution_policy = code_execution_policy
        self.code_execution_policy_loaded = code_execution_policy_loaded
        # None for a plain model or an alias; settlement stays keyed on whichever attempt serves,
        # not the head the pricing gate used.
        self.plan = plan
        # Kept so a fallover to a differently priced candidate can reprice and top up, rather than
        # serve a pricier model on a cheaper hold.
        self.estimate_inputs = estimate_inputs
        # Settlement takes the tier the provider reports instead of the one asked for.
        self.price_facts = price_facts
        self.prices = prices
        # Ties a routed request's usage rows together; equal to request_id when routed, None for an
        # unrouted request whose rows take request_id directly.
        self.request_group_id = request_group_id
        self.end_user_budget_id = end_user_budget_id

    @property
    def selector(self) -> str:
        terms = _terms_of(self)
        if terms is not None:
            return terms.model
        assert self.requested_model is not None
        return self.requested_model


def _guardrail_headers(response: Response | None) -> dict[str, str]:
    """A streamed answer is a StreamingResponse the route builds itself, which takes no headers from
    the injected one, so the verdict is carried by hand.
    """
    value = response.headers.get(GUARDRAILS_RESULT_HEADER) if response is not None else None
    return {GUARDRAILS_RESULT_HEADER: value} if value else {}


MEMORY_ARM_HEADER = "Otari-Memory-Arm"
MEMORY_RECALLED_HEADER = "Otari-Memory-Recalled"


def _memory_headers(response: Response | None) -> dict[str, str]:
    """What memory did, as recall wrote it on the injected ``Response``, carried across to a stream likewise."""
    if response is None:
        return {}
    names = (MEMORY_ARM_HEADER, MEMORY_RECALLED_HEADER)
    return {name: value for name in names if (value := response.headers.get(name)) is not None}


def _end_user_headers(ctx: RequestContext) -> dict[str, str]:
    return {END_USER_BUDGET_HEADER: ctx.end_user_budget_id} if ctx.end_user_budget_id else {}


def _served_by_headers(
    ctx: RequestContext, provider: Any, model: str, chosen: Attempt | None, sent: int
) -> dict[str, str]:
    """``sent`` counts the candidates the request was sent to, so a skipped candidate is not in it
    but still makes the one that served a fallback.
    """
    fell_back = chosen is not None and ctx.plan is not None and ctx.plan.is_fallback(chosen)
    deployment_paid = chosen.deployment_paid if chosen is not None else ctx.deployment_paid
    headers = {PROVIDER_HEADER: provider_key(provider)}
    # A model string a provider accepted but a header cannot carry would fail the response after the
    # provider answered.
    if model.isascii() and model.isprintable():
        headers[MODEL_HEADER] = model
    now = time.monotonic()
    if _served_on_sponsored_terms(ctx):
        headers[SPONSORED_HEADER] = "true"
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


def _served_on_sponsored_terms(ctx: RequestContext) -> bool:
    return _terms_of(ctx) is not None and ctx.sponsorship_claimed and not ctx.sponsorship_released


def _mark_dispatched(
    ctx: RequestContext, instance: str, model: str, *, deployment_paid: bool, provider_type: str | None = None
) -> None:
    """A hosted alternate region's instance name is not the implementation models.dev lists, so the
    single-attempt path records the resolved one.
    """
    ctx.serving = (
        instance,
        model,
        deployment_paid,
        provider_type or ctx.served_provider_type or ctx.config.provider_instance_type(instance),
    )


def _on_dispatch(ctx: RequestContext) -> Callable[[], None]:

    def note() -> None:
        if ctx.dispatched_at is None:
            ctx.dispatched_at = time.monotonic()

    return note


def _server_timing(ctx: RequestContext, now: float) -> dict[str, str]:
    """``otari`` runs from the preamble to the first provider call, ``upstream`` from there to the
    answer or first chunk; a tool-loop stream is not held.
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
    """Each anchor is scoped to the requested model, which keeps a subagent on another model from
    taking or dropping the binding.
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
    """Scoping the cache key to the caller stops tenants sharing an upstream account from using
    cached-token counts as an exact-prefix oracle.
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


def hosted_model_not_offered_detail(selector: str) -> str:
    return f"Model '{selector}' is not offered on this deployment."


@dataclass(frozen=True)
class RoutingAttribution:
    policy_name: str
    selection_reason: str
    position: int
    attempt_count: int
    request_group_id: str
    absorbed: bool = False
    routing_plan: dict[str, Any] | None = None
    """Why the plan looked the way it did, as stored on the row; see :func:`_routing_plan_record`."""


def _row_status(*, error: str | None, attribution: RoutingAttribution | None, incomplete: bool = False) -> str:
    """A recovered attempt is ``absorbed``, never ``error``, or every error metric would report an
    outage for a working fallback chain.
    """
    if error is None:
        return "incomplete" if incomplete else "success"
    if attribution is not None and attribution.absorbed:
        return "absorbed"
    return "error"


def spend_ceiling_refusal(exc: SpendCeilingExceededError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=str(exc),
        headers=error_headers(BUDGET_EXCEEDED, budget_scope=exc.scope_type, retry_after=exc.retry_after),
    )


BUDGETS_UNAVAILABLE_DETAIL = "Budgets could not be checked for a fallback, so it was not sent."


def budget_exhausted_mid_failover_detail() -> str:
    return (
        "Budget exhausted while failing over. The next candidate prices higher than the one that "
        "failed, and reserving the difference would exceed the remaining budget, so the chain was "
        "stopped rather than allowed to overshoot. Raise the budget, or order the policy so no "
        "on_failure entry prices above its selected candidate."
    )


class ToolContext:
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
        omitted_search: bool = False,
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
        file_search: AdmittedFileSearch | None = None,
        memory: MemoryToolBackend | None = None,
        memory_declared: bool = False,
        memory_recall: str | None = None,
    ) -> None:
        self.config = config
        self.file_search = file_search
        # Whether the caller's tools held the memory declaration, which their remaining tools no longer do.
        self.memory_declared = memory_declared
        # Memory's tools for the request's caller, where it asked for them or its workspace offers them unasked.
        self.memory = memory
        # What automatic recall found for the request's newest turn, for the route to add to it; None for nothing.
        self.memory_recall = memory_recall
        self.output_cap = output_cap
        self.workspace_id = workspace_id
        self.guardrails = guardrails
        self.mcp_server_configs = mcp_server_configs
        self.mcp_sign_in = tuple(mcp_sign_in)
        self.use_sandbox = use_sandbox
        self.sandbox_files = sandbox_files
        self.sandbox_tool_entry = sandbox_tool_entry
        self.code_execution_port = code_execution_port
        # A workspace policy may only lower it, so the deployment's default is the ceiling.
        self.sandbox_timeout_s = min(DEFAULT_EXEC_TIMEOUT_S, float(sandbox_exec_timeout_s or DEFAULT_EXEC_TIMEOUT_S))
        self.sandbox_session_image = sandbox_session_image
        self.sandbox_allowed_tools = sandbox_allowed_tools
        # ``container_lease`` is what the request ends up holding, set by the backend when its
        # session opens, and is what the response reports.
        self.sandbox_container_lease = sandbox_container_lease
        self.sandbox_containers = sandbox_containers
        self.container_lease: ContainerLease | None = None
        self.web = web if web is not None else NO_WEB_TOOLS
        self.web_provider_client = web_provider_client
        self.remaining_user_tools = remaining_user_tools
        self.omitted_search = omitted_search
        self.max_tool_iterations = max_tool_iterations
        self.tools_header = tools_header
        # One tally per request lives here, not on the backend, because the streaming path tears the
        # backend down while the response is still settling.
        if shared is None:
            caps = _tool_use_caps(self.web_search_tool_entry, self.web_fetch_tool_entry)
            web_call_cap = WebToolCallCap(effective_web_search_max_calls(config))
            web_tools = _web_tool_names(self.web_search_tool_entry, self.web_fetch_tool_entry)
            shared = SharedToolUse(
                use_budget=_request_use_budget(
                    caps, web_tools=web_tools, web_call_cap=web_call_cap, file_search=file_search
                ),
                web_call_cap=web_call_cap,
            )
        self.tally: ToolUsageTally = shared.tally
        if anthropic_code_execution_is_free(remaining_user_tools):
            self.tally.provider_code_execution_free = True
        self.rounds: LoopRounds = shared.rounds
        self.trace = trace
        self.use_budget: ToolUseBudget | None = shared.use_budget
        self.round_gate: ReservationRoundGate | None = shared.round_gate
        self.web_call_cap: WebToolCallCap = shared.web_call_cap
        self.candidate_variants: dict[tuple[str | None, str | None], CandidateVariant] = {}
        self.reserved_tool_names: frozenset[str] = frozenset(self.declared_gateway_tools) | (
            MemoryToolBackend.tool_names if memory is not None else frozenset()
        )

    def for_candidate(self, provider: str | None, model: str | None) -> ToolContext:
        variant = self.candidate_variants.get((provider, model))
        if variant is None:
            return self
        if isinstance(variant.tools, HTTPException):
            raise CandidateCannotServe(variant.tools)
        return variant.tools

    def request_fields_for(
        self, provider: str | None, model: str | None, base_fields: dict[str, Any]
    ) -> dict[str, Any]:
        if self.for_candidate(provider, model) is self:
            return base_fields
        request_fields = self.candidate_variants[(provider, model)].request_fields
        assert request_fields is not None
        return request_fields

    def build_request_fields(self, build: Callable[[ToolContext], dict[str, Any]]) -> dict[str, Any]:
        for variant in {id(variant): variant for variant in self.candidate_variants.values()}.values():
            if isinstance(variant.tools, ToolContext) and variant.tools is not self:
                variant.request_fields = build(variant.tools)
        return build(self)

    def build_sandbox_backend(self) -> SandboxBackend:
        """Three call sites open a backend and each needs every admission-resolved value; spelling
        the arguments once stops one site missing a new field.
        """
        assert self.code_execution_port is not None
        return _facade_attr("SandboxBackend", SandboxBackend, _orig_SandboxBackend)(
            port=self.code_execution_port,
            purpose_hint=_resolve_sandbox_purpose_hint(self.sandbox_tool_entry, self.config),
            timeout_s=self.sandbox_timeout_s,
            # The iteration cap bounds rounds, not calls, so the backend widens it for the session
            # lease instead of taking it as the number of executions.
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
        if self.sandbox_containers is None or self.sandbox_container_lease is None:
            return
        try:
            await self.sandbox_containers.forget(self.sandbox_container_lease.container_id)
        except Exception:  # noqa: BLE001 - the next resume refuses it anyway
            logger.warning("could not drop gone container %s", self.sandbox_container_lease.container_id, exc_info=True)

    @property
    def tools_extracted(self) -> bool:
        return (
            self.omitted_search
            or self.sandbox_tool_entry is not None
            or self.web_search_tool_entry is not None
            or self.web_fetch_tool_entry is not None
            or self.file_search is not None
            or self.memory_declared
        )

    @property
    def web_search_declared_name(self) -> str | None:
        name = (self.web_search_tool_entry or {}).get("name")
        return name if isinstance(name, str) and name else None

    @property
    def declared_gateway_tools(self) -> dict[str, dict[str, Any] | None]:
        file_search = self.file_search
        declared = {
            WEB_SEARCH_TOOL_NAME: (self.web_search_tool_entry, self.use_web_search),
            WEB_FETCH_TOOL_NAME: (self.web_fetch_tool_entry, self.use_web_fetch),
            CODE_EXECUTION_TOOL_NAME: (self.sandbox_tool_entry, self.use_sandbox),
            AdmittedFileSearch.TOOL_NAME: (file_search.tool_entry if file_search else None, file_search is not None),
        }
        return {name: entry for name, (entry, in_use) in declared.items() if in_use}

    def native_tools(self, dialect: Dialect) -> frozenset[str]:
        """A caller who declared a tool in a provider's words is owed that provider's items back."""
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
            or self.file_search is not None
            or self.memory is not None
        )

    def build_web_backends(self) -> Sequence[WebSearchBackend | WebFetchBackend]:
        search_tool_entry = self.web_search_tool_entry or {}
        return _facade_attr("build_web_search_backends", build_web_search_backends, _orig_build_web_search_backends)(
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
    tally: ToolUsageTally = field(default_factory=ToolUsageTally)
    rounds: LoopRounds = field(default_factory=LoopRounds)
    use_budget: ToolUseBudget | None = None
    round_gate: ReservationRoundGate | None = None
    web_call_cap: WebToolCallCap = field(kw_only=True)


def _tool_use_caps(search_entry: dict[str, Any] | None, fetch_entry: dict[str, Any] | None) -> dict[str, int]:
    """A cap of ``0`` refuses every call; reading it as uncapped would answer a spend limit with
    unlimited spend.
    """
    caps = (
        (WEB_SEARCH_TOOL_NAME, read_web_search_max_uses(search_entry)),
        (WEB_FETCH_TOOL_NAME, read_web_fetch_max_uses(fetch_entry)),
    )
    return {name: cap for name, cap in caps if cap is not None}


def _web_tool_names(search_entry: dict[str, Any] | None, fetch_entry: dict[str, Any] | None) -> frozenset[str]:
    declared = ((WEB_SEARCH_TOOL_NAME, search_entry), (WEB_FETCH_TOOL_NAME, fetch_entry))
    return frozenset(name for name, entry in declared if entry is not None)


def _request_use_budget(
    caps: dict[str, int],
    *,
    web_tools: frozenset[str],
    web_call_cap: WebToolCallCap,
    file_search: AdmittedFileSearch | None = None,
) -> ToolUseBudget | None:
    if not caps and not web_tools and file_search is None:
        return None
    own = {file_search.TOOL_NAME: file_search.cap} if file_search is not None else {}
    return ToolUseBudget(caps, call_cap=web_call_cap, call_capped=web_tools, own_caps=own)


@dataclass(eq=False)
class CandidateVariant:
    tools: ToolContext | HTTPException
    request_fields: dict[str, Any] | None = None


@dataclass(frozen=True)
class EffectiveGuardrails:
    """``in_process`` is its own field because after the merge such an entry's url is None, which
    looks like a remote entry using the default service.
    """

    configs: list[GuardrailConfig] | None
    credentials: dict[str, str]
    mandated: frozenset[str]
    in_process: dict[str, uuid.UUID]


@dataclass(frozen=True, kw_only=True)
class DeclaredTools:
    code_execution_header: str | None = None
    container_id: str | None = None
    guardrail_targets: Callable[[], Sequence[RequestTarget]]
    guardrails: list[GuardrailConfig] | None
    max_tool_iterations: int | None
    mcp_server_ids: list[uuid.UUID] | None
    mcp_servers: list[McpServerConfig] | None
    tools: list[dict[str, Any]] | None
    tools_header: str | None
    web_fetch_header: str | None = None
    web_search_header: str | None = None
    search_defaults: WebSearchDefaults = WebSearchDefaults()
    memory_header: str | None = None
    # The text of the request's newest turn when the user wrote it, which automatic recall searches memory for;
    # None for a turn that hands back tool results, which is no new question.
    recall_query: str | None = None
    # The user's turns before it, which recall searches with it: they often say what a follow-up is about.
    recall_context: str | None = None

    def declares_any(self) -> bool:
        """A function the caller runs itself is not one: the model only names it and the caller's
        own code answers.
        """
        return bool(
            any(not is_caller_function_tool(entry) for entry in self.tools or ())
            or self.mcp_servers
            or self.mcp_server_ids
            or self.tools_header
            or self.code_execution_header
            or self.web_fetch_header
            or self.web_search_header
            or self.container_id
            or (self.memory_header or "").strip().lower() == "on"
        )


@dataclass(frozen=True, kw_only=True)
class ToolBackends:
    ports: ToolPorts
    sandbox_containers: SandboxContainerRegistry | None = None
    sandbox_files: SandboxFileBridge | None = None
    billing: BillingPort | None = None
    file_search: FileSearchSource | None = None


def service_tier_on(result: object) -> str | None:
    """A Responses stream event names the tier on the response it carries."""
    tier = getattr(result, "service_tier", None)
    if tier is None:
        tier = getattr(getattr(result, "response", None), "service_tier", None)
    return tier if isinstance(tier, str) else None


def request_started(row: UsageLog) -> datetime:
    return row.timestamp - timedelta(milliseconds=row.latency_ms or 0)


def _elapsed_ms(started_at: float | None) -> int | None:
    """None when no start was captured, so the usage log records NULL rather than a misleading zero."""
    if started_at is None:
        return None
    return round((time.monotonic() - started_at) * 1000)


def _ttft_ms(started_at: float | None, first_chunk_at: float | None) -> int | None:
    """TTFT is fixed when the first chunk arrives, so it is not measured against now: settlement
    callbacks fire after the stream ends.
    """
    if started_at is None or first_chunk_at is None:
        return None
    return round((first_chunk_at - started_at) * 1000)


def _dispatch_ms(ctx: RequestContext) -> int | None:
    if ctx.dispatched_at is None:
        return None
    return round((ctx.dispatched_at - ctx.started_at) * 1000)


UNPRICED_WARNING_INTERVAL_S = 3600.0


_UNPRICED_WARNING_MAX_MODELS = 1024


_unpriced_warned_at: dict[str, float] = {}


def _evict_unpriced_warnings(now: float) -> None:
    expired = [
        ref
        for ref, at in _facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at).items()
        if now - at >= UNPRICED_WARNING_INTERVAL_S
    ]
    for ref in expired:
        del _facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at)[ref]
    if (
        len(_facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at))
        >= _UNPRICED_WARNING_MAX_MODELS
    ):
        del _facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at)[
            min(
                _facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at),
                key=_facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at).__getitem__,
            )
        ]


def _warn_unpriced_model(model_ref: str, *, unit: str | None = None) -> None:
    now = time.monotonic()
    last = _facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at).get(model_ref)
    if last is not None and now - last < UNPRICED_WARNING_INTERVAL_S:
        return
    if (
        last is None
        and len(_facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at))
        >= _UNPRICED_WARNING_MAX_MODELS
    ):
        _evict_unpriced_warnings(now)
    _facade_attr("_unpriced_warned_at", _unpriced_warned_at, _orig__unpriced_warned_at)[model_ref] = now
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
    """``pricing_source`` is set only when the model's own tokens were priced, so a row whose cost
    is tool charges alone has a cost with no source.
    """

    cost: Decimal | None
    pricing_source: SettledSource | None
    deployment_paid_cost: Decimal | None = None
    deployment_paid_tools: Mapping[str, ToolUse] = NO_TOOLS
    tool_cost: Decimal | None = None


_STORED_STATE_FIELDS = ("previous_response_id", "conversation")


def names_stored_provider_state(call_kwargs: Mapping[str, Any]) -> str | None:
    """These ids are minted by the provider on the account that served the call, not on an Otari
    tenant.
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
    """The deployment's account is shared by all organizations, so a caller-picked provider-side id
    would let one workspace reach another's state.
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
    """A replayed shell_call's container id is stripped; a code_interpreter_call's container_id
    stays because the provider's schema requires it.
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
    return item.get("type") == "shell_call" and "environment" in item


def _without_unused_reasoning(attempt: Attempt, call_kwargs: dict[str, Any]) -> dict[str, Any]:
    """A model models.dev does not describe is sent the fields as asked; the model is looked up
    under the provider it is dispatched to.
    """
    include = call_kwargs.get("include")
    kept_include = [item for item in include if item != ENCRYPTED_REASONING] if isinstance(include, list) else include
    output_format = call_kwargs.get("output_format")
    kept_output_format = (
        {key: value for key, value in output_format.items() if key != "effort"}
        if isinstance(output_format, dict)
        else output_format
    )
    if (
        kept_include == include
        and kept_output_format == output_format
        and all(call_kwargs.get(field) is None for field in REASONING_FIELDS)
    ):
        return call_kwargs
    entry = metadata_entry(
        _facade_attr("cached_models_dev_catalog", cached_models_dev_catalog, _orig_cached_models_dev_catalog)(),
        attempt.provider.value,
        attempt.model,
    )
    if entry is None or entry.reasoning:
        return call_kwargs
    logger.debug(
        "Dropped the reasoning hint for a model that does not reason instance=%s model=%s",
        attempt.instance,
        attempt.model,
    )
    sent = {
        key: value for key, value in call_kwargs.items() if key not in (*REASONING_FIELDS, "include", "output_format")
    }
    if kept_include:
        sent["include"] = kept_include
    if kept_output_format:
        sent["output_format"] = kept_output_format
    return sent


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


def _routing_plan_record(
    plan: CompiledPlan | None, attempt: Attempt | None = None, prices: RequestPrices | None = None
) -> dict[str, Any] | None:
    """The reasons are not reconstructable from the policy afterward: they depend on the caller's
    allow-list, its country and what its providers resolve to.
    """
    if plan is None:
        return None
    ordering = plan.router_ordering
    # An empty ordering is a decline, and its rationale is the only record of why
    # the policy's default target served instead.
    declined = ordering.rationale if ordering is not None and not ordering.selectors else None
    ranking = plan.ranking
    if ranking is not None and (attempt is None or attempt.selector == ranking.first_choice):
        ranking = None
    if not plan.dropped and declined is None and ranking is None:
        return None
    record = RoutingPlanRecord(
        declined=declined,
        dropped=[
            DroppedCandidateRecord(selector=item.selector, reason=item.reason, detail=item.detail)
            for item in plan.dropped
        ],
    )
    if ranking is not None:
        # An attempt priced after admission, to settle or to fail over, fills a rate the ranking lacked.
        if prices is not None:
            known = prices.known_rates(plan.rated_candidates)
            ranking = replace(ranking, rates={**known, **{k: v for k, v in ranking.rates.items() if v is not None}})
        record.first_choice = ranking.first_choice
        record.first_choice_rates = _rates_record(ranking.rates.get(ranking.first_choice))
        record.same_model = ranking.same_model
        record.pinned = ranking.pinned
        record.attempts = [
            PlanAttemptRecord(
                selector=attempt.selector,
                reason=ranking.reasons.get(attempt.selector),
                rates=_rates_record(ranking.rates.get(attempt.selector)),
            )
            for attempt in plan.attempts
        ]
    return record.model_dump(exclude_none=True)


def _rates_record(rates: OfferingRates | None) -> OfferingRatesRecord | None:
    if rates is None:
        return None
    return OfferingRatesRecord(
        input_per_million=float(rates.input_per_million),
        output_per_million=float(rates.output_per_million),
        cache_read_per_million=as_float(rates.cache_read_per_million),
        cache_write_per_million=as_float(rates.cache_write_per_million),
    )


def _attribution_for(ctx: RequestContext, attempt: Attempt, *, absorbed: bool = False) -> RoutingAttribution | None:
    if ctx.plan is None or ctx.request_group_id is None:
        return None
    return RoutingAttribution(
        policy_name=ctx.plan.policy_name,
        selection_reason=attempt.selection_reason,
        position=attempt.position,
        attempt_count=len(ctx.plan.attempts),
        request_group_id=ctx.request_group_id,
        absorbed=absorbed,
        routing_plan=_routing_plan_record(ctx.plan, attempt, ctx.prices),
    )


def _failure_attribution(ctx: RequestContext, stopped_on: Attempt | None = None) -> RoutingAttribution | None:
    """Defaulting to the end of the plan would blame a provider never called, in a row that feeds
    the by-provider breakdown and the error taxonomy.
    """
    if ctx.plan is None:
        return None
    return _attribution_for(ctx, stopped_on or ctx.plan.attempts[-1])


SKIPPED_ATTEMPT_PREFIX = "Skipped: "


_T = TypeVar("_T")


def _facade_attr(name: str, local_val: _T, original_val: _T) -> _T:
    facade = sys.modules.get("gateway.api.routes._pipeline")
    if facade is not None:
        facade_val = getattr(facade, name, local_val)
        if facade_val is not original_val:
            return facade_val
    return local_val


def _terms_of(ctx: RequestContext) -> Sponsorship | None:
    return ctx.sponsorship


def _caller_workspace_id(api_key: APIKey | None, session_principal: SessionPrincipal | None) -> uuid.UUID | None:
    """A member's file uploaded through a key in another of their workspaces must not resolve for a
    Playground request.
    """
    if api_key is not None:
        return api_key.workspace_id
    if session_principal is not None:
        return session_principal.workspace_id
    return None


_orig_SandboxBackend = SandboxBackend

_orig__unpriced_warned_at = _unpriced_warned_at

_orig_build_web_search_backends = build_web_search_backends

_orig_cached_models_dev_catalog = cached_models_dev_catalog
