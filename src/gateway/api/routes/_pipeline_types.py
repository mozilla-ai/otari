"""Shared types, metrics, and small helpers for the request pipeline."""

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
from dataclasses import dataclass, field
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
from gateway.schemas.usage_and_telemetry import DroppedCandidateRecord, RoutingPlanRecord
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
    AdmittedWebTools,
    Dialect,
    McpSignInNeeded,
    ToolUseBudget,
    WebFetchBackend,
    WebSearchBackend,
    WebToolCallCap,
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
        sponsorship_declined: SponsorshipDecline | None = None,
    ) -> None:
        self.config = config
        # The model name as the caller sent it, before an alias or a policy resolved it.
        self.requested_model = requested_model
        # The terms the billing port offered and the request was rebound onto, with the model forced
        # in place of ``requested_model``; ``None`` for every request served as the caller sent it.
        self.sponsorship = sponsorship
        # The rule that kept the request off the terms a port might have offered, which a refusal for funds names.
        self.sponsorship_declined = sponsorship_declined
        # What the port said about it, asked once however many candidates are refused: ``(asked, note)``.
        self.sponsorship_note: tuple[bool, str | None] = (False, None)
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
    """Whether the request took the claim on its sponsored terms and still holds it."""
    return _terms_of(ctx) is not None and ctx.sponsorship_claimed and not ctx.sponsorship_released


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


def hosted_model_not_offered_detail(selector: str) -> str:
    """Why a model a hosted provider serves the organization, with the model not switched on, is refused."""
    return f"Model '{selector}' is not offered on this deployment."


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


def spend_ceiling_refusal(exc: SpendCeilingExceededError) -> HTTPException:
    """Render a spend ceiling's refusal as the 403 a reservation it refuses answers with."""
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=str(exc),
        headers=error_headers(BUDGET_EXCEEDED, budget_scope=exc.scope_type, retry_after=exc.retry_after),
    )


BUDGETS_UNAVAILABLE_DETAIL = "Budgets could not be checked for a fallback, so it was not sent."


def budget_exhausted_mid_failover_detail() -> str:
    """Detail for a fallover the caller's remaining budget cannot cover."""
    return (
        "Budget exhausted while failing over. The next candidate prices higher than the one that "
        "failed, and reserving the difference would exceed the remaining budget, so the chain was "
        "stopped rather than allowed to overshoot. Raise the budget, or order the policy so no "
        "on_failure entry prices above its selected candidate."
    )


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
        return _facade_attr("SandboxBackend", SandboxBackend, _orig_SandboxBackend)(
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
        """Whether the request declares anything the gateway or the provider would run for it.

        A function the caller runs itself is not one: the model only names it, and the caller's own
        code answers.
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


UNPRICED_WARNING_INTERVAL_S = 3600.0


_UNPRICED_WARNING_MAX_MODELS = 1024


_unpriced_warned_at: dict[str, float] = {}


def _evict_unpriced_warnings(now: float) -> None:
    """Make room in the full throttle map, keeping every live suppression it can."""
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
    """Warn that ``model_ref`` settled with no price, at most once per interval per model.

    ``unit`` names the rate it does have, where that rate is in a unit no
    completion meter reads yet.
    """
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


SKIPPED_ATTEMPT_PREFIX = "Skipped: "


_T = TypeVar("_T")


def _facade_attr(name: str, local_val: _T, original_val: _T) -> _T:
    """Resolve ``name`` through ``gateway.api.routes._pipeline`` when monkeypatched there."""
    facade = sys.modules.get("gateway.api.routes._pipeline")
    if facade is not None:
        facade_val = getattr(facade, name, local_val)
        if facade_val is not original_val:
            return facade_val
    return local_val


def _terms_of(ctx: RequestContext) -> Sponsorship | None:
    """The sponsored terms the request was offered, if any."""
    return ctx.sponsorship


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


_orig_SandboxBackend = SandboxBackend

_orig__unpriced_warned_at = _unpriced_warned_at

_orig_build_web_search_backends = build_web_search_backends

_orig_cached_models_dev_catalog = cached_models_dev_catalog
