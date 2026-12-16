"""Usage settlement, failure logging, streaming response, and non-stream execution."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Mapping,
)
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from typing import Any

from any_llm import LLMProvider
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    CompletionUsage,
)
from fastapi import HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    get_budget_service,
    get_request_prices,
)
from gateway.api.routes._attempt_metrics import record_attempt
from gateway.api.routes._attempts import (
    AdmitAttempt,
    CandidateCannotServe,
    DropAdmission,
    PrepareKwargs,
    walk_attempts,
)
from gateway.api.routes._guardrail_answers import finish_result
from gateway.api.routes._pipeline_admission import (
    _hand_back_sponsorship,
    _price_of_payer,
    _refuse_unpriced,
    _with_candidate_limits,
    move_reservation_for_attempt,
    top_up_reservation_for_attempt,
)
from gateway.api.routes._pipeline_tools import (
    _container_headers,
    _copy_provider_files,
    _copying_produced_files,
    _single_candidate_implementation,
    dispatch_non_stream,
    open_stream,
)
from gateway.api.routes._pipeline_types import (
    _P,
    SKIPPED_ATTEMPT_PREFIX,
    ChunkT,
    FormatAdapter,
    LoggedUsage,
    RequestContext,
    ResultT,
    RoutingAttribution,
    ToolContext,
    _attribution_for,
    _dispatch_ms,
    _elapsed_ms,
    _end_user_headers,
    _facade_attr,
    _failure_attribution,
    _guardrail_headers,
    _mark_dispatched,
    _model_as_named,
    _on_dispatch,
    _row_status,
    _sandbox_error,
    _served_by_headers,
    _ttft_ms,
    _warn_unpriced_model,
    _without_unused_reasoning,
    answered_rounds_usage,
    domain_error,
    record_cost,
    record_inline_cost_settlement,
    record_tokens,
    refuse_provider_state_on_deployment_credential,
    request_started,
    rounds_usage,
    service_tier_on,
    with_provider_failure,
)
from gateway.api.routes._unavailable_files import UnavailableFiles, eligible_for_file_header
from gateway.core.config import (
    REQUEST_ID_HEADER,
    GatewayConfig,
)
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import (
    ErrorKind,
    error_code_of,
)
from gateway.core.metered_pricing import (
    ChargeLine,
    billable_usage_of,
    priced_per_request,
    quantize_cost,
)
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
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.log_config import logger
from gateway.model_labeling import relabel_model
from gateway.models.money import to_usd
from gateway.models.pricing import REPORTED_SOURCE, SettledSource
from gateway.models.usage import StreamCutBy, UsageLog
from gateway.ports.billing_port import (
    NO_TOOLS,
    ToolUse,
)
from gateway.rate_limit import (
    RateLimitGrant,
    RateLimitInfo,
    check_rate_limit,
    rate_limit_headers,
)
from gateway.schemas.inference import SettledCost
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE
from gateway.services.budgets import (
    EstimateInputs,
    MissingUsageSettlement,
    ReservationHandle,
    reconcile_reservation,
    refund_reservation,
    settle_abandoned_stream,
    settle_cut_stream,
)
from gateway.services.catalog import metadata_entry
from gateway.services.files import SandboxFileBridge
from gateway.services.inference import (
    DeploymentCharge,
    UpstreamFailure,
    is_provider_credential_rejection,
    is_provider_cut,
    is_upstream_stream_interrupted,
    upstream_exception_shape,
)
from gateway.services.log_writer import LogWriter
from gateway.services.mcp_loop import (
    LoopRounds,
    MaxToolIterationsExceeded,
)
from gateway.services.model_catalog_service import cached_models_dev_catalog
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
    RequestPrices,
    ResolvedPricing,
    is_estimated_rate,
    price_tool_calls,
    pricing_provenance,
    resolve_model_pricing,
)
from gateway.services.provider_kwargs import (
    provider_key,
    require_declared_credential,
    with_failover_retries,
    with_request_fields,
)
from gateway.services.routing import (
    AutomaticObservation,
    AutomaticRouter,
)
from gateway.services.sandbox_backend import (
    SandboxNotReachableError,
    SandboxSessionGoneError,
)
from gateway.services.tool_usage import (
    MAX_TOOL_NAMES,
    OVERFLOW_TOOL_NAME,
    ToolUsageTally,
)
from gateway.services.traces import NativeToolCapture
from gateway.services.upstream_redaction import stored_error_message
from gateway.services.workspace_scope import (
    organization_for_workspace_id,
    workspace_for_key_id,
)
from gateway.streaming import (
    IncompleteStreamError,
    TerminalPrefix,
    cut_round_of,
    merge_stream_usage,
    streaming_generator,
    summed_stream_usage,
)
from gateway.types.attempt import Attempt
from gateway.types.provider_file import ProviderFile
from gateway.types.tool_charges import describe_rate_key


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
    request_prices = (
        prices
        if prices is not None
        else _facade_attr("get_request_prices", get_request_prices, _orig_get_request_prices)(db, organization_id)
    )
    return await _facade_attr("get_budget_service", get_budget_service, _orig_get_budget_service)(
        uow, db
    ).missing_usage_settlement(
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
    at_least: EstimateInputs | None = None,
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
        at_least: The size of a request whose hold, priced at the rate the row
            settles at, is the least the model is charged: a stream the client
            left before the provider's final usage (see
            :func:`settle_abandoned_stream`). What the usage reports is priced
            as usual and charged where it costs more.

    Returns:
        The computed cost for this request, or None when usage/pricing is absent,
        with the source of the model rate that priced it.

    """
    pricing_source: SettledSource | None = None
    usage_log = UsageLog(
        id=str(uuid.uuid4()),
        workspace_id=workspace_id
        if workspace_id is not None
        else await _facade_attr("workspace_for_key_id", workspace_for_key_id, _orig_workspace_for_key_id)(
            db, api_key_id
        ),
        api_key_id=api_key_id,
        user_id=user_id,
        timestamp=_facade_attr("datetime", datetime, _orig_datetime).now(UTC),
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
    if usage_data or owes_request or cost_override is not None or at_least is not None:
        # The organization comes off the key, via the workspace already resolved
        # for the row above, so a settled cost uses the same rate the admission
        # gate estimated against. Both lookups are memoized on immutable columns,
        # so this is dictionary reads rather than queries after the first request
        # on a key.
        if prices is not None:
            resolved = await prices.resolve(db, provider, model, deployment_paid=deployment_paid)
        else:
            resolved = await _facade_attr("resolve_model_pricing", resolve_model_pricing, _orig_resolve_model_pricing)(
                db,
                provider,
                model,
                as_of=usage_log.timestamp,
                organization_id=await _facade_attr(
                    "organization_for_workspace_id", organization_for_workspace_id, _orig_organization_for_workspace_id
                )(db, usage_log.workspace_id),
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

    # The hold is priced as admission priced it, beside the usage rather than folded into it, so a cost the
    # provider stated or a partial report is never priced as if it were the hold's tokens.
    if at_least is not None and resolved is not None and estimate_settles(resolved.pricing):
        floor = to_usd(at_least.estimate(resolved.pricing))
        if usage_log.cost is None or usage_log.cost < floor:
            usage_log.cost = floor
            usage_log.pricing_breakdown = None
            usage_log.pricing_source = None
            usage_log.pricing_reference = None
            usage_log.pricing_effective_at = None
            pricing_source = None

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
    tool_cost, paid_tools = await _facade_attr("_apply_tool_charges", _apply_tool_charges, _orig__apply_tool_charges)(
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
        _facade_attr("record_attempt", record_attempt, _orig_record_attempt)(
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
            workspace_id = await _facade_attr("workspace_for_key_id", workspace_for_key_id, _orig_workspace_for_key_id)(
                db, api_key_id
            )
        resolved = await _facade_attr("resolve_model_pricing", resolve_model_pricing, _orig_resolve_model_pricing)(
            db,
            provider,
            model,
            organization_id=await _facade_attr(
                "organization_for_workspace_id", organization_for_workspace_id, _orig_organization_for_workspace_id
            )(db, workspace_id),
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
        charges = await _facade_attr("price_tool_calls", price_tool_calls, _orig_price_tool_calls)(
            db,
            calls,
            as_of=usage_log.timestamp,
            organization_id=await _facade_attr(
                "organization_for_workspace_id", organization_for_workspace_id, _orig_organization_for_workspace_id
            )(db, usage_log.workspace_id),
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
            await _facade_attr("release_session", release_session, _orig_release_session)(ctx.db)
        return
    if billable:
        await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
            ctx.db, ctx.reservation, ctx.tool_charge, actual_tokens=ctx.tool_charge_tokens
        )
        return
    # The refund commits what is written before it, so the claim goes back with the hold.
    await _hand_back_sponsorship(ctx)
    await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(ctx.db, ctx.reservation)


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
        await _facade_attr("check_rate_limit", check_rate_limit, _orig_check_rate_limit)(raw_request, user_id)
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
        await _facade_attr("log_usage", log_usage, _orig_log_usage)(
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
        logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
                await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                    ctx.db, ctx.reservation, cost, actual_tokens=_settled_tokens(usage)
                )
            elif tokens := _settled_tokens(usage):
                # A free model's answered rounds still count against a token ceiling, as a stream's do.
                await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                    ctx.db, ctx.reservation, Decimal(0), actual_tokens=tokens
                )
            else:
                await _hand_back_sponsorship(ctx)
                await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(
                    ctx.db, ctx.reservation
                )
            settled = True
    finally:
        if not settled and ctx.reservation is not None:
            await _hand_back_sponsorship(ctx)
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(
                ctx.db, ctx.reservation
            )


async def _hand_back_unserved(ctx: RequestContext) -> None:
    """Give a sponsored claim back when a stream failed with nothing delivered or billed.

    With a reservation the refund that follows commits the release; without one this commits it.
    """
    await _hand_back_sponsorship(ctx)
    if ctx.reservation is None and ctx.sponsorship_claimed:
        await _facade_attr("release_session", release_session, _orig_release_session)(ctx.db)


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
        await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(ctx.db, ctx.reservation)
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
    await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
        ctx.db, ctx.reservation, logged.cost or Decimal(0), actual_tokens=settled_tokens
    )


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
    usage = _facade_attr("answered_rounds_usage", answered_rounds_usage, _orig_answered_rounds_usage)(adapter, exc)
    if logged or (usage is None and tool_tally.is_empty()):
        await _facade_attr("release_reservation", release_reservation, _orig_release_reservation)(ctx)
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


_RESPONSES_OUTPUT_DELTAS = (
    "output_text.delta",
    "function_call_arguments.delta",
    "custom_tool_call_input.delta",
    "reasoning_text.delta",
    "reasoning_summary_text.delta",
)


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
    client_left: asyncio.Event | None = None,
    on_unserved: Callable[[], Awaitable[None]] | None = None,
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
      rounds in ``loop_rounds`` among it. A model that may reason is read on
      first, for up to ``stream_abandoned_usage_wait_seconds``, for the usage
      the provider reports last.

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

    ``client_left`` is set when a stream its client left is read on for its usage.

    ``on_unserved`` runs when the provider fails before any output reached the client and nothing
    billable ran, so a claim the request held (a sponsored one) goes back with the reservation.
    It must be idempotent.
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
    # A provider bills reasoning it never streams, so a stream the client leaves on a model that may reason is read
    # on for its final usage, and settles at its hold without it. A model models.dev does not describe may reason.
    catalogued = metadata_entry(cached_models_dev_catalog(), provider_type or provider_key(provider), model)
    may_reason = catalogued is None or catalogued.reasoning
    # A gateway tool loop is not read on, which would run tools for a client that has gone; it settles at its hold.
    reads_on = may_reason and not tool_loop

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
        logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
            await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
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
        if await _facade_attr("bills_per_request", bills_per_request, _orig_bills_per_request)(
            db,
            provider=provider,
            model=model,
            api_key_id=api_key_id,
            workspace_id=workspace_id,
            prices=prices,
            deployment_paid=deployment_paid,
        ):
            logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
            await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                db, reservation, logged.cost or Decimal(0), actual_tokens=0
            )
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
            logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
                await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                    db, reservation, logged.cost
                )
            else:
                await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            return
        # 'estimate' and 'fail' both charge what the request is estimated to have
        # cost; 'fail' also records the request as errored. status_code stays NULL:
        # the stream itself completed (the caller got a 200), so no HTTP status
        # classifies this, and stamping one would fake a rejection that never
        # happened. A non-streamed answer without usage settles the same way, from
        # the same helper (``missing_usage_settlement``).
        try:
            logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            raise
        # The row cost the model's estimate plus any tool cost record_usage adds on
        # top, and reconcile is the only writer of spend: settle the row's whole cost,
        # or the tool calls it records never reach the budget. The token axis settles
        # at the estimate too, since the provider reported no count and zero is
        # certainly not what this used.
        await _charge(logged, expects_cost=False)
        await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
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
        answered = _facade_attr("answered_rounds_usage", answered_rounds_usage, _orig_answered_rounds_usage)(
            adapter, exc
        )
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
        logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
                await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                    db, reservation, logged.cost or Decimal(0), actual_tokens=failed_tokens
                )
            else:
                if first_chunk_at is None and on_unserved is not None:
                    await on_unserved()
                await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
        elif first_chunk_at is None and not (logged.cost or _settled_tokens(billed_usage)) and on_unserved is not None:
            await on_unserved()

    async def _on_incomplete() -> None:
        if automatic_observation is not None:
            automatic_observation.finish()
        # Client disconnected mid-stream: release the reservation.
        #
        # Tokens the provider already reported and tool work already done are still
        # owed. Without this, disconnecting after the searches have run is an
        # unlimited supply of unbilled, unrecorded searches, which is the abuse this
        # metering exists to close. A row is written only when there is something to
        # bill: reported usage, tool work, a per-request rate, or an estimate. For a
        # model that may reason (read on for its final usage, see reads_on) or a tool
        # loop, that estimate is the hold, under 'estimate' and 'fail'; otherwise it is
        # the request and the text streamed so far, under 'estimate'.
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
        held = (
            _with_candidate_limits(estimate_inputs, config, provider, model, organization_id, provider_type)
            if estimate_inputs is not None and (may_reason or tool_loop)
            else None
        )
        row = settle_abandoned_stream(
            policy=config.stream_missing_usage_policy,
            prompt_chars=prompt_chars,
            streamed_chars=streamed_chars,
            reported_usage=reported,
            usage_is_final=usage_is_final and answered is None,
            has_tool_work=tool_tally is not None and not tool_tally.is_empty(),
            per_request=await _facade_attr("bills_per_request", bills_per_request, _orig_bills_per_request)(
                db,
                provider=provider,
                model=model,
                api_key_id=api_key_id,
                workspace_id=workspace_id,
                prices=prices,
                deployment_paid=deployment_paid,
            ),
            may_owe_unstreamed=held is not None,
        )
        at_least = held if row is not None and row.at_hold else None
        abandoned_tokens = max(
            _settled_tokens(row.usage if row else None), at_least.estimated_tokens() if at_least is not None else 0
        )
        if rate_limit_grant is not None:
            await rate_limit_grant.settle(abandoned_tokens)
        if reservation is None:
            return
        if row is not None:
            logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
                at_least=at_least,
            )
            await _charge(logged, expects_cost=row.usage is not None or at_least is not None)
            if logged.cost or abandoned_tokens:
                await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                    db, reservation, logged.cost or Decimal(0), actual_tokens=abandoned_tokens
                )
                return
        await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)

    def _abandoned_wait_seconds() -> float:
        # Asked once, as the read on begins.
        if client_left is not None:
            client_left.set()
        # Bounded by the hold's own life as well, so the sweeper never reclaims a hold this is still settling.
        ttl = config.budget_reservation_ttl_sec
        hold_left = ttl - min(30.0, ttl / 4) - (time.monotonic() - started_at if started_at is not None else 0.0)
        return max(0.0, min(config.stream_abandoned_usage_wait_seconds, hold_left))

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

    body = _facade_attr("streaming_generator", streaming_generator, _orig_streaming_generator)(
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
        abandoned_wait_seconds=_abandoned_wait_seconds if reads_on else None,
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
        is_upstream_stream_interrupted(exc)
        or is_provider_credential_rejection(exc)
        or kind in {"timeout", "conn_err"}
        or code in (402, 429)
        or (code is not None and code >= 500)
    )


def _finish_failed(observation: AutomaticObservation, exc: BaseException) -> None:
    """Report a failed call to automatic routing, as an outage, a failed credential or a model not served."""
    observation.finish(
        unhealthy=_automatic_unhealthy(exc),
        account=_facade_attr("AutomaticRouter", AutomaticRouter, _orig_AutomaticRouter).is_account_failure(exc),
        missing=_facade_attr("AutomaticRouter", AutomaticRouter, _orig_AutomaticRouter).is_missing_model(exc),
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
            await _facade_attr(
                "move_reservation_for_attempt", move_reservation_for_attempt, _orig_move_reservation_for_attempt
            )(ctx, attempt)
            return await admit_model(attempt) if admit_model is not None else None
        except CandidateCannotServe:
            if ctx.plan is not None and ctx.plan.automatic is not None:
                ctx.plan.automatic.forget(attempt)
            raise

    return _admit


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
                    return await _facade_attr("open_stream", open_stream, _orig_open_stream)(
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
                chosen, stream = await _facade_attr("walk_attempts", walk_attempts, _orig_walk_attempts)(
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
            served_provider = _facade_attr(
                "_single_candidate_implementation",
                _single_candidate_implementation,
                _orig__single_candidate_implementation,
            )(ctx)
            _mark_dispatched(ctx, provider, model, deployment_paid=ctx.deployment_paid)
            # What the dispatch resolved to, which a hosted alternate region's instance name is not.
            streamed_provider_type = ctx.served_provider_type
            native_capture = NativeToolCapture.for_provider(provider_key(served_provider or provider), trace=ctx.trace)
            stream = await _facade_attr("open_stream", open_stream, _orig_open_stream)(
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
        logger.error("Sandbox unreachable for %s:%s: %s", provider, model, type(exc).__name__)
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
            usage=_facade_attr("answered_rounds_usage", answered_rounds_usage, _orig_answered_rounds_usage)(
                adapter, exc
            ),
            native_capture=native_capture,
        )
        # codeql[py/clear-text-logging-sensitive-data]
        _failure_log(failure)("Stream creation failed for %s:%s: %s", provider, model, exc)
        raise with_provider_failure(
            adapter.provider_error(exc, _model_as_named(provider, model, display_model)), exc, provider
        ) from exc

    files_bridge = tool_ctx.sandbox_files
    file_report = UnavailableFiles(adapter.name, files_bridge) if report_unavailable_files else None
    client_left: asyncio.Event | None = None
    if files_bridge is not None or file_report is not None:
        client_left = asyncio.Event()

        async def _copy(files: list[ProviderFile]) -> None:
            await _copy_provider_files(
                ctx, files_bridge, files, provider=served_provider, instance=provider, call_kwargs=served_kwargs
            )

        stream = _copying_produced_files(stream, adapter.name, _copy, files_bridge, file_report, client_left)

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
        client_left=client_left,
        on_unserved=partial(_hand_back_unserved, ctx),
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
    answered = _facade_attr("answered_rounds_usage", answered_rounds_usage, _orig_answered_rounds_usage)(
        adapter, exc.__cause__
    )
    # Rounds the locked candidate answered ran on its account, so they are funded as a served request is.
    funded = ctx.deployment_charge if answered is not None else None
    logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
        await _facade_attr("log_usage", log_usage, _orig_log_usage)(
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
                    result = await _facade_attr("dispatch_non_stream", dispatch_non_stream, _orig_dispatch_non_stream)(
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
                chosen, result = await _facade_attr("walk_attempts", walk_attempts, _orig_walk_attempts)(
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
            served_provider = _facade_attr(
                "_single_candidate_implementation",
                _single_candidate_implementation,
                _orig__single_candidate_implementation,
            )(ctx)
            _mark_dispatched(ctx, provider, model, deployment_paid=ctx.deployment_paid)
            native_capture = NativeToolCapture.for_provider(provider_key(served_provider or provider), trace=ctx.trace)
            result = await _facade_attr("dispatch_non_stream", dispatch_non_stream, _orig_dispatch_non_stream)(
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
        per_request = await _facade_attr("bills_per_request", bills_per_request, _orig_bills_per_request)(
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
            logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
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
            usage=_facade_attr("answered_rounds_usage", answered_rounds_usage, _orig_answered_rounds_usage)(adapter, e),
            native_capture=native_capture,
        )
        raise adapter.error(422, str(e), ErrorKind.INVALID_REQUEST) from e
    except SandboxNotReachableError as e:
        # Sandbox is gateway-side infra, not an LLM provider. Clearer detail
        # so operators don't chase a provider outage that's really the
        # sandbox container being down.
        logger.error("Sandbox unreachable for %s:%s: %s", provider, model, type(e).__name__)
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
        usage = _facade_attr("answered_rounds_usage", answered_rounds_usage, _orig_answered_rounds_usage)(adapter, e)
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


_orig__apply_tool_charges = _apply_tool_charges
_orig_answered_rounds_usage = answered_rounds_usage
_orig_dispatch_non_stream = dispatch_non_stream
_orig_open_stream = open_stream
_orig_log_gateway_rejection = log_gateway_rejection
_orig_log_usage = log_usage
_orig_release_reservation = release_reservation
_orig_throttle_early_rejection = throttle_early_rejection

_orig_AutomaticRouter = AutomaticRouter

_orig__single_candidate_implementation = _single_candidate_implementation

_orig_bills_per_request = bills_per_request

_orig_check_rate_limit = check_rate_limit

_orig_datetime = datetime

_orig_get_budget_service = get_budget_service

_orig_get_request_prices = get_request_prices

_orig_log_usage = log_usage

_orig_move_reservation_for_attempt = move_reservation_for_attempt

_orig_organization_for_workspace_id = organization_for_workspace_id

_orig_price_tool_calls = price_tool_calls

_orig_reconcile_reservation = reconcile_reservation

_orig_record_attempt = record_attempt

_orig_record_usage = record_usage

_orig_refund_reservation = refund_reservation

_orig_release_reservation = release_reservation

_orig_release_session = release_session

_orig_resolve_model_pricing = resolve_model_pricing

_orig_streaming_generator = streaming_generator

_orig_walk_attempts = walk_attempts

_orig_workspace_for_key_id = workspace_for_key_id
