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
from gateway.core.database import DATABASE_IO_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import (
    ErrorKind,
    error_code_of,
    error_reason_of,
)
from gateway.core.metered_pricing import (
    billable_usage_of,
    priced_per_request,
    quantize_cost,
)
from gateway.core.unit_of_work import UnitOfWork
from gateway.core.usage import (
    cache_tokens_in_prompt_of,
    cache_write_1h_tokens_of,
    cache_write_tokens_of,
    folded_completed_code_containers,
    provider_code_executions_of,
    provider_latency_ms_of,
    provider_reported_cost_of,
    provider_web_searches_of,
    reasoning_tokens_of,
    reported_cache_read_tokens_of,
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
    upstream_exception_shape,
)
from gateway.services.log_writer import LogWriter
from gateway.services.mcp_loop import (
    AnsweredRounds,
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
from gateway.services.tools import (
    provider_code_containers,
    provider_stream_code_containers,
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
from gateway.types.tool_charges import describe_rate_key, is_provider_code_execution_key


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
    """The amount is the request's own estimate, not its hold: a user with no per-user budget, an
    exempt key or no budget strategy holds nothing.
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
    error_reason: str | None = None,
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
    provider_code_sessions: int = 0,
    completed_code_sessions_only: bool = False,
) -> LoggedUsage:
    """Spend is written by the reservation reconcile path, not here; tool cost is a separate charge
    added after cost_override.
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
        error_reason=error_reason,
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
        usage_log.cache_read_tokens = reported_cache_read_tokens_of(usage_data)
        usage_log.cache_write_tokens = cache_write_tokens_of(usage_data)
        usage_log.cache_write_1h_tokens = cache_write_1h_tokens_of(usage_data)
        usage_log.reasoning_tokens = reasoning_tokens_of(usage_data)
        # Which convention the cache counts were reported under is recorded, not inferred from the
        # numbers later.
        usage_log.cache_tokens_in_prompt = cache_tokens_in_prompt_of(usage_data)
        usage_log.provider_latency_ms = provider_latency_ms_of(usage_data, provider_type or provider)

        record_tokens(
            str(provider or ""),
            model,
            usage_data.prompt_tokens,
            usage_data.completion_tokens,
        )

    # A per-request model owes its flat rate for a successful call or an abandoned stream even
    # without usage; a failed call owes nothing.
    succeeded = (error is None or answered) and not incomplete
    owes_request = succeeded or stream_cut_by == "client"
    resolved: ResolvedPricing | None = None
    # The tier the provider served at: its usage's, else its result's or a streamed chunk's, never the one asked for.
    served_tier = service_tier_of(usage_data) if usage_data else None
    if served_tier is None and isinstance(response, ChatCompletion):
        served_tier = response.service_tier
    if served_tier is None:
        served_tier = result_tier
    served_region = usage_data.inference_geo if usage_data else None
    facts = replace(
        request_facts,
        service_tier=served_tier,
        region=served_region,
        at=request_facts.at or request_started(usage_log),
    )
    if usage_data or owes_request or cost_override is not None or at_least is not None:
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
        priced = None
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
            cost, meters, breakdown, usage_log.token_rates = priced
            pricing_source = resolved.source
            usage_log.cost = cost
            usage_log.billing_meters = meters
            usage_log.pricing_breakdown = breakdown
            usage_log.pricing_source, usage_log.pricing_reference, usage_log.pricing_effective_at = pricing_provenance(
                resolved
            )

    # No rate entry produced a fixed override amount, so the row names none; a rate no completion
    # meter reads held nothing, so the row keeps no cost.
    if cost_override is not None and estimate_settles(resolved.pricing if resolved is not None else None):
        usage_log.token_rates = None
        usage_log.cost = to_usd(cost_override)
        usage_log.pricing_source = None
        usage_log.pricing_reference = None
        usage_log.pricing_effective_at = None

    # The hold is priced beside the usage, so a provider-stated cost or partial report is never
    # priced as if it were the hold's tokens.
    if at_least is not None and resolved is not None and estimate_settles(resolved.pricing):
        floor = to_usd(at_least.estimate(resolved.pricing))
        if usage_log.cost is None or usage_log.cost < floor:
            usage_log.token_rates = None
            usage_log.cost = floor
            usage_log.pricing_breakdown = None
            usage_log.pricing_source = None
            usage_log.pricing_reference = None
            usage_log.pricing_effective_at = None
            pricing_source = None

    provider_searches = provider_web_searches_of(usage_data) if usage_data else 0
    # An interrupted Responses stream counts only completed code calls, while the usage folded from
    # earlier tool-loop rounds still counts every container, failed ones included.
    if not completed_code_sessions_only:
        provider_code_sessions = max(
            provider_code_executions_of(usage_data) if usage_data else 0,
            provider_code_sessions,
        )
    if (provider_searches or provider_code_sessions) and provider:
        # On a copy, so a settlement retried after a failure does not count the provider's work twice.
        tool_tally = tool_tally.copy() if tool_tally is not None else ToolUsageTally()
        tool_provider = provider_type or provider_key(provider)
        tool_tally.record_provider_searches(
            tool_provider,
            billed_provider_searches(model, provider_searches),
            deployment_paid=deployment_paid,
            per_request=bills_searches_per_request(model),
        )
        if not (tool_provider == "anthropic" and tool_tally.provider_code_execution_free):
            tool_tally.record_provider_code_executions(
                tool_provider, provider_code_sessions, deployment_paid=deployment_paid
            )

    # Tool calls are a separate charge, folded in after the token branch and after cost_override,
    # which replaces only the token cost.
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

    # Emitted once so the cost metric tracks the row's total, including tool charges on an unpriced
    # model; only a row with no cost is skipped.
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
    if logged.cost is None or logged.pricing_source is None:
        return None
    return SettledCost(
        cost_usd=f"{quantize_cost(logged.cost):.6f}",
        pricing_source=logged.pricing_source,
        tool_cost_usd=None if logged.tool_cost is None else f"{quantize_cost(logged.tool_cost):.6f}",
    )


def _attach_settled_cost(adapter: FormatAdapter[ResultT, Any], result: ResultT, logged: LoggedUsage) -> None:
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
    """Never raises: settlement must not turn an accounting problem into a failed response, and a
    failed pricing lookup still leaves the counts on the row.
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
    except DATABASE_IO_ERRORS as exc:
        logger.error(
            "Failed to price gateway tool calls; counts recorded without cost: %s", describe_database_error(exc)
        )
        commit_meters()
        return None, NO_TOOLS

    # The rate is stored per row so per-tool spend stays aggregatable in SQL and a historical row
    # keeps the rate it was billed at.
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
        # Unpriced by design: no list price fits a provider whose free allowance the response does not show.
        if is_provider_code_execution_key(unpriced.label):
            continue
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
    return max(int(usage.total_tokens or 0), 0) if usage is not None else 0


def _handle_counts_toward_budget(reservation: ReservationHandle | None) -> bool:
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
    """``expects_cost`` speaks for the model alone; one charge per settled request, as a tool loop's
    rounds settle as one row.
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
    """A refund releases the hold without recording spend, so when ctx.tool_charge is set the
    reservation is reconciled instead.
    """
    if ctx.reservation_released:
        return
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
    else:
        # The refund commits what is written before it, so the claim goes back with the hold.
        await _hand_back_sponsorship(ctx)
        try:
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(
                ctx.db, ctx.reservation
            )
        except BaseException:
            # A hold with no ledger row is not released again once a commit may have landed it.
            ctx.reservation_released = ctx.reservation.reservation_id is None and ctx.reservation.release_sent
            raise
    ctx.reservation_released = True


async def throttle_early_rejection(raw_request: Request, user_id: str) -> bool:
    """The mismatch gate fires before check_rate_limit, so logging it unconditionally would let a
    valid key append usage rows without being throttled.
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
    error_reason: str | None = None,
    key_without_user: bool = False,
) -> None:
    """counts_toward_budget stays True: the dashboard treats False rows as imported usage and offers
    them for bulk delete and set-price.
    """
    if user_id is None and not key_without_user:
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
            error_reason=error_reason,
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
        # CancelledError derives from BaseException, so a cancelled request still unwinds; the
        # traceback is the only evidence the writer is unhealthy.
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
    error_reason: str | None = None,
    native_capture: NativeToolCapture | None = None,
) -> None:
    """Tool cost is reconciled rather than refunded, since a refund releases the hold without
    writing spend.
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
            # The instance is a name the operator chose; tool prices and a stated cost key on the implementation.
            provider_type=(ctx.serving[3] if ctx.serving is not None else ctx.served_provider_type)
            or ctx.config.provider_instance_type(provider_key(provider)),
            endpoint=adapter.endpoint,
            user_id=ctx.user_id,
            usage_override=usage,
            native_capture=native_capture,
            error=error,
            status_code=status_code,
            error_code=error_code,
            error_reason=error_reason,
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
    """The charge is keyed on ``key``, so settling again after a commit that raised charges the
    answer once.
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
        # The serving model's own size, not the hold, which a fallover's top-ups grew past and which
        # is nothing on a scoped-only per-user leg.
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
    try:
        await ctx.db.rollback()
    except DATABASE_IO_ERRORS as exc:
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
    """A gateway refusal or an unreachable sandbox can end a tool loop after the provider answered
    rounds, which the provider and tools' accounts billed.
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
        error_reason=error_reason_of(exc.headers) if isinstance(exc, HTTPException) else None,
        native_capture=native_capture,
    )


_RESPONSES_OUTPUT_DELTAS = (
    "output_text.delta",
    "refusal.delta",
    "function_call_arguments.delta",
    "custom_tool_call_input.delta",
    "reasoning_text.delta",
    "reasoning_summary_text.delta",
)


_MESSAGES_DELTA_FIELDS = {"text_delta": "text", "input_json_delta": "partial_json", "thinking_delta": "thinking"}


def _streamed_text_chars(chunk: Any) -> int:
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
    """Chat usage is final on an empty-choices chunk or one finishing a choice, Messages on
    message_delta, Responses on the event ending the response.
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
    """A stream failing or abandoned after the provider reported usage still owes for it, and every
    row carries request_id as request_group_id.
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

    # Provider latency is keyed by implementation, not instance: a hosted region's name or an
    # organization key's slug is not the implementation.
    provider_type = provider_type or config.provider_instance_type(provider_key(provider))
    # A provider bills reasoning it never streams, so a stream the client leaves on a model that may
    # reason is read on for its final usage.
    catalogued = metadata_entry(cached_models_dev_catalog(), provider_type or provider_key(provider), model)
    may_reason = catalogued is None or catalogued.reasoning
    # A gateway tool loop is not read on, which would run tools for a client that has gone; it settles at its hold.
    reads_on = may_reason and not tool_loop

    first_chunk_at: float | None = None
    # The generator hands only a completed stream's usage to a callback, so usage reported before
    # the stream ended is kept here.
    reported_usage: CompletionUsage | None = None
    streamed_tier: str | None = None
    streamed_chars = 0
    streamed_containers: set[str] = set()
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
        streamed_containers.update(provider_stream_code_containers(chunk))
        chunk_usage = adapter.extract_stream_usage(chunk)
        if chunk_usage:
            reported_usage = chunk_usage if reported_usage is None else merge_stream_usage(reported_usage, chunk_usage)
            usage_is_final = usage_is_final or _is_final_usage(chunk)
        return chunk_usage

    def _round_code_containers(answered_rounds: AnsweredRounds | None, cut_round: Any = None) -> set[str]:
        # Rounds a tool loop answered before the stream ended never reach the client's stream.
        containers: set[str] = set()
        if answered_rounds is not None:
            if answered_rounds.result is not None:
                containers.update(provider_code_containers(answered_rounds.result, completed_only=True))
                containers.update(folded_completed_code_containers(getattr(answered_rounds.result, "usage", None)))
            for event in answered_rounds.events:
                containers.update(provider_stream_code_containers(event))
        if cut_round is not None:
            containers.update(provider_code_containers(cut_round, completed_only=True))
            containers.update(folded_completed_code_containers(getattr(cut_round, "usage", None)))
        return containers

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
        if reservation is None:
            return
        # A model priced per request is billed by the request, not by the usage it reports.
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
                provider_code_sessions=len(streamed_containers),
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
                provider_type=provider_type,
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
                provider_code_sessions=len(streamed_containers),
                native_capture=native_capture,
            )
            # Reconcile the whole row: the tool calls already held themselves, so settling the model
            # alone would leave their cost on the row and out of spend.
            if logged.cost:
                await _charge(logged, expects_cost=False)
                await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                    db, reservation, logged.cost
                )
            else:
                await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            return
        # status_code stays NULL: the stream completed with a 200, so stamping one would fake a
        # rejection that never happened.
        try:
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
                provider_code_sessions=len(streamed_containers),
                native_capture=native_capture,
            )
        except Exception:
            # The row resolves its rate before it is written, so a failed lookup leaves nothing to
            # settle and the hold would wait for the sweeper.
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            raise
        # reconcile is the only writer of spend, so settle the row's whole cost or the tool calls it
        # records never reach the budget.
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
        # A stream the provider cut after answering began owes for the output already sent, which
        # was never reported, so an estimate is billed.
        provider_cut = (
            first_chunk_at is not None and not isinstance(exc, _GATEWAY_SIDE_FAILURES) and is_provider_cut(exc)
        )
        # A tool loop's hidden rounds never reach the client's stream, so their usage rides on the
        # failure; the provider billed them all the same.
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
        # A refused answer the provider reported no usage for still owes for it, as it does unstreamed.
        missing_usage = (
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
            if isinstance(exc, AnswerRefused)
            and billed_usage is None
            and reservation is not None
            and uow is not None
            and not await _facade_attr("bills_per_request", bills_per_request, _orig_bills_per_request)(
                db,
                provider=provider,
                model=model,
                api_key_id=api_key_id,
                workspace_id=workspace_id,
                prices=prices,
                deployment_paid=deployment_paid,
            )
            else None
        )
        if rate_limit_grant is not None:
            await rate_limit_grant.settle(_settled_tokens(billed_usage))
        containers = streamed_containers | _round_code_containers(AnsweredRounds.of(exc), cut_round)
        failure = UpstreamFailure(exc)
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
            usage_override=billed_usage,
            cost_override=missing_usage.cost_override if missing_usage is not None else None,
            native_capture=native_capture,
            error=failure.logged_message,
            status_code=failure.logged_status,
            error_code=failure.error_code,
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
            provider_code_sessions=len(containers),
            # An output guardrail refuses an answer the provider completed, and nothing of it was
            # streamed, so its usage keeps the completed response's session count.
            completed_code_sessions_only=adapter.endpoint == "/v1/responses" and not isinstance(exc, AnswerRefused),
        )
        if reservation is not None:
            # A stream that died after reporting tokens or running searches still owes for them; a
            # refund would release the hold without recording spend.
            await _charge(logged, expects_cost=billed_usage is not None)
            # Tokens settle even at no cost, so a free model's tokens still reach the token ceiling.
            failed_tokens = (
                missing_usage.settled_tokens
                if missing_usage is not None and not missing_usage.allow_free
                else _settled_tokens(billed_usage)
            )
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
        # Disconnecting after searches ran would otherwise be an unlimited supply of unbilled
        # searches, so reported usage and tool work are still owed.
        answered_rounds = None if usage_is_final or loop_rounds is None else loop_rounds.answered()
        answered = rounds_usage(adapter, answered_rounds)
        containers = streamed_containers | _round_code_containers(answered_rounds)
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
            has_tool_work=(tool_tally is not None and not tool_tally.is_empty()) or bool(containers),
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
                provider_type=provider_type,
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
                provider_code_sessions=len(containers),
                completed_code_sessions_only=adapter.endpoint == "/v1/responses",
            )
            await _charge(logged, expects_cost=row.usage is not None or at_least is not None)
            if logged.cost or abandoned_tokens:
                await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
                    db, reservation, logged.cost or Decimal(0), actual_tokens=abandoned_tokens
                )
                return
        await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)

    def _abandoned_wait_seconds() -> float:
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

    # StreamingResponse builds its own response object, so headers must be passed in; the injected
    # Response object does not propagate to it.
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
    return logger.warning if failure.is_external else logger.error


async def _prepared(
    adapter: FormatAdapter[Any, Any], prepare_kwargs: PrepareKwargs | None, instance: str, call_kwargs: dict[str, Any]
) -> dict[str, Any]:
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
    observation.finish(
        unhealthy=_automatic_unhealthy(exc),
        account=_facade_attr("AutomaticRouter", AutomaticRouter, _orig_AutomaticRouter).is_account_failure(exc),
        missing=_facade_attr("AutomaticRouter", AutomaticRouter, _orig_AutomaticRouter).is_missing_model(exc),
    )


def _candidate_admission(ctx: RequestContext) -> AdmitAttempt:
    admit_model = _model_admission(ctx)

    async def _admit(attempt: Attempt) -> DropAdmission | None:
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
    """A mid-body failure cannot fall over because the client already received part of a response
    from another model.
    """
    served_tools = tool_ctx
    served_kwargs = call_kwargs
    # Provided by the caller only for a plan; the single-attempt path records the one it resolved
    # to, which a hosted alternate region's name is not.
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
                        position=attempt.position,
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
            sent = 1

            async def _absorbed(attempt: Attempt, exc: BaseException, _total: int) -> None:
                nonlocal sent
                sent += 1
                await _write_absorbed_row(
                    absorbed_rows, log_absorbed_attempt(ctx, adapter, attempt, exc, native_capture=native_capture)
                )

            async def _skipped(attempt: Attempt, refusal: HTTPException) -> None:
                await _write_absorbed_row(absorbed_rows, log_skipped_attempt(ctx, adapter, attempt, refusal))

            # The failure row names the provider that actually failed rather than the end of the
            # plan.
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
        # A lost sandbox leaves a walk before it can report which candidate it was on.
        sent_to, sent_model = ctx.serving[:2] if ctx.serving is not None else (provider, model)
        await _release_after_failure(
            ctx,
            adapter,
            sent_to,
            sent_model,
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
            error_code=failure.error_code,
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
    """An exhausted chain's HTTPException would otherwise take the already-mapped path and leave no
    usage row; this writes the row but does not refund.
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
    funded = ctx.deployment_charge if answered is not None else None
    logged = await _facade_attr("record_usage", record_usage, _orig_record_usage)(
        request_facts=ctx.price_facts,
        db=ctx.db,
        log_writer=ctx.log_writer,
        api_key_id=ctx.api_key_id,
        model=last.model,
        provider=last.instance,
        provider_type=last.provider.value,
        # A candidate refused before it was sent is not an attempt on its provider.
        upstream_attempt=ctx.serving is not None and ctx.serving[:2] == (last.instance, last.model),
        endpoint=adapter.endpoint,
        user_id=ctx.user_id,
        usage_override=answered,
        native_capture=native_capture,
        error=str(exc.detail),
        status_code=exc.status_code,
        error_code=error_code_of(exc.headers),
        error_reason=error_reason_of(exc.headers),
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
    """Written as status absorbed so it counts toward no error metric; gateway-run tool calls are
    billed once, on the row that settles the reservation.
    """
    ctx.unavailable_model_reporter.report(
        exc, instance=attempt.instance, model=attempt.model, uses_deployment_credential=attempt.deployment_paid
    )
    failure = UpstreamFailure(exc)
    await _log_absorbed_row(
        ctx,
        adapter,
        attempt,
        failure.logged_message,
        failure.logged_status,
        error_code=failure.error_code,
        native_capture=native_capture,
    )


async def log_skipped_attempt(
    ctx: RequestContext,
    adapter: FormatAdapter[Any, Any],
    attempt: Attempt,
    refusal: HTTPException,
) -> None:
    await _log_absorbed_row(
        ctx,
        adapter,
        attempt,
        f"{SKIPPED_ATTEMPT_PREFIX}{refusal.detail}",
        refusal.status_code,
        error_code=error_code_of(refusal.headers),
        error_reason=error_reason_of(refusal.headers),
        dispatched=False,
    )


_ABSORBED_ROW_WRITES: set[asyncio.Task[None]] = set()


async def _absorbed_rows_written(pending: list[asyncio.Task[None]]) -> None:
    """Wait for a walk's absorbed rows; ``asyncio.wait`` leaves them running if this wait is cancelled."""
    if pending:
        await asyncio.wait(pending)


async def _write_absorbed_row(pending: list[asyncio.Task[None]], write: Coroutine[Any, Any, None]) -> None:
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
    error_code: str | None = None,
    error_reason: str | None = None,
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
            error_code=error_code,
            error_reason=error_reason,
            native_capture=native_capture,
            latency_ms=_elapsed_ms(ctx.started_at),
            dispatch_ms=_dispatch_ms(ctx) if dispatched else None,
            counts_toward_budget=False,
            upstream_attempt=dispatched,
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
    """Settlement is the only place a reservation is reconciled or refunded, and every failure path
    refunds it before the error is mapped.
    """
    served_tools = tool_ctx
    served_kwargs = call_kwargs
    # Set once a plan's failure row has billed what its loop ran, so the release below does not bill it again.
    exhausted_logged = False
    # A failure between the answer and its settlement commit still owes for the answer; one after it
    # owes nothing more.
    served_usage: CompletionUsage | None = None
    settled = False
    # Keys the answer's charge, so a settlement retried after a commit that raised charges it once.
    answer_key = str(uuid.uuid4())
    # The answer's row, once the writer has it: a failed settlement then charges it rather than writing another.
    published: LoggedUsage | None = None
    missing_usage: MissingUsageSettlement | None = None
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
                        position=attempt.position,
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
            sent = 1

            async def _absorbed(attempt: Attempt, exc: BaseException, _total: int) -> None:
                nonlocal sent
                sent += 1
                await _write_absorbed_row(
                    absorbed_rows, log_absorbed_attempt(ctx, adapter, attempt, exc, native_capture=native_capture)
                )

            async def _skipped(attempt: Attempt, refusal: HTTPException) -> None:
                await _write_absorbed_row(absorbed_rows, log_skipped_attempt(ctx, adapter, attempt, refusal))

            # The failure row names the provider that actually failed rather than the end of the
            # plan.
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
        # Before the row is written, so an answer a guardrail refuses is recorded as refused and
        # still billed.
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
        # A guardrail-refused answer returned without usage still owes for it; None where the row
        # keeps what it has.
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
        # A gateway-owned cap, not a provider failure; 422 lets callers tell a runaway tool loop
        # from an outage.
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
        # The sandbox is gateway-side infrastructure, so operators do not chase a provider outage
        # when the sandbox container is down.
        logger.error("Sandbox unreachable for %s:%s: %s", provider, model, type(e).__name__)
        refusal = _sandbox_error(adapter, e, tool_ctx=served_tools)
        # A lost sandbox leaves a walk before it can report which candidate it was on.
        sent_to, sent_model = ctx.serving[:2] if ctx.serving is not None else (provider, model)
        await _release_after_failure(
            ctx,
            adapter,
            sent_to,
            sent_model,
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
            await _settle_answer(
                ctx, provider, model, published, served_usage, key=answer_key, missing_usage=missing_usage
            )
        else:
            await _log_failure_and_refund(
                ctx,
                adapter,
                provider,
                model,
                failure.logged_message,
                failure.logged_status,
                attribution=_failure_attribution(ctx),
                error_code=failure.error_code,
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
