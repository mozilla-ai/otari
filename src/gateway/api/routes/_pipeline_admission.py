from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import (
    Awaitable,
    Callable,
)
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from typing import Any, Literal

from any_llm import LLMProvider
from any_llm.exceptions import (
    AnyLLMError,
    MissingApiKeyError,
)
from any_llm.types.completion import (
    CompletionUsage,
)
from fastapi import HTTPException, Request, Response, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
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
from gateway.api.routes._attempts import (
    CandidateCannotServe,
)
from gateway.api.routes._helpers import (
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
from gateway.api.routes._pipeline_types import (
    API_KEY_NO_USER_DETAIL,
    API_KEY_VALIDATION_FAILED_DETAIL,
    BUDGETS_UNAVAILABLE_DETAIL,
    HOSTED_CREDENTIAL_UNUSABLE_DETAIL,
    DeclaredTools,
    FormatAdapter,
    RequestContext,
    _caller_workspace_id,
    _country_refusal,
    _end_user,
    _facade_attr,
    _session_anchor,
    _terms_of,
    budget_exhausted_mid_failover_detail,
    domain_error,
    hosted_model_not_offered_detail,
    spend_ceiling_refusal,
)
from gateway.api.routes._sponsorship import (
    SponsorshipDecline,
    offered_terms,
    output_tokens_held,
    worst_case_total,
)
from gateway.api.trace_capture import begin_request_trace
from gateway.core.config import (
    END_USER_BUDGET_HEADER,
    GatewayConfig,
)
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import (
    BUDGET_EXCEEDED,
    INSUFFICIENT_FUNDS,
    PRICING_REQUIRED,
    PROVIDER_FILTERED,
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
    error_reason_of,
)
from gateway.core.run_to_completion import run_to_completion
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.budget_exceptions import (
    EndUserBudgetWithoutEndUserError,
    ProviderSpendCeilingExceededError,
    SpendCeilingExceededError,
)
from gateway.inflight import on_request_finished, track_request
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.pricing import ModelPricing
from gateway.models.tools import (
    ResolvedCodeExecutionPolicy,
)
from gateway.ports.billing_port import (
    FUNDS_CHECK_UNAVAILABLE_DETAIL,
    BillingPort,
    InsufficientFundsError,
    InvocationFacts,
)
from gateway.ports.model_provider_port import HostedAccessDeniedError, ModelProviderPort
from gateway.rate_limit import (
    BudgetMinuteLimits,
    RateLimitGrant,
    RateLimitInfo,
    admit_rate_limit_rules,
    check_rate_limit,
    open_rate_limit_grant,
)
from gateway.services.api_keys import names_end_user, resolve_user_id, scope_refusal_row_due
from gateway.services.budgets import (
    ZERO,
    BudgetScopeRequest,
    EstimateInputs,
    KeyRefusalHint,
    PricingLookup,
    ReservationHandle,
    end_user_fields,
    estimate_cost,
    estimate_tokens,
    get_budget_state,
    hold_tool_call,
    increase_reservation,
    prepare_direct_spend_handle,
    reconcile_reservation,
    refund_reservation,
    reserve_budget,
    user_subject,
)
from gateway.services.catalog import ModelLimits, not_chat_detail, organization_offerings
from gateway.services.inference import (
    BlockedCaller,
    Claimed,
    DeploymentCharge,
    InvalidKey,
    KeyReused,
    Replay,
    StillInFlight,
    UnknownCaller,
    actor_user_id_for,
    admit_deployment_paid,
    billed_model,
    describe_port_error,
    organization_slot_key,
)
from gateway.services.log_writer import LogWriter, RequestOrigin, note_request_origin
from gateway.services.model_access import (
    key_model_refusal,
    misspelled_model_refusal,
    model_not_allowed_detail,
    organization_key_refusal,
    owned_endpoint_refusal,
    provider_filtered_detail,
    resolve_request_allowlist,
    unresolved_model_refusal,
)
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.policy_store import resolve_effective_policy
from gateway.services.pricing import (
    NO_FACTS,
    PriceFacts,
)
from gateway.services.pricing_service import (
    RequestPrices,
    find_model_pricing,
    is_free_pricing,
    no_pricing_error_detail,
    price_tool_calls,
    pricing_required_but_missing,
)
from gateway.services.provider_kwargs import (
    MissingCredential,
    ResolvedProvider,
    hosted_lookup,
    require_declared_credential,
    resolve_provider_selector,
    tinfoil_relay_only_detail,
)
from gateway.services.providers import (
    CountryGate,
    CountryNotServedError,
    HostedRegionIndex,
    TinfoilOutsideRelayError,
    UnknownHostedUpstreamError,
    WorkspaceProviderFilteredError,
    dispatch_on_hosted_credential,
    ensure_hosted_country,
    ensure_provider_country,
    hosted_credential_for,
    hosted_models_for,
    load_request_provider_filter,
    serve_on_hosted_provider,
    unpriced_model_refusal,
)
from gateway.services.routing import (
    AutomaticRouter,
    BudgetState,
    CompiledPlan,
    NoEligibleCandidatesError,
    PlanRanking,
    RoutingSignal,
    backend_is_decisions,
    compile_catalog_plan,
    compile_policy,
    decide_ordering,
    needs_budget_state,
    preferred_region,
    selection_consults_router,
)
from gateway.services.tools import (
    BUILTIN_TOOLS,
    AdmittedFileSearch,
    FileSearchAdmission,
    WorkspaceCodeExecutionPolicies,
    declares_code_execution,
    declares_provider_mcp,
)
from gateway.services.traces import (
    ContextWeights,
    RequestClient,
    RequestTrace,
    SessionRef,
    TurnFacts,
    context_of,
    is_subagent,
    read_turn_content,
    resolve_session,
)
from gateway.services.workspace_scope import (
    organization_for_workspace_id,
    resolve_workspace_id,
)
from gateway.types.attempt import Attempt
from gateway.types.decision_charge import DecisionCharge
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import NormalizationTarget
from gateway.types.provider_account import ResolvedCredential
from gateway.types.session_principal import SessionPrincipal
from gateway.types.tool_charges import LabelCalls, RateKey


async def log_gateway_rejection(*args: Any, **kwargs: Any) -> None:
    from gateway.api.routes import _pipeline_settlement as _s

    fn = _facade_attr("log_gateway_rejection", _s.log_gateway_rejection, _s._orig_log_gateway_rejection)
    await fn(*args, **kwargs)


async def log_usage(*args: Any, **kwargs: Any) -> Any:
    from gateway.api.routes import _pipeline_settlement as _s

    fn = _facade_attr("log_usage", _s.log_usage, _s._orig_log_usage)
    return await fn(*args, **kwargs)


async def log_missing_scope_rejection(
    *,
    db: AsyncSession,
    log_writer: LogWriter,
    api_key_id: str | None,
    user_id: str | None,
    model: str,
    requested_model: str | None,
    provider: str | None,
    endpoint: str,
    missing: KeyScopeMissingError,
    started_at: float,
    request_id: str | None,
    tags: dict[str, str] | None,
) -> None:
    if not scope_refusal_row_due(api_key_id, missing.scope):
        return
    await log_gateway_rejection(
        db=db,
        log_writer=log_writer,
        api_key_id=api_key_id,
        user_id=user_id,
        model=model,
        requested_model=requested_model,
        provider=provider,
        endpoint=endpoint,
        detail=missing.message,
        status_code=missing.status_code,
        started_at=started_at,
        request_id=request_id,
        tags=tags,
        error_code=missing.error_code,
        key_without_user=True,
    )


async def release_reservation(*args: Any, **kwargs: Any) -> None:
    from gateway.api.routes import _pipeline_settlement as _s

    fn = _facade_attr("release_reservation", _s.release_reservation, _s._orig_release_reservation)
    await fn(*args, **kwargs)


async def throttle_early_rejection(*args: Any, **kwargs: Any) -> bool:
    from gateway.api.routes import _pipeline_settlement as _s

    fn = _facade_attr("throttle_early_rejection", _s.throttle_early_rejection, _s._orig_throttle_early_rejection)
    return await fn(*args, **kwargs)


async def refuse_stored_state_on_hosted_credential(
    ctx: RequestContext, served: ResolvedProvider, *, adapter: FormatAdapter[Any, Any]
) -> None:
    refusal = ctx.stored_state_refusal
    if refusal is None or not served.deployment_paid or _walks_candidates(ctx):
        return
    await _record_refusal(
        ctx,
        served,
        adapter=adapter,
        detail=str(refusal.detail),
        status_code=refusal.status_code,
        error_code=error_code_of(refusal.headers),
        error_reason=error_reason_of(refusal.headers),
    )
    raise refusal


async def _hold_at_deployment_paid_rate(
    ctx: RequestContext, served: ResolvedProvider, *, adapter: FormatAdapter[Any, Any]
) -> None:
    """Settlement ignores an organization's own override for a deployment-paid request, and a zero
    one would take no hold and pass require_pricing.
    """
    try:
        await _facade_attr("_grow_reservation", _grow_reservation, _orig__grow_reservation)(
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
            error_code=error_code_of(exc.headers),
            error_reason=error_reason_of(exc.headers),
        )
        kind = (
            ErrorKind.INVALID_REQUEST
            if exc.status_code == status.HTTP_402_PAYMENT_REQUIRED
            else ErrorKind.from_status(exc.status_code)
        )
        headers = dict(exc.headers) if exc.headers is not None else None
        raise adapter.error(exc.status_code, detail, kind, headers=headers) from exc


def _walks_candidates(ctx: RequestContext) -> bool:
    return ctx.plan is not None and (len(ctx.plan.attempts) > 1 or ctx.plan.automatic is not None)


def _sponsored_charge(
    ctx: RequestContext, *, billing: BillingPort, organization_id: uuid.UUID, provider: LLMProvider, model: str
) -> DeploymentCharge:
    return DeploymentCharge(
        billing=billing,
        organization_id=organization_id,
        api_key_id=ctx.api_key_id,
        actor_user_id=actor_user_id_for(ctx.user_id),
        request_id=ctx.request_id,
        billed=billed_model(provider, model),
        sponsored=True,
    )


async def _explained_refusal(
    ctx: RequestContext, exc: InsufficientFundsError, *, billing: BillingPort
) -> InsufficientFundsError:
    declined = ctx.sponsorship_declined
    if declined is None or ctx.organization_id is None:
        return exc
    asked, note = ctx.sponsorship_note
    if not asked:
        note = await _port_note(ctx, billing, declined)
        ctx.sponsorship_note = (True, note)
        if note:
            logger.info(
                "A candidate was refused for funds on a request kept off sponsored terms by rule %s: "
                "organization=%s request_id=%s",
                declined.rule,
                ctx.organization_id,
                ctx.request_id,
            )
    return exc.with_note(note) if note else exc


async def _port_note(ctx: RequestContext, billing: BillingPort, declined: SponsorshipDecline) -> str | None:
    explain = getattr(billing, "explain_declined_sponsorship", None)
    if explain is None or ctx.organization_id is None:
        return None
    try:
        note: str | None = await explain(
            organization_id=ctx.organization_id, rule=declined.rule, reason=declined.reason
        )
    except Exception as failure:
        logger.error(
            "BillingPort failed to explain declined terms: organization=%s request_id=%s: %s",
            ctx.organization_id,
            ctx.request_id,
            describe_port_error(failure),
        )
        await _discard_failed_funding_check(ctx.db)
        return None
    return note


async def _admit_or_refuse(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    *,
    adapter: FormatAdapter[Any, Any],
    billing: BillingPort,
    defer_sponsorship_claim: bool = False,
) -> None:
    organization_id = ctx.organization_id
    terms = _terms_of(ctx)
    if terms is not None and organization_id is not None:
        if _walks_candidates(ctx):
            # A walk claims at the first candidate the deployment pays for, so a head it does not
            # pay for takes no claim.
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
        charge = await _facade_attr("admit_deployment_paid", admit_deployment_paid, _orig_admit_deployment_paid)(
            billing,
            deployment_paid=resolved.deployment_paid or terms is not None,
            organization_id=organization_id,
            billed=billed_model(resolved.provider, resolved.model) if resolved.deployment_paid else None,
            api_key_id=ctx.api_key_id,
            user_id=ctx.user_id,
            request_id=ctx.request_id,
        )
    except InsufficientFundsError as refusal:
        logger.info(
            "Deployment-paid request refused for insufficient funds: organization=%s request_id=%s",
            organization_id,
            ctx.request_id,
        )
        exc = await _explained_refusal(ctx, refusal, billing=billing)
        detail = exc.public_message
        await _record_refusal(
            ctx,
            resolved,
            adapter=adapter,
            detail=detail,
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            error_code=INSUFFICIENT_FUNDS,
            error_reason=exc.reason,
        )
        headers = exc.refusal_headers()
        raise adapter.error(402, detail, ErrorKind.INVALID_REQUEST, headers=headers) from refusal
    except Exception as exc:
        # A funding check reads a database or a service, and nothing above this catches what it
        # raises.
        logger.error(
            "BillingPort failed to admit a deployment-paid request: organization=%s request_id=%s: %s",
            organization_id,
            ctx.request_id,
            describe_port_error(exc),
        )
        await _discard_failed_funding_check(ctx.db)
        raise await _funding_unavailable(ctx, resolved, adapter=adapter) from exc
    # The commit also lands any credit admission granted, so a request whose admission did not
    # commit is not served on it.
    if charge is not None and not await _facade_attr("release_session", release_session, _orig_release_session)(ctx.db):
        logger.error(
            "Could not commit a deployment-paid admission: organization=%s request_id=%s",
            organization_id,
            ctx.request_id,
        )
        raise await _funding_unavailable(ctx, resolved, adapter=adapter)
    try:
        await _facade_attr("_hold_organization_slot", _hold_organization_slot, _orig__hold_organization_slot)(
            ctx, charge
        )
    except HTTPException as exc:
        detail = str(exc.detail)
        await _record_refusal(ctx, resolved, adapter=adapter, detail=detail, status_code=exc.status_code)
        raise adapter.error(exc.status_code, detail, ErrorKind.RATE_LIMIT, headers=dict(exc.headers or {})) from exc
    except asyncio.CancelledError:
        await release_reservation(ctx)
        raise
    ctx.deployment_charge = charge


async def _sponsored_worst_case(ctx: RequestContext, served: ResolvedProvider) -> Decimal | None:
    """Each candidate is priced under the name it is served under; a cost that cannot be bounded is
    not one to sponsor.
    """
    inputs = ctx.estimate_inputs
    if inputs is None:
        return None
    candidates = [(served.instance, served.model, served.provider.value)]
    port = ctx.model_provider
    if _walks_candidates(ctx) and ctx.plan is not None and port is not None:
        for attempt in ctx.plan.attempts:
            try:
                hosted = await _facade_attr(
                    "serve_on_hosted_provider", serve_on_hosted_provider, _orig_serve_on_hosted_provider
                )(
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
                continue
            if hosted is not None:
                candidates.append((hosted.instance, hosted.model, hosted.provider.value))
    prices = (
        ctx.prices
        if ctx.prices is not None
        else _facade_attr("get_request_prices", get_request_prices, _orig_get_request_prices)(
            ctx.db, ctx.organization_id
        )
    )
    costs: list[Decimal] = []
    for instance, model, provider_type in candidates:
        priced = await prices.resolve(ctx.db, instance, model, deployment_paid=True)
        if priced is None:
            return None
        sized = _with_candidate_limits(inputs, ctx.config, instance, model, ctx.organization_id, provider_type)
        costs.append(sized.estimate(priced.pricing))
    return worst_case_total(costs)


class _ClaimUnavailableError(Exception): ...


async def _consume_claim(ctx: RequestContext, served: ResolvedProvider, *, billing: BillingPort) -> None:
    """The commit is what consumes the claim, so a second request on the same claim finds it taken."""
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
    if not await _facade_attr("release_session", release_session, _orig_release_session)(ctx.db):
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
    try:
        await _consume_claim(ctx, served, billing=billing)
    except InsufficientFundsError as exc:
        logger.info(
            "Sponsored request refused, its claim unavailable: organization=%s request_id=%s",
            ctx.organization_id,
            ctx.request_id,
        )
        detail = exc.public_message
        await _record_refusal(
            ctx,
            served,
            adapter=adapter,
            detail=detail,
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            error_code=INSUFFICIENT_FUNDS,
            error_reason=exc.reason,
        )
        headers = exc.refusal_headers()
        raise adapter.error(402, detail, ErrorKind.INVALID_REQUEST, headers=headers) from exc
    except _ClaimUnavailableError as exc:
        raise await _funding_unavailable(ctx, served, adapter=adapter) from exc


async def claim_deferred_sponsorship(
    ctx: RequestContext, served: ResolvedProvider, *, adapter: FormatAdapter[Any, Any], billing: BillingPort
) -> None:
    if _terms_of(ctx) is None or ctx.sponsorship_claimed or _walks_candidates(ctx) or not served.deployment_paid:
        return
    await _take_sponsorship_claim(ctx, served, adapter=adapter, billing=billing)


async def _hand_back_sponsorship(ctx: RequestContext) -> None:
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


_ORGANIZATION_SLOT_WAIT_SEC = 10.0


_ORGANIZATION_SLOT_LEASE_SEC = 900.0


_ORGANIZATION_SLOT_RULE = "organization_concurrency"


async def _hold_organization_slot(ctx: RequestContext, charge: DeploymentCharge | None) -> None:
    """Taken after admission commits, so a call waiting for a slot holds no database connection."""
    if charge is None or charge.concurrency_limit is None or ctx.rate_limit_grant is None:
        return
    await ctx.rate_limit_grant.hold_slot(
        organization_slot_key(charge.organization_id),
        charge.concurrency_limit,
        wait_sec=_facade_attr(
            "_ORGANIZATION_SLOT_WAIT_SEC", _ORGANIZATION_SLOT_WAIT_SEC, _orig__ORGANIZATION_SLOT_WAIT_SEC
        ),
        lease_sec=_ORGANIZATION_SLOT_LEASE_SEC,
        rule=_ORGANIZATION_SLOT_RULE,
    )


async def _discard_failed_funding_check(db: AsyncSession) -> None:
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
    await _record_refusal(
        ctx,
        resolved,
        adapter=adapter,
        detail=FUNDS_CHECK_UNAVAILABLE_DETAIL,
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    )
    return adapter.error(503, FUNDS_CHECK_UNAVAILABLE_DETAIL, ErrorKind.API)


async def _record_refusal(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    *,
    adapter: FormatAdapter[Any, Any],
    detail: str,
    status_code: int,
    error_code: str | None = None,
    error_reason: str | None = None,
) -> None:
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
        error_reason=error_reason,
    )


async def _provider_not_configured(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    exc: MissingApiKeyError,
    *,
    adapter: FormatAdapter[Any, Any],
) -> HTTPException:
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
        error_code=missing.code,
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
    """An overlay returning an unpriced response_provider settles at cost=NULL and releases the
    whole hold, which looks like any unpriced model.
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
    return CandidateCannotServe(
        HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=exc.public_message,
            headers=exc.refusal_headers(),
        )
    )


def _funds_check_unavailable_candidate() -> CandidateCannotServe:
    return CandidateCannotServe(
        HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL)
    )


def _hosted_candidate(
    ctx: RequestContext, *, port: ModelProviderPort, billing: BillingPort
) -> Callable[[Attempt], Awaitable[Attempt]]:

    async def _credential(attempt: Attempt) -> Attempt:
        candidate = ResolvedProvider(
            instance=attempt.instance, provider=attempt.provider, model=attempt.model, kwargs=attempt.kwargs
        )
        try:
            served = await _facade_attr(
                "serve_on_hosted_provider", serve_on_hosted_provider, _orig_serve_on_hosted_provider
            )(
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
                _hosted_denial(exc, selector, through_alias=attempt.display_model is not None)
            ) from exc
        except CountryNotServedError as exc:
            selector = attempt.display_model or f"{attempt.instance}:{attempt.model}"
            raise CandidateCannotServe(country_not_supported(exc, selector)) from exc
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
        if served is not None and ctx.stored_state_refusal is not None:
            if ctx.plan is not None and ctx.plan.automatic is not None:
                ctx.plan.automatic.forget(attempt)
            raise CandidateCannotServe(ctx.stored_state_refusal)
        if served is None:
            if _terms_of(ctx) is not None and ctx.organization_id is not None:
                # Terms are served only on a credential the deployment pays for; a candidate on any other
                # would be served free, with no claim taken.
                raise _unfunded_candidate(InsufficientFundsError(Decimal(0)))
            ctx.deployment_charge = None
            return attempt
        hosted = replace(
            attempt, instance=served.instance, provider=served.provider, kwargs=served.kwargs, deployment_paid=True
        )
        if ctx.plan is not None and ctx.plan.automatic is not None:
            ctx.plan.automatic.dispatched_as(attempt, hosted)
        try:
            await _facade_attr("_grow_reservation", _grow_reservation, _orig__grow_reservation)(
                ctx,
                hosted.instance,
                hosted.model,
                deployment_paid=True,
                refused_detail=budget_exhausted_mid_failover_detail(),
                provider_type=hosted.provider.value,
            )
        except HTTPException as exc:
            if error_code_of(exc.headers) == PRICING_REQUIRED:
                raise CandidateCannotServe(exc) from exc
            raise
        if _terms_of(ctx) is not None and ctx.organization_id is not None:
            # The request's one claim is taken at the first candidate the deployment pays for; a
            # fallover is served on the same terms and claims nothing.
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
            charge = await _facade_attr("admit_deployment_paid", admit_deployment_paid, _orig_admit_deployment_paid)(
                billing,
                deployment_paid=True,
                organization_id=ctx.organization_id,
                billed=billed_model(hosted.provider, hosted.model),
                api_key_id=ctx.api_key_id,
                user_id=ctx.user_id,
                request_id=ctx.request_id,
            )
        except InsufficientFundsError as exc:
            raise _unfunded_candidate(await _explained_refusal(ctx, exc, billing=billing)) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a deployment-paid candidate: organization=%s request_id=%s: %s",
                ctx.organization_id,
                ctx.request_id,
                describe_port_error(exc),
            )
            await _discard_failed_funding_check(ctx.db)
            raise _funds_check_unavailable_candidate() from exc
        if charge is not None and not await _facade_attr("release_session", release_session, _orig_release_session)(
            ctx.db
        ):
            raise _funds_check_unavailable_candidate()
        try:
            await _facade_attr("_hold_organization_slot", _hold_organization_slot, _orig__hold_organization_slot)(
                ctx, charge
            )
        except HTTPException as exc:
            raise CandidateCannotServe(exc) from exc
        except asyncio.CancelledError:
            await release_reservation(ctx)
            raise
        ctx.deployment_charge = charge
        return hosted

    return _credential


def _hosted_denial(exc: HostedAccessDeniedError, selector: str, *, through_alias: bool) -> HTTPException:
    if isinstance(exc, WorkspaceProviderFilteredError):
        detail = provider_filtered_detail(selector, exc.refusal, through_alias=through_alias)
        return HTTPException(status.HTTP_403_FORBIDDEN, detail=detail, headers=error_headers(PROVIDER_FILTERED))
    return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=model_not_allowed_detail(selector))


async def _serve_from_hosted_credential(
    ctx: RequestContext,
    resolved: ResolvedProvider,
    model_selector: str,
    *,
    adapter: FormatAdapter[Any, Any],
    port: ModelProviderPort,
) -> ResolvedProvider:
    """BYO precedence is unchanged: the port is asked only when the org key, stored instance and
    config.yml entry all found nothing.
    """
    if ctx.plan is not None and (len(ctx.plan.attempts) > 1 or ctx.plan.automatic is not None):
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
            # The instance, not the implementation, is the name pricing, budgets and usage key on;
            # an alias resolves to its target's instance.
            provider=resolved.instance,
            model=resolved.model,
        )
        country_gate = ctx.country_gate
        if country_gate is not None and credential is not None:
            for candidate in credential.candidates():
                country_gate = await country_gate.for_list(candidate.supported_countries)
    except HostedAccessDeniedError as exc:
        # The adapter's own wording is internal, so the response carries the detail an organization-
        # scoped model restriction uses.
        logger.info(
            "Hosted inference refused for %s:%s workspace=%s: %s",
            resolved.instance,
            resolved.model,
            exc.workspace_id,
            exc,
        )
        # An alias is named as the caller wrote it, since keeping its target out of what a caller
        # sees is the point of one.
        denial = _hosted_denial(
            exc, resolved.alias or f"{resolved.instance}:{resolved.model}", through_alias=resolved.alias is not None
        )
        denied_detail = str(denial.detail)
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
            safety_identifier=ctx.upstream_user,
            error_code=error_code_of(denial.headers),
        )
        raise adapter.error(
            403, denied_detail, ErrorKind.PERMISSION, headers=dict(denial.headers) if denial.headers else None
        ) from exc
    except Exception as exc:
        # A timeout or database error in the hosted credential lookup is uncaught above and would
        # leave the reservation on users.reserved until reset.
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
            safety_identifier=ctx.upstream_user,
        )
        raise adapter.error(502, HOSTED_CREDENTIAL_UNUSABLE_DETAIL, ErrorKind.API) from exc

    if credential is None and not lookup.own_name_only:
        await _refuse_if_hosted_model_switched_off(ctx, resolved, adapter=adapter, port=port)
        await _refuse_if_model_unknown(ctx, resolved, model_selector, adapter=adapter)
    if credential is None or not lookup.accepts(credential.response_provider, resolved.instance):
        raise await _provider_not_configured(ctx, resolved, missing, adapter=adapter)
    try:
        credential = await ensure_hosted_country(country_gate, credential)
    except CountryNotServedError as exc:
        detail = exc.refusal_detail(resolved.alias or f"{resolved.instance}:{resolved.model}")
        await release_reservation(ctx)
        await log_gateway_rejection(
            error_code=exc.error_code,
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
        raise _country_refusal(adapter, detail, code=exc.error_code) from exc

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
            safety_identifier=ctx.upstream_user,
        )
        raise adapter.error(400, detail, ErrorKind.INVALID_REQUEST) from exc
    except UnknownHostedUpstreamError as exc:
        logger.error(
            "ModelProviderPort returned unknown response_provider %r for %s:%s",
            credential.response_provider,
            resolved.instance,
            resolved.model,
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
            safety_identifier=ctx.upstream_user,
        )
        raise adapter.error(502, HOSTED_CREDENTIAL_UNUSABLE_DETAIL, ErrorKind.API) from exc

    # Re-keying moves what settlement prices on, so an overlay owes a pricing row for every
    # response_provider or the request settles free.
    await _facade_attr(
        "_warn_if_hosted_upstream_is_unpriced",
        _warn_if_hosted_upstream_is_unpriced,
        _orig__warn_if_hosted_upstream_is_unpriced,
    )(ctx, resolved, credential.response_provider)

    return served


async def _bill_vision_side_call(
    *,
    db: AsyncSession,
    log_writer: LogWriter,
    config: GatewayConfig,
    api_key_id: str | None,
    user_id: str,
    workspace_id: uuid.UUID,
    endpoint: str,
    usage: CompletionUsage,
    counts_toward_budget: bool = True,
    request_id: str | None = None,
    tags: dict[str, str] | None = None,
    source_label: str | None = None,
    safety_identifier: str | None = None,
    started: datetime | None = None,
) -> None:
    """The describe model already ran, so its cost is not gated or refundable: a budget reject would
    lose it, and a main-request refund must not erase it.
    """
    model_selector = config.vision_describe_model
    if not model_selector:
        return
    try:
        resolved = _facade_attr(
            "resolve_provider_selector", resolve_provider_selector, _orig_resolve_provider_selector
        )(config, model_selector)
    except (ValueError, AnyLLMError):
        logger.warning("vision billing: cannot parse vision_describe_model %r", model_selector)
        return
    # latency_ms is left NULL: ``GET /usage/requests/{id}`` relies on it to tell this side-call row
    # from the one that settles the request.
    cost = await log_usage(
        db=db,
        log_writer=log_writer,
        api_key_id=api_key_id,
        model=resolved.model,
        provider=resolved.instance,
        provider_type=resolved.provider.value,
        endpoint=endpoint,
        user_id=user_id,
        workspace_id=workspace_id,
        usage_override=usage,
        counts_toward_budget=counts_toward_budget,
        request_id=request_id,
        tags=tags,
        source_label=source_label,
        safety_identifier=safety_identifier,
        request_facts=PriceFacts(at=started),
    )
    await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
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


async def _bill_router_decision(
    *,
    db: AsyncSession,
    log_writer: LogWriter,
    config: GatewayConfig,
    api_key_id: str | None,
    workspace_id: uuid.UUID,
    user_id: str,
    endpoint: str,
    charge: DecisionCharge,
    counts_toward_budget: bool,
    api_key: APIKey | None = None,
    request_id: str | None = None,
    tags: dict[str, str] | None = None,
    source_label: str | None = None,
    safety_identifier: str | None = None,
) -> None:
    """Meter and bill a routing policy's decision model call.

    The call already ran, so its cost is recorded as its own usage row and settled against
    ``users.spend`` and applicable scoped ceilings without a refundable hold. ``latency_ms`` is
    left NULL so ``GET /usage/requests/{id}`` distinguishes it from the main request row.
    """
    cost = await log_usage(
        db=db,
        log_writer=log_writer,
        api_key_id=api_key_id,
        workspace_id=workspace_id,
        model=charge.model,
        provider=charge.provider,
        endpoint=endpoint,
        user_id=user_id,
        usage_override=CompletionUsage(
            prompt_tokens=charge.input_tokens,
            completion_tokens=charge.output_tokens,
            total_tokens=charge.input_tokens + charge.output_tokens,
        ),
        cost_override=charge.cost,
        counts_toward_budget=counts_toward_budget,
        request_id=request_id,
        tags=tags,
        source_label=source_label,
        safety_identifier=safety_identifier,
    )
    handle = await prepare_direct_spend_handle(
        db,
        user_id,
        strategy=config.budget_strategy,
        counts_toward_budget=counts_toward_budget,
        scope=BudgetScopeRequest(api_key=api_key, provider_instance=charge.provider, workspace_id=workspace_id),
    )
    await _facade_attr("reconcile_reservation", reconcile_reservation, _orig_reconcile_reservation)(
        db,
        handle,
        cost or Decimal(0),
    )


_UNUSABLE_SESSION_ERRORS: tuple[type[BaseException], ...] = (*DATABASE_ERRORS, asyncio.CancelledError)


def _with_rates(plan: CompiledPlan, prices: RequestPrices) -> CompiledPlan:
    """Rates move, so the ones a request was routed at are kept on its plan."""
    ranking = plan.ranking or PlanRanking(first_choice=plan.head.selector, same_model=False)
    known = prices.known_rates(plan.rated_candidates)
    return replace(plan, ranking=replace(ranking, rates=known))


async def _first_priced_later_candidate(
    db: AsyncSession, prices: RequestPrices, plan: CompiledPlan | None, *, require_pricing: bool
) -> tuple[Attempt, ModelPricing] | None:
    """Who pays for a candidate is known only once the walk resolves its credential, so either an
    override's rate or the deployment's admits the plan.
    """
    later = plan.attempts[1:] if plan is not None else []
    await prices.prime([(attempt.instance, attempt.model) for attempt in later if not attempt.deployment_paid])
    for attempt in later:
        for deployment_paid in dict.fromkeys((attempt.deployment_paid, True)):
            resolved = await prices.resolve(db, attempt.instance, attempt.model, deployment_paid=deployment_paid)
            pricing = resolved.pricing if resolved is not None else None
            if pricing is not None and not _facade_attr(
                "pricing_required_but_missing", pricing_required_but_missing, _orig_pricing_required_but_missing
            )(pricing, require_pricing=require_pricing):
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
    held = _with_candidate_limits(
        estimate_inputs, config, attempt.instance, attempt.model, organization_id, attempt.provider.value
    )
    try:
        await _facade_attr("get_budget_service", get_budget_service, _orig_get_budget_service)(
            uow, db
        ).move_reservation(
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
    await _facade_attr("increase_reservation", increase_reservation, _orig_increase_reservation)(
        db,
        reservation,
        estimate=estimate,
        tokens=held.estimated_tokens(),
        model=f"{attempt.instance}:{attempt.model}",
        model_is_free=is_free_pricing(pricing) and estimate == 0,
        strategy=config.budget_strategy,
    )


async def _refuse_unpriced(ctx: RequestContext, attempt: Attempt) -> None:
    if not ctx.config.require_pricing or ctx.reservation is None or not ctx.reservation.counts_toward_budget:
        return
    prices = (
        ctx.prices
        if ctx.prices is not None
        else _facade_attr("get_request_prices", get_request_prices, _orig_get_request_prices)(
            ctx.db, ctx.organization_id
        )
    )
    resolved = await prices.resolve(ctx.db, attempt.instance, attempt.model, deployment_paid=attempt.deployment_paid)
    pricing = resolved.pricing if resolved is not None else None
    if _facade_attr("pricing_required_but_missing", pricing_required_but_missing, _orig_pricing_required_but_missing)(
        pricing, require_pricing=True
    ):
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
    if ctx.reservation is None:
        return
    try:
        await _facade_attr("get_budget_service", get_budget_service, _orig_get_budget_service)(
            ctx.uow, ctx.db
        ).move_reservation(
            ctx.reservation,
            attempt,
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
                ctx.db,
                ctx.prices
                if ctx.prices is not None
                else _facade_attr("get_request_prices", get_request_prices, _orig_get_request_prices)(
                    ctx.db, ctx.organization_id
                ),
            ),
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
    return (api_key.metadata_ or {}).get("oauth_client_id") if api_key is not None else None


def _key_refusal_hint(api_key: APIKey | None, config: GatewayConfig) -> KeyRefusalHint:
    return KeyRefusalHint.for_client(
        _key_oauth_client_id(api_key),
        config.ui_link("/keys") if config.effective_ui_base_url else None,
    )


def _request_price_of(db: AsyncSession, prices: RequestPrices) -> PricingLookup:

    async def price_of(instance: str, model: str) -> ModelPricing | None:
        resolved = await prices.resolve(db, instance, model)
        return resolved.pricing if resolved is not None else None

    return price_of


def _price_of_payer(db: AsyncSession, prices: RequestPrices, *, deployment_paid: bool) -> PricingLookup:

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
    """Asking models.dev by an instance's own name finds nothing for an org key slug, hosted
    provider or region, and prices max_tokens uncapped.
    """
    limits = _facade_attr("ModelLimits", ModelLimits, _orig_ModelLimits).of(
        config,
        _facade_attr("cached_models_dev_catalog", cached_models_dev_catalog, _orig_cached_models_dev_catalog)(),
        f"{instance}:{model}" if instance else model,
        organization_id,
        provider_type=provider_type,
    )
    return replace(inputs, model_output_limit=limits.max_output_tokens, model_context_limit=limits.context_window)


async def top_up_reservation_for_attempt(ctx: RequestContext, attempt: Attempt) -> None:
    """A refused top-up is terminal: the chain stops rather than serve a model the caller cannot
    afford or quietly take spend past the cap.
    """
    await _facade_attr("_grow_reservation", _grow_reservation, _orig__grow_reservation)(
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
    if ctx.reservation is None or ctx.estimate_inputs is None:
        return
    prices = (
        ctx.prices
        if ctx.prices is not None
        else _facade_attr("get_request_prices", get_request_prices, _orig_get_request_prices)(
            ctx.db, ctx.organization_id
        )
    )
    resolved = await prices.resolve(ctx.db, instance, model, deployment_paid=deployment_paid)
    pricing = resolved.pricing if resolved is not None else None
    # A budget-exempt request is never debited, so the require_pricing gate does not apply to it.
    if ctx.reservation.counts_toward_budget and _facade_attr(
        "pricing_required_but_missing", pricing_required_but_missing, _orig_pricing_required_but_missing
    )(pricing, require_pricing=ctx.config.require_pricing):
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
    # Held at the output this candidate serves: a fallover can differ from the head in dollars and
    # tokens, or a ceiling keeps the smaller hold.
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
        await _facade_attr("increase_reservation", increase_reservation, _orig_increase_reservation)(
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
    """Settlement prices tool calls only after they run, so a request could otherwise search its way
    past a spend ceiling.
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
            await _facade_attr("release_session", release_session, _orig_release_session)(ctx.db)
            held = await _facade_attr("hold_tool_call", hold_tool_call, _orig_hold_tool_call)(
                ctx.db, handle, unit, strategy=ctx.config.budget_strategy, calls=call.calls
            )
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
        """The unit rate is cost over calls with no rounding, so a hold of several calls is their
        exact total.
        """
        key = (call.tool, call.label, call.rate_keys, call.deployment_paid)
        if key not in self._unit_costs:
            charges = await _facade_attr("price_tool_calls", price_tool_calls, _orig_price_tool_calls)(
                self._ctx.db, [call], organization_id=self._ctx.organization_id
            )
            self._unit_costs[key] = charges.unit_rates.get(call.tool, ZERO)
            # The lookup's connection must not be held across the next provider call either.
            await _facade_attr("release_session", release_session, _orig_release_session)(self._ctx.db)
        return self._unit_costs[key]


class ReservationRoundGate:
    """Every later round resends the whole conversation and is billed too, so each grows the hold by
    its own prompt plus the round before's output.
    """

    def __init__(self, ctx: RequestContext) -> None:
        self._ctx = ctx

    @property
    def in_force(self) -> bool:
        handle = self._ctx.reservation
        return handle is not None and handle.counts_toward_budget and (handle.reserved or bool(handle.scoped_budgets))

    async def admit(self, prompt_chars: int, output_tokens: int | None) -> bool:
        ctx, handle = self._ctx, self._ctx.reservation
        inputs, serving = ctx.estimate_inputs, ctx.serving
        if handle is None or not self.in_force or inputs is None or serving is None:
            return True
        if handle.reservation_id is None:
            logger.warning(
                "Tool-loop round not held: the request's reservation has no ledger row; sending it as the last"
            )
            return False
        instance, model, deployment_paid, provider_type = serving
        inputs = _with_candidate_limits(inputs, ctx.config, instance, model, ctx.organization_id, provider_type)
        try:
            prices = (
                ctx.prices
                if ctx.prices is not None
                else _facade_attr("get_request_prices", get_request_prices, _orig_get_request_prices)(
                    ctx.db, ctx.organization_id
                )
            )
            resolved = await prices.resolve(ctx.db, instance, model, deployment_paid=deployment_paid)
            # ``bounded_output`` already applied the request's output limit once per choice; a
            # second clamp would hold one choice of an n-choice round.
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
            await _facade_attr("release_session", release_session, _orig_release_session)(ctx.db)
            held = await _facade_attr("hold_tool_call", hold_tool_call, _orig_hold_tool_call)(
                ctx.db,
                handle,
                cost,
                tokens=estimate_tokens(
                    prompt_chars=prompt_chars,
                    max_output_tokens=written,
                    default_output_tokens=inputs.default_output_tokens,
                ),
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
    source_label: str | None = None,
    country_gate: CountryGate | None = None,
    before_decision: Callable[[], Awaitable[None]] | None = None,
) -> CompiledPlan | None:
    """An empty plan is a 403 naming only the policy, to keep its targets off the wire; per-
    candidate reasons go to the activity log.
    """
    api_key_id = api_key.id if api_key is not None else None

    async def refused(exc: NoEligibleCandidatesError) -> Exception:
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
            error_code=exc.error_code,
        )
        headers = error_headers(exc.error_code) if exc.error_code is not None else None
        return adapter.error(exc.status_code, exc.caller_detail, ErrorKind.PERMISSION, headers=headers)

    spec = resolve_effective_policy(config, model, user_id, workspace_id=workspace_id)
    if spec is None:
        try:
            return compile_catalog_plan(
                config,
                model,
                user_id=user_id,
                allowlist=allowlist,
                workspace_id=workspace_id,
                candidate_limit=32 if config.automatic_routing.enabled else 5,
                country_gate=country_gate,
            )
        except NoEligibleCandidatesError as exc:
            raise await refused(exc) from exc

    budget = BudgetState()
    if needs_budget_state(spec) and user_id is not None:
        budget = await get_budget_state(
            db,
            user_id,
            BudgetScopeRequest(api_key=api_key, workspace_id=workspace_id),
            strategy=config.budget_strategy,
        )

    # A `when` entry ahead of the router wins outright, and ranking for a plan that discards it logs
    # a decision the request did not use.
    router_ordering = None
    if spec.router_backend is not None and selection_consults_router(
        spec, user_id=user_id, key_id=api_key_id, budget=budget
    ):
        if backend_is_decisions(spec.router_backend) and before_decision is not None:
            await before_decision()

        async def _bill_charge(charge: DecisionCharge) -> None:
            assert user_id is not None
            await run_to_completion(
                _bill_router_decision(
                    db=db,
                    log_writer=log_writer,
                    config=config,
                    api_key_id=api_key_id,
                    api_key=api_key,
                    workspace_id=workspace_id,
                    user_id=user_id,
                    endpoint=endpoint,
                    charge=charge,
                    counts_toward_budget=not (api_key is not None and api_key.exclude_from_budget),
                    request_id=request_id,
                    tags=tags,
                    source_label=source_label,
                    safety_identifier=safety_identifier,
                )
            )

        router_ordering = await decide_ordering(
            config,
            spec,
            policy_name=model,
            user_id=user_id,
            allowlist=allowlist,
            signal=routing_signal() if routing_signal is not None else None,
            workspace_id=workspace_id,
            on_charge=_bill_charge if user_id is not None else None,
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
        )
    except NoEligibleCandidatesError as exc:
        raise await refused(exc) from exc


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
    if api_key is not None and user_id_from_request and names_end_user(api_key, user_id_from_request):
        try:
            end_user = await _facade_attr("get_budget_service", get_budget_service, _orig_get_budget_service)(
                uow, db
            ).resolve_end_user(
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
        # Only the user/key mismatch (403) names an existing user; other refusals stay unlogged
        # since usage_logs.user_id is a foreign key.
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
                error_code=error_code_of(exc.headers),
            )
        raise
    return user_id, None


def _raise_idempotency_outcome(outcome: Any, adapter: FormatAdapter[Any, Any], *, user_id: str) -> None:
    match outcome:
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


async def _peek_idempotent_replay(
    guard: IdempotencyGuard, adapter: FormatAdapter[Any, Any], *, user_id: str, api_key_id: str | None
) -> None:
    outcome = await guard.peek_replay(endpoint=adapter.endpoint, user_id=user_id, api_key_id=api_key_id)
    _raise_idempotency_outcome(outcome, adapter, user_id=user_id)


async def _admit_idempotent(
    guard: IdempotencyGuard, adapter: FormatAdapter[Any, Any], *, user_id: str, api_key_id: str | None
) -> None:
    outcome = await guard.admit(endpoint=adapter.endpoint, user_id=user_id, api_key_id=api_key_id)
    _raise_idempotency_outcome(outcome, adapter, user_id=user_id)


async def _budget_minute_limits(
    uow: UnitOfWork,
    db: AsyncSession,
    user_id: str,
    strategy: str | None,
) -> BudgetMinuteLimits | None:
    return await _facade_attr("get_budget_service", get_budget_service, _orig_get_budget_service)(
        uow, db
    ).minute_limits(user_id, strategy=strategy)


def _note_origin(config: GatewayConfig, api_key: APIKey | None, client: RequestClient) -> None:
    """Only a registered app's client ID is kept: an open app's is its callback's origin, and a
    key's metadata is otherwise its creator's to write.
    """
    client_id = _key_oauth_client_id(api_key)
    note_request_origin(
        RequestOrigin(
            key_app=client_id if isinstance(client_id, str) and client_id in config.oauth_apps else None,
            harness=client.harness,
        )
    )


def _session_trace_id(
    session: SessionRef | None, workspace_id: uuid.UUID, user_id: str | None, api_key_id: str | None
) -> str | None:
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
    """``safety_identifier`` names nobody billed, so nothing checks it: a tag only subdivides the
    resolved user's identifier.
    """
    started_at = time.monotonic()
    requested_model = model
    unavailable_model_reporter = get_unavailable_model_reporter(raw_request)
    # One instant for every estimate, top-up and settlement, so a clock rule prices them alike.
    if price_facts.at is None:
        price_facts = replace(price_facts, at=_facade_attr("datetime", datetime, _orig_datetime).now(UTC))
    api_key_id: str | None = None
    organization_id: uuid.UUID | None = None
    user_id: str | None = None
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
    # No session cookie is consulted here: a master-key call runs on the default workspace, so a
    # cookie would let any member spend its credential.
    api_key: APIKey | None = None
    is_master_key = False
    end_user_named = False
    if session_principal is not None:
        workspace_id = session_principal.workspace_id
        user_id = session_principal.user_id
        key_allowlist = session_principal.allowed_models
        _note_origin(config, None, RequestClient.playground())
    else:
        api_key, is_master_key = await _facade_attr(
            "verify_api_key_or_master_key", verify_api_key_or_master_key, _orig_verify_api_key_or_master_key
        )(raw_request, db, config)
        _note_origin(config, api_key, RequestClient.of(raw_request.headers))
        api_key_id = api_key.id if api_key else None
        # Runs before the reservation and pricing gate, and before the end user is resolved, because
        # resolving one may create it.
        if (missing := _missing_tool_scope(api_key, declared, config)) is not None:
            # api_key is set here: the master key holds every scope.
            if api_key is not None:
                await log_missing_scope_rejection(
                    db=db,
                    log_writer=log_writer,
                    api_key_id=api_key_id,
                    user_id=api_key.user_id,
                    model=model,
                    requested_model=model,
                    provider=None,
                    endpoint=adapter.endpoint,
                    missing=missing,
                    started_at=started_at,
                    request_id=request_id,
                    tags=tags,
                )
            raise domain_error(adapter, missing)
        workspace_id = await resolve_workspace_id(db, api_key)
        # Limited before the end user is resolved because resolving one may create it; the limit
        # bounds how fast a service key adds end users.
        end_user_named = names_end_user(api_key, user_id_from_request)
        if end_user_named and api_key is not None:
            rate_limit_info = await _facade_attr("check_rate_limit", check_rate_limit, _orig_check_rate_limit)(
                raw_request, str(api_key.user_id)
            )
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
        # Resolved before the plan because the compiler must drop candidates the caller may not use,
        # or a fallover chain would bypass access control.
        key_allowlist = await _facade_attr(
            "resolve_request_allowlist", resolve_request_allowlist, _orig_resolve_request_allowlist
        )(db, api_key)
    if not end_user_named:
        rate_limit_info = await _facade_attr("check_rate_limit", check_rate_limit, _orig_check_rate_limit)(
            raw_request, user_id
        )
    upstream_user = _end_user(
        adapter,
        config,
        str(workspace_id),
        safety_identifier or user_id_from_request,
        user_id,
        session=session_principal is not None,
    )

    # An unparseable selector is tolerated here: the allow-list and budget check come first, and it
    # is refused as invalid_model after the reservation.
    gate_instance: str | None
    gate_impl: LLMProvider | None
    organization_id = await _facade_attr(
        "organization_for_workspace_id", organization_for_workspace_id, _orig_organization_for_workspace_id
    )(db, workspace_id)
    await load_request_provider_filter(db, organization_id, workspace_id)
    country_gate = await country_gate_for(
        config,
        raw_request,
        db,
        organization_id,
        api_key=api_key,
        session_user_id=session_principal.user_id if session_principal is not None else None,
    )
    # Before anything is priced, planned or reserved, because the terms replace the model all of it keys on.
    offer = await offered_terms(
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
    sponsorship = offer.terms
    if sponsorship is not None:
        model = sponsorship.model
        estimate_max_output_tokens = output_tokens_held(sponsorship, estimate_max_output_tokens)
    if idempotency is not None and session_principal is None:
        try:
            await _peek_idempotent_replay(idempotency, adapter, user_id=user_id, api_key_id=api_key_id)
        except HTTPException as exc:
            if exc.status_code == status.HTTP_403_FORBIDDEN:
                await log_gateway_rejection(
                    error_code=error_code_of(exc.headers) or USER_BLOCKED,
                    db=db,
                    log_writer=log_writer,
                    api_key_id=api_key_id,
                    user_id=user_id,
                    model=model,
                    requested_model=requested_model,
                    provider=None,
                    endpoint=adapter.endpoint,
                    detail=str(exc.detail),
                    status_code=exc.status_code,
                    started_at=started_at,
                    request_id=request_id,
                    tags=tags,
                    safety_identifier=upstream_user,
                )
            raise
    pre_admitted_grant: RateLimitGrant | None = None
    pre_admitted = False

    async def _admit_before_decision() -> None:
        nonlocal pre_admitted_grant, pre_admitted
        if pre_admitted:
            return
        pre_admitted = True
        pre_estimate = EstimateInputs(
            prompt_chars=estimate_prompt_chars,
            max_output_tokens=estimate_max_output_tokens,
            default_output_tokens=config.budget_estimate_default_output_tokens,
            cache_write_ttl=estimate_cache_write_ttl,
            facts=price_facts,
            choices=estimate_choices,
            stored_context_tokens=config.budget_estimate_stored_context_tokens if estimate_stored_context else None,
        )
        key_exempt = api_key is not None and api_key.exclude_from_budget
        pre_admitted_grant = await admit_rate_limit_rules(
            raw_request,
            key_id=api_key.id if api_key is not None else None,
            user_id=user_id,
            estimated_tokens=pre_estimate.quota_tokens(),
            budget_limits=None
            if key_exempt
            else await _facade_attr("_budget_minute_limits", _budget_minute_limits, _orig__budget_minute_limits)(
                uow, db, user_id, config.budget_strategy
            ),
        )

    prices = _facade_attr("get_request_prices", get_request_prices, _orig_get_request_prices)(db, organization_id)
    plan = await _facade_attr("_compile_request_plan", _compile_request_plan, _orig__compile_request_plan)(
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
        source_label=_session_trace_id(session, workspace_id, user_id, api_key_id),
        safety_identifier=upstream_user,
        country_gate=country_gate,
        before_decision=_admit_before_decision,
    )
    if plan is not None and _facade_attr("AutomaticRouter", AutomaticRouter, _orig_AutomaticRouter).accepts(
        plan, model, config.automatic_routing
    ):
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
            own=_facade_attr("organization_offerings", organization_offerings, _orig_organization_offerings)(
                workspace_id=workspace_id, organization_id=organization_id
            ),
            tenant=str(workspace_id),
        )
        if plan.automatic is not None:
            on_request_finished(raw_request, plan.automatic.close)
    if plan is not None and (plan.ranking is not None or len(plan.attempts) > 1):
        plan = _with_rates(plan, prices)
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
            resolved = _facade_attr(
                "resolve_provider_selector", resolve_provider_selector, _orig_resolve_provider_selector
            )(config, model, user_id, workspace_id=workspace_id, owned_endpoints=True)
            gate_instance, gate_impl, gate_model = resolved.instance, resolved.provider, resolved.model
            resolved_provider = resolved
        except (ValueError, AnyLLMError):
            gate_instance, gate_impl, gate_model = None, None, model

    key_refusal = key_model_refusal(
        key_allowlist,
        f"{gate_instance}:{gate_model}" if gate_instance is not None else None,
        selector=model,
    )
    if key_refusal is not None:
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
            error_code=key_refusal.code,
        )
        raise adapter.error(
            key_refusal.status_code,
            key_refusal.detail,
            ErrorKind.from_status(key_refusal.status_code),
            headers=error_headers(key_refusal.code),
        )

    # Owned endpoints skip organization-key narrowing but still follow organization and retention rules.
    if gate_instance is not None and gate_impl is not None:
        refusal = (
            owned_endpoint_refusal(
                workspace_id,
                selector=model,
                instance=resolved_provider.instance,
                implementation=resolved_provider.provider.value,
                model=resolved_provider.model,
                through_alias=resolved_provider.alias is not None,
            )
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
                error_code=refusal.code,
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
    wrong_type = not_chat_detail(
        config,
        _facade_attr("cached_models_dev_catalog", cached_models_dev_catalog, _orig_cached_models_dev_catalog)(),
        candidates,
        model,
    )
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
            error_code=WRONG_MODEL_TYPE,
        )
        raise adapter.error(
            status.HTTP_400_BAD_REQUEST,
            wrong_type,
            ErrorKind.INVALID_REQUEST,
            headers=error_headers(WRONG_MODEL_TYPE),
        )

    try:
        if gate_instance is not None:
            ensure_provider_country(
                config, country_gate, gate_instance, gate_impl.value if gate_impl is not None else None
            )
    except CountryNotServedError as exc:
        detail = exc.refusal_detail(model)
        await log_gateway_rejection(
            error_code=exc.error_code,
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
        raise _country_refusal(adapter, detail, code=exc.error_code) from exc

    if idempotency is not None and session_principal is None:
        try:
            await _admit_idempotent(idempotency, adapter, user_id=user_id, api_key_id=api_key_id)
        except HTTPException as exc:
            # Only a blocked user is logged: usage_logs.user_id is a foreign key, so an unknown user cannot be.
            if exc.status_code == status.HTTP_403_FORBIDDEN:
                await log_gateway_rejection(
                    error_code=error_code_of(exc.headers) or USER_BLOCKED,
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
    estimated_tokens = estimate_inputs.estimated_tokens()
    # A master-key caller has no API key and stays enforced; a request to the caller's own endpoint
    # is exempt, its owner paying the upstream.
    budget_exempt = (api_key is not None and api_key.exclude_from_budget) or (
        resolved_provider is not None and resolved_provider.owned_endpoint is not None
    )
    # Before the rate limit and reservation so a failing read holds nothing, and before
    # normalization so the content is what the client sent.
    capture = (
        await routed_trace_content(raw_request, uow, db, config, workspace_id, user_id)
        if turn is not None and asks_to_keep_trace_content(raw_request) and config.trace_capture_enabled
        else None
    )
    content = (
        read_turn_content(turn, tool_output=capture.tool_output) if turn is not None and capture is not None else None
    )
    rate_limit_grant = (
        pre_admitted_grant
        if pre_admitted
        else await admit_rate_limit_rules(
            raw_request,
            key_id=api_key.id if api_key is not None else None,
            user_id=user_id,
            estimated_tokens=estimate_inputs.quota_tokens(),
            budget_limits=None
            if budget_exempt
            else await _facade_attr("_budget_minute_limits", _budget_minute_limits, _orig__budget_minute_limits)(
                uow, db, user_id, config.budget_strategy
            ),
        )
    ) or open_rate_limit_grant(raw_request)
    key_refusal_hint = _key_refusal_hint(api_key, config)
    try:
        while True:
            try:
                reservation = await _facade_attr("reserve_budget", reserve_budget, _orig_reserve_budget)(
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
                        provider_instance=HostedRegionIndex.parent_of(gate_instance) or gate_instance
                        if gate_instance is not None
                        else None,
                        workspace_id=workspace_id,
                    ),
                    organization_id=organization_id,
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
                estimate_inputs = _with_candidate_limits(
                    estimate_inputs,
                    config,
                    gate_instance,
                    gate_model,
                    organization_id,
                    gate_impl.value if gate_impl is not None else None,
                )
                estimate = estimate_inputs.estimate(gate_pricing)
                estimated_tokens = estimate_inputs.estimated_tokens()
    except HTTPException as exc:
        # The 404 for an unknown user is skipped: usage_logs.user_id is a foreign key, so such a row
        # could not be inserted.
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
                error_code=error_code_of(exc.headers),
                error_reason=error_reason_of(exc.headers),
            )
        raise
    unresolved = unresolved_model_refusal(gate_instance, selector=model)
    if unresolved is not None:
        await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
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
            error_code=unresolved.code,
        )
        raise adapter.error(
            unresolved.status_code,
            unresolved.detail,
            ErrorKind.from_status(unresolved.status_code),
            headers=error_headers(unresolved.code),
        )
    # require_pricing refuses an unpriceable request unless a later candidate is priced, so the walk
    # skips to it and holds that rate.
    refuse_unpriced = False
    if not budget_exempt and _facade_attr(
        "pricing_required_but_missing", pricing_required_but_missing, _orig_pricing_required_but_missing
    )(gate_pricing, require_pricing=config.require_pricing):
        try:
            admitting = await _facade_attr(
                "_first_priced_later_candidate", _first_priced_later_candidate, _orig__first_priced_later_candidate
            )(db, prices, plan, require_pricing=config.require_pricing)
            refuse_unpriced = admitting is None
            if admitting is not None:
                await _hold_at_admitting_candidate(
                    uow, db, prices, reservation, estimate_inputs, config, organization_id, *admitting
                )
        except HTTPException as exc:
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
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
                error_code=error_code_of(exc.headers),
                error_reason=error_reason_of(exc.headers),
            )
            raise
        except _UNUSABLE_SESSION_ERRORS:
            # A failed or interrupted statement leaves the session unusable for the hold's release,
            # so the transaction is rolled back first.
            try:
                await uow.abandon()
            finally:
                with contextlib.suppress(*DATABASE_ERRORS):
                    await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(
                        db, reservation
                    )
            raise
        except BaseException:
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            raise
    if refuse_unpriced:
        await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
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
            error_code=refusal.code,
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

    # Attachments are resolved only once the request is authorized, so a blocked or over-budget user
    # cannot trigger extraction or vision calls.
    if config.sandbox_configured() and declares_code_execution(declared.tools):
        try:
            code_execution_policy = await code_execution_policies.for_request(workspace_id)
        except _UNUSABLE_SESSION_ERRORS:
            try:
                await uow.abandon()
            finally:
                with contextlib.suppress(*DATABASE_ERRORS):
                    await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(
                        db, reservation
                    )
            raise
        except BaseException:
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            raise
        code_execution_policy_loaded = True

    if normalize_messages is not None:

        async def _hosted_credential() -> ResolvedCredential | None:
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
            hosted = await ensure_hosted_country(country_gate, hosted)
            if hosted.api_key is None:
                return None
            return ResolvedCredential(
                api_key=hosted.api_key, api_base=hosted.api_base, client_args=dict(hosted.client_args or {})
            )

        vision_user_id: str = user_id

        async def _bill_vision_spent(usage: CompletionUsage | None) -> None:
            if usage is None:
                return
            await _bill_vision_side_call(
                db=db,
                log_writer=log_writer,
                config=config,
                api_key_id=api_key_id,
                user_id=vision_user_id,
                workspace_id=workspace_id,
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
            # None only for the master key, which resolves to the default workspace; the files
            # service reads None as every workspace.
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
                # The describe calls that ran are owed whatever failed after them, so the commit
                # runs to its end even when the request is dropped.
                try:
                    await run_to_completion(_bill_vision_spent(target.vision_spend.usage()))
                except DATABASE_ERRORS as billing_error:
                    logger.error(
                        "Could not bill the vision describe calls of a request whose normalization failed: %s",
                        describe_database_error(billing_error),
                    )
                    # The failed statement aborts the transaction, which would fail the outer
                    # refund; the reservation is already committed.
                    await db.rollback()
                except Exception:
                    logger.exception("Could not bill the vision describe calls of a request whose normalization failed")
                raise
            # Shielded: the describe row is already out, so a drop mid-commit must not leave its
            # spend uncharged.
            await run_to_completion(_bill_vision_spent(vision_usage))
            estimate_inputs = replace(estimate_inputs, prompt_chars=post_chars)
            post_estimate = estimate_inputs.estimate(gate_pricing)
            post_estimated_tokens = estimate_inputs.estimated_tokens()
            if post_estimate > estimate or post_estimated_tokens > estimated_tokens:
                await _facade_attr("increase_reservation", increase_reservation, _orig_increase_reservation)(
                    db,
                    reservation,
                    estimate=post_estimate,
                    tokens=post_estimated_tokens,
                    model=model,
                    strategy=config.budget_strategy,
                    model_is_free=is_free_pricing(gate_pricing) and post_estimate == 0,
                )
        except HTTPException:
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            raise
        except asyncio.CancelledError:
            await uow.abandon()
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            raise
        except TenancyError as exc:
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            if isinstance(exc, KeyScopeMissingError):
                await log_missing_scope_rejection(
                    db=db,
                    log_writer=log_writer,
                    api_key_id=api_key_id,
                    user_id=user_id,
                    model=gate_model,
                    requested_model=requested_model,
                    provider=gate_instance,
                    endpoint=adapter.endpoint,
                    missing=exc,
                    started_at=started_at,
                    request_id=request_id,
                    tags=tags,
                )
            raise domain_error(adapter, exc) from exc
        except CountryNotServedError as exc:
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            detail = exc.refusal_detail(model)
            await log_gateway_rejection(
                error_code=exc.error_code,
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
            raise _country_refusal(adapter, detail, code=exc.error_code) from exc
        except Exception as exc:
            await uow.abandon()
            await _facade_attr("refund_reservation", refund_reservation, _orig_refund_reservation)(db, reservation)
            logger.error("Request setup failed after reservation: %s", exc)
            raise adapter.error(
                500,
                "Failed to process request attachments",
                ErrorKind.API,
            ) from exc

    track_request(
        raw_request,
        endpoint=adapter.endpoint,
        model=resolved_provider.model if resolved_provider else model,
        provider=resolved_provider.instance if resolved_provider else None,
        user_id=user_id,
        api_key_id=api_key_id,
        policy_name=plan.policy_name if plan else None,
    )

    trace: RequestTrace | None = None
    if config.trace_capture_enabled:
        sender = RequestClient.playground() if session_principal is not None else RequestClient.of(raw_request.headers)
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
            started_at=_facade_attr("datetime", datetime, _orig_datetime).now(UTC)
            - timedelta(seconds=time.monotonic() - started_at),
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
        sponsorship_declined=offer.declined,
    )


async def _unoffered_model_detail(
    port: ModelProviderPort, resolved: ResolvedProvider, *, organization_id: uuid.UUID | None
) -> str | None:
    """After a credential miss, only name a hosted provider visible to this organization."""
    try:
        served = await hosted_models_for(port, organization_id=organization_id)
    except Exception:
        logger.warning("Could not list hosted models for %s:%s", resolved.instance, resolved.model)
        return None
    if resolved.instance not in served:
        return None
    return hosted_model_not_offered_detail(resolved.alias or f"{resolved.instance}:{resolved.model}")


async def _refuse_if_hosted_model_switched_off(
    ctx: RequestContext, resolved: ResolvedProvider, *, adapter: FormatAdapter[Any, Any], port: ModelProviderPort
) -> None:
    detail = await _unoffered_model_detail(port, resolved, organization_id=ctx.organization_id)
    if detail is None:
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
        detail=detail,
        status_code=status.HTTP_424_FAILED_DEPENDENCY,
        started_at=ctx.started_at,
        request_id=ctx.request_id,
        tags=ctx.tags,
        safety_identifier=ctx.upstream_user,
        error_code=PROVIDER_NOT_CONFIGURED,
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
    """A known model, an alias (whose target stays hidden) and a prefix with nothing under it keep
    the provider's own answer.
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
        error_code=refusal.code,
    )
    raise adapter.error(
        refusal.status_code,
        refusal.detail,
        ErrorKind.from_status(refusal.status_code),
        headers=error_headers(refusal.code),
    )


def _declares_mcp(declared: DeclaredTools) -> bool:
    return bool(declared.mcp_servers or declared.mcp_server_ids or declares_provider_mcp(declared.tools))


def _missing_tool_scope(
    api_key: APIKey | None, declared: DeclaredTools, config: GatewayConfig
) -> KeyScopeMissingError | None:
    for tool in BUILTIN_TOOLS:
        if tool.declares(declared.tools) and (
            missing := _missing_scope(api_key, tool.key_scope, f"the {tool.name} tool")
        ):
            return missing
    if _declares_mcp(declared) and (missing := _missing_scope(api_key, KeyScope.MCP_EXECUTE, "calling MCP tools")):
        return missing
    for scope in FileSearchAdmission.scopes_declared(declared.tools, config):
        if missing := _missing_scope(api_key, scope, f"the {AdmittedFileSearch.TOOL_NAME} tool"):
            return missing
    return None


def _missing_scope(api_key: APIKey | None, scope: KeyScope, what: str) -> KeyScopeMissingError | None:
    if api_key is None or scope in api_key.scopes:
        return None
    return KeyScopeMissingError(scope, what)


_orig_AutomaticRouter = AutomaticRouter

_orig_ModelLimits = ModelLimits

_orig__ORGANIZATION_SLOT_WAIT_SEC = _ORGANIZATION_SLOT_WAIT_SEC

_orig__budget_minute_limits = _budget_minute_limits

_orig__compile_request_plan = _compile_request_plan

_orig__first_priced_later_candidate = _first_priced_later_candidate

_orig__grow_reservation = _grow_reservation

_orig__hold_organization_slot = _hold_organization_slot

_orig__warn_if_hosted_upstream_is_unpriced = _warn_if_hosted_upstream_is_unpriced

_orig_admit_deployment_paid = admit_deployment_paid

_orig_cached_models_dev_catalog = cached_models_dev_catalog

_orig_check_rate_limit = check_rate_limit

_orig_datetime = datetime

_orig_get_budget_service = get_budget_service

_orig_get_request_prices = get_request_prices

_orig_hold_tool_call = hold_tool_call

_orig_increase_reservation = increase_reservation

_orig_organization_for_workspace_id = organization_for_workspace_id

_orig_organization_offerings = organization_offerings

_orig_price_tool_calls = price_tool_calls

_orig_pricing_required_but_missing = pricing_required_but_missing

_orig_reconcile_reservation = reconcile_reservation

_orig_refund_reservation = refund_reservation

_orig_release_session = release_session

_orig_reserve_budget = reserve_budget

_orig_resolve_provider_selector = resolve_provider_selector

_orig_resolve_request_allowlist = resolve_request_allowlist

_orig_serve_on_hosted_provider = serve_on_hosted_provider

_orig_verify_api_key_or_master_key = verify_api_key_or_master_key
