"""Provider failures use the completion routes' classifier and redaction; error_message is redacted
because every workspace member can read it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any, Generic, Protocol, TypeVar

import anyio
import anyio.lowlevel
from any_llm import LLMProvider
from any_llm.exceptions import AnyLLMError, MissingApiKeyError, UnsupportedProviderError
from fastapi import Depends, HTTPException, Request, Response, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    BudgetServiceDep,
    ContainerDep,
    billing_port_on,
    get_config,
    get_db,
    get_log_writer,
    get_unavailable_model_reporter,
    model_provider_port_on,
)
from gateway.api.request_id import set_request_id
from gateway.api.routes._attempt_metrics import record_attempt
from gateway.api.routes._attempts import classify_local_attempt_error
from gateway.api.routes._helpers import (
    country_gate_for,
    country_not_supported,
    missing_credential_error,
    with_retry_hint,
)
from gateway.api.routes._pipeline import (
    HOSTED_CREDENTIAL_UNUSABLE_DETAIL,
    _elapsed_ms,
    _raise_for_unresolvable_model,
    _unoffered_model_detail,
    log_gateway_rejection,
    request_started,
    throttle_early_rejection,
)
from gateway.core.config import END_USER_BUDGET_HEADER, REQUEST_ID_HEADER, GatewayConfig
from gateway.core.database import DATABASE_ERRORS, DATABASE_IO_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import (
    INSUFFICIENT_FUNDS,
    INVALID_MODEL,
    MODEL_NOT_ALLOWED,
    PRICING_REQUIRED,
    PROVIDER_CREDENTIAL_REJECTED,
    PROVIDER_FILTERED,
    PROVIDER_NOT_CONFIGURED,
    UNSUPPORTED_ENDPOINT,
    USER_MISMATCH,
    RefusalException,
    body_fields_of,
    error_code_of,
    error_headers,
    error_reason_of,
)
from gateway.core.error_details import ProviderDetail
from gateway.core.metered_pricing import BillableUsage, billable_usage, price_billable_usage
from gateway.core.provider_params import SENSITIVE_PARAM_FIELDS
from gateway.core.run_to_completion import run_to_completion
from gateway.exceptions import TenancyError
from gateway.exceptions.budget_exceptions import EndUserBudgetWithoutEndUserError
from gateway.inflight import track_request
from gateway.log_config import logger
from gateway.model_labeling import relabel_model
from gateway.models.api_keys import APIKey
from gateway.models.pricing import ModelPricing
from gateway.models.usage import DECISIONS_ENDPOINT, UsageLog
from gateway.ports.billing_port import FUNDS_CHECK_UNAVAILABLE_DETAIL, NO_TOOLS, BillingPort, InsufficientFundsError
from gateway.ports.model_provider_port import HostedAccessDeniedError, ModelProviderPort
from gateway.rate_limit import RateLimitInfo, check_rate_limit, rate_limit_headers
from gateway.schemas.inference import DecisionRequest, DecisionResponse
from gateway.services.api_keys import (
    API_KEY_NO_USER_DETAIL,
    API_KEY_VALIDATION_FAILED_DETAIL,
    MASTER_KEY_USER_REQUIRED_DETAIL,
    USER_MISMATCH_DETAIL,
    names_end_user,
    resolve_user_id,
)
from gateway.services.budgets import (
    ZERO,
    BudgetScopeRequest,
    BudgetService,
    ReservationHandle,
    estimate_cost,
    estimate_tokens,
    increase_reservation,
    reconcile_reservation,
    refund_reservation,
    reserve_budget,
)
from gateway.services.catalog import EndpointCapability, hide_alias_target, provider_supports, unsupported_detail
from gateway.services.inference import (
    DecisionProvider,
    DecisionProviderError,
    DeploymentCharge,
    PassthroughBilling,
    ReportedUsage,
    UnknownDecisionProviderError,
    UpstreamFailure,
    actor_user_id_for,
    admit_deployment_paid,
    billed_model,
    decision_body,
    describe_port_error,
    is_provider_credential_rejection,
    reported_charge,
    request_decision,
    resolve_decision_provider,
)
from gateway.services.log_writer import LogWriter
from gateway.services.model_access import (
    ModelRefusal,
    is_model_allowed,
    model_not_allowed_detail,
    organization_key_refusal,
    provider_filtered_detail,
    resolve_request_allowlist,
    unresolvable_selector_detail,
)
from gateway.services.pricing import NO_FACTS, PriceFacts, UsageCharge, apply_rules, can_price, price_usage
from gateway.services.pricing_service import (
    ResolvedPricing,
    find_model_pricing,
    no_pricing_error_detail,
    pricing_provenance,
    pricing_required_but_missing,
    resolve_model_pricing,
    unbillable_rate_detail,
)
from gateway.services.provider_kwargs import (
    MissingCredential,
    ResolvedProvider,
    get_provider_kwargs,
    hosted_lookup,
    missing_credential,
    missing_declared_credential,
    org_key_slug_provider,
    require_declared_credential,
    resolve_provider_selector,
)
from gateway.services.providers import (
    CountryGate,
    CountryNotServedError,
    UnknownHostedUpstreamError,
    ensure_provider_country,
    filter_names_of,
    hosted_implementation,
    load_request_provider_filter,
    provider_filter_refusal,
    serve_on_hosted_provider,
    unpriced_model_refusal,
)
from gateway.services.upstream_redaction import PASSTHROUGH_PROVIDER_ERROR_DETAIL, stored_error_message
from gateway.services.workspace_scope import (
    organization_for_workspace_id,
    resolve_workspace_id,
)

ResultT = TypeVar("ResultT")


def provider_call_failure(exc: Exception) -> HTTPException:
    if is_provider_credential_rejection(exc):
        return HTTPException(
            status_code=status.HTTP_424_FAILED_DEPENDENCY,
            detail=ProviderDetail.CREDENTIALS,
            headers=error_headers(PROVIDER_CREDENTIAL_REJECTED),
        )
    failure = UpstreamFailure(exc)
    mapping = failure.mapping
    if mapping is not None:
        return HTTPException(
            status_code=mapping.status_code,
            detail=mapping.detail,
            headers=with_retry_hint(exc, mapping.status_code, failure.headers),
        )
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=ProviderDetail.ERROR)


async def _log_early_rejection(
    exc: HTTPException,
    *,
    raw_request: Request,
    api_key: APIKey | None,
    api_key_id: str | None,
    db: AsyncSession,
    log_writer: LogWriter,
    model: str,
    endpoint: str,
    started_at: float,
    request_id: str,
) -> None:
    if (
        exc.status_code != status.HTTP_403_FORBIDDEN
        or api_key is None
        or await throttle_early_rejection(raw_request, str(api_key.user_id))
    ):
        return
    await log_gateway_rejection(
        db=db,
        log_writer=log_writer,
        api_key_id=api_key_id,
        user_id=api_key.user_id,
        model=model,
        requested_model=model,
        provider=None,
        endpoint=endpoint,
        detail=str(exc.detail),
        status_code=exc.status_code,
        started_at=started_at,
        request_id=request_id,
        error_code=error_code_of(exc.headers),
    )


def _rejection_logger(
    *,
    db: AsyncSession,
    log_writer: LogWriter,
    api_key_id: str | None,
    user_id: str | None,
    requested_model: str,
    endpoint: str,
    started_at: float,
    request_id: str,
) -> Callable[..., Awaitable[None]]:
    async def log_rejection(
        detail: str,
        *,
        row_model: str,
        row_provider: str | None,
        status_code: int,
        error_code: str | None = None,
        error_reason: str | None = None,
    ) -> None:
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=row_model,
            requested_model=requested_model,
            provider=row_provider,
            endpoint=endpoint,
            detail=detail,
            status_code=status_code,
            started_at=started_at,
            request_id=request_id,
            error_code=error_code,
            error_reason=error_reason,
        )

    return log_rejection


def parse_provider(provider: str) -> LLMProvider:
    try:
        return LLMProvider.from_string(provider)
    except UnsupportedProviderError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e


async def resolve_provider_by_name(
    config: GatewayConfig,
    provider: str,
    *,
    port: ModelProviderPort,
    organization_id: uuid.UUID | None,
    country_gate: CountryGate | None,
    workspace_id: uuid.UUID | None = None,
    accepted_work: bool = False,
) -> tuple[LLMProvider, dict[str, Any], bool]:
    """A lifecycle call passes the job's stored workspace, so credentials resolve from the
    organization that created the job.

    ``accepted_work`` marks a call on work a provider already accepted, such as a batch's status or
    its results, so a workspace rule changed since submission does not strand it.
    """
    try:
        ensure_provider_country(config, country_gate, provider)
    except CountryNotServedError as exc:
        raise country_not_supported(exc, provider, noun="Provider") from exc
    if provider in config.providers:
        impl = LLMProvider(config.provider_instance_type(provider))
        return impl, get_provider_kwargs(config, impl, instance=provider), False
    if (slug_provider := org_key_slug_provider(provider, workspace_id)) is not None:
        # A key with a custom endpoint, named by its slug: only that key serves it.
        kwargs = get_provider_kwargs(config, slug_provider, instance=provider, workspace_id=workspace_id)
        return slug_provider, kwargs, False
    implementation = hosted_implementation(provider)
    if implementation is not None and implementation != provider:
        # A hosted provider's own name, which an organization key for its
        # implementation would send to another endpoint.
        impl = LLMProvider(implementation)
        kwargs = get_provider_kwargs(config, impl, instance=provider)
    else:
        impl = parse_provider(provider)
        kwargs = get_provider_kwargs(config, impl, workspace_id=workspace_id)
    try:
        served = await serve_on_hosted_provider(
            config,
            port,
            ResolvedProvider(instance=provider, provider=impl, model="", kwargs=kwargs),
            organization_id=organization_id,
            workspace_id=workspace_id,
            any_model=True,
            country_gate=country_gate,
            accepted_work=accepted_work,
        )
    except HostedAccessDeniedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=model_not_allowed_detail(provider),
            headers=error_headers(MODEL_NOT_ALLOWED),
        ) from exc
    except CountryNotServedError as exc:
        raise country_not_supported(exc, provider, noun="Provider") from exc
    except Exception as exc:
        raise hosted_credential_unusable(provider, exc) from exc
    if served is not None:
        return served.provider, served.kwargs, True
    try:
        require_declared_credential(config, provider, impl, kwargs)
    except MissingApiKeyError as exc:
        raise missing_credential_error(MissingCredential.from_error(exc)) from exc
    return impl, kwargs, False


def hosted_credential_unusable(provider: str, exc: Exception) -> HTTPException:
    """Logged by class only: the port's message may carry a row."""
    logger.error("ModelProviderPort failed to resolve a credential for %s: %s", provider, describe_port_error(exc))
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=HOSTED_CREDENTIAL_UNUSABLE_DETAIL)


async def resolve_passthrough_billed_user(
    raw_request: Request,
    auth_result: tuple[APIKey | None, bool],
    user: str | None,
    *,
    budgets: BudgetService,
    reject_mismatch: bool,
) -> tuple[str, str | None]:
    """A service key is not governed by ``reject_user_mismatch``: anyone but its own user names one
    of its owner's end users.
    """
    api_key, _ = auth_result
    end_user_id: str | None = None
    end_user_budget_id: str | None = None
    if api_key is not None and user is not None and names_end_user(api_key, user):
        end_user = await budgets.resolve_end_user(
            api_key=api_key,
            external_id=user,
            requested_budget_id=raw_request.headers.get(END_USER_BUDGET_HEADER) or None,
        )
        end_user_id, end_user_budget_id = end_user.user_id, end_user.budget_id
    elif raw_request.headers.get(END_USER_BUDGET_HEADER):
        raise EndUserBudgetWithoutEndUserError()
    user_id = end_user_id or resolve_passthrough_user_id(auth_result, user, reject_mismatch=reject_mismatch)
    return user_id, end_user_budget_id


def resolve_passthrough_user_id(
    auth_result: tuple[APIKey | None, bool],
    user: str | None,
    *,
    reject_mismatch: bool,
) -> str:
    api_key, is_master_key = auth_result
    return resolve_user_id(
        user_id_from_request=user,
        api_key=api_key,
        is_master_key=is_master_key,
        master_key_error=HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=MASTER_KEY_USER_REQUIRED_DETAIL,
        ),
        no_api_key_error=HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=API_KEY_VALIDATION_FAILED_DETAIL,
        ),
        no_user_error=HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=API_KEY_NO_USER_DETAIL,
        ),
        forbidden_user_error=HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=USER_MISMATCH_DETAIL,
            headers=error_headers(USER_MISMATCH),
        ),
        reject_mismatch=reject_mismatch,
    )


@dataclass
class PassthroughOutcome(Generic[ResultT]):
    result: ResultT
    """The provider result, relabeled to the request alias when applicable."""
    resolved: ResolvedProvider
    """The resolved selector the call was dispatched against."""
    headers: dict[str, str]
    """The request id and rate-limit headers, for routes that build their own response object."""
    user_id: str
    """The user the request was billed to, whose rows it wrote."""
    workspace_id: uuid.UUID
    """The workspace its rows were written in."""
    pricing: ResolvedPricing | None = None
    """The rate found for the request and where it came from, or ``None`` when there is none."""
    cost: Decimal | None = None
    """The cost written to this request's usage row, or ``None`` when it was not priced."""
    charge: UsageCharge | None = None
    """What the request settled at, its meters and charge lines included, or ``None`` when it was not priced."""
    deployment_charge: DeploymentCharge | None = None
    """How a deployment-paid request is charged, for work the route settles after this call, or ``None``."""
    held: Decimal = Decimal("0")
    """What ``keep_hold`` left held on the organization's funds, which the caller now ends."""
    hold_id: str = ""
    """The name ``held`` is held under, which ends it."""


async def admit_passthrough(*, raw_request: Request, response: Response | None, api_key: APIKey) -> None:
    """Count a key's own request against its rate limit, ahead of ``run_passthrough(rate_limit_checked=True)``.

    A key with no user has no limit to count against, and ``run_passthrough`` refuses it.
    """
    if api_key.user_id is None:
        return
    info = await check_rate_limit(raw_request, str(api_key.user_id))
    if info is not None and response is not None:
        response.headers.update(rate_limit_headers(info))


# How long a deployment-paid call's hold may stay claimed: past any call this scaffold makes.
CALL_HOLD = timedelta(minutes=15)


class StoppedBeforeSendingError(HTTPException):
    """Raised by a ``call_provider`` that never sends, to learn whether the call would be admitted. The caller goes on
    from it, so it only comes out once what the call held is given back; otherwise a 503 does.
    """

    def __init__(self) -> None:
        super().__init__(status.HTTP_409_CONFLICT, "Nothing is sent.")


def _fate_of_hold(reservation: ReservationHandle) -> str:
    if reservation.reservation_id is None:
        return "it has no ledger row, so no sweep gives its hold back"
    return "its hold waits for the sweep"


async def _finish_or_cancel(work: Awaitable[ResultT]) -> ResultT:
    """``run_to_completion`` raises the work's own error in place of a cancellation that arrived meanwhile. Here
    the cancellation wins, since a caller that goes on after a refusal must not go on after a cancellation.
    """
    task = asyncio.current_task()
    before = task.cancelling() if task is not None else 0
    try:
        return await run_to_completion(work)
    except Exception as exc:
        if task is not None and task.cancelling() > before:
            raise asyncio.CancelledError from exc
        # An anyio scope's cancellation is not delivered under the shield, only here.
        await anyio.lowlevel.checkpoint()
        raise


async def run_passthrough(
    *,
    endpoint: str,
    raw_request: Request,
    response: Response | None,
    auth_result: tuple[APIKey | None, bool],
    db: AsyncSession,
    config: GatewayConfig,
    log_writer: LogWriter,
    model: str,
    user: str | None,
    budgets: BudgetService,
    call_provider: Callable[[ResolvedProvider], Awaitable[ResultT]],
    lookup_pricing: bool = True,
    pricing_use_defaults: bool = True,
    estimate: Callable[[ModelPricing | None], Decimal] | None = None,
    enforce_require_pricing: bool = False,
    billing: PassthroughBilling,
    map_provider_error: Callable[[Exception], HTTPException | None] | None = None,
    refuse_model: Callable[[ResolvedProvider], HTTPException | None] | None = None,
    refuse_unpriced: Callable[[ModelPricing | None], HTTPException | None] | None = None,
    request_params: Collection[str] = (),
    reserve_before_resolve: bool = False,
    relabel: bool = True,
    price_facts: PriceFacts = NO_FACTS,
    keep_hold: timedelta | None = None,
    on_served: Callable[[PassthroughOutcome[ResultT]], Awaitable[None]] | None = None,
    rate_limit_checked: bool = False,
    within_request: str | None = None,
    capability: EndpointCapability | None = None,
    estimated_tokens: int = 0,
    check_funds: bool = True,
) -> PassthroughOutcome[ResultT]:
    """``enforce_require_pricing`` is honored only on the resolve-first path; a
    ``reserve_before_resolve`` route skips the gate and serves unpriced.

    ``rate_limit_checked`` is for a route that counted the request and set its
    headers with ``admit_passthrough`` before work of its own.

    ``within_request`` is the id of the request this call is a side call of (a
    gateway tool's): its rows join that request's group, and it neither answers
    under an id of its own nor registers as in flight, since that request does both.

    ``capability`` is what the endpoint needs of a provider: a catalog id lands on an offering that
    has it, and a provider without it is refused.

    ``estimated_tokens`` is held against token limits while the call runs. ``check_funds`` is False only to price a
    call that ``call_provider`` never sends: the organization's balance is neither asked nor charged.
    """
    request_id = within_request or str(uuid.uuid4())
    if within_request is None:
        set_request_id(raw_request, response, request_id)
    unavailable_model_reporter = get_unavailable_model_reporter(raw_request)
    started_at = time.monotonic()
    api_key, is_master_key = auth_result
    api_key_id = api_key.id if api_key else None
    workspace_id = await resolve_workspace_id(db, api_key)
    # Derived from the resolved workspace, not organization_for_key_id: a master-key workspace
    # lookup is never memoized, so it would cost twice.
    organization_id = await organization_for_workspace_id(db, workspace_id)
    await load_request_provider_filter(db, organization_id, workspace_id)
    budget_exempt = api_key is not None and api_key.exclude_from_budget

    # A service key's limit is its owner's, shared by every end user it names, so the bucket is
    # charged before the end user is resolved.
    end_user_named = names_end_user(api_key, user)
    rate_limit_info: RateLimitInfo | None = None
    if end_user_named and api_key is not None and not rate_limit_checked:
        rate_limit_info = await check_rate_limit(raw_request, str(api_key.user_id))
    try:
        user_id, end_user_budget_id = await resolve_passthrough_billed_user(
            raw_request, auth_result, user, budgets=budgets, reject_mismatch=config.reject_user_mismatch
        )
    except HTTPException as exc:
        # This gate precedes check_rate_limit, so the rejection row is charged to the key's own
        # bucket and skipped once throttled.
        await _log_early_rejection(
            exc,
            raw_request=raw_request,
            api_key=api_key,
            api_key_id=api_key_id,
            db=db,
            log_writer=log_writer,
            model=model,
            endpoint=endpoint,
            started_at=started_at,
            request_id=request_id,
        )
        raise

    if not end_user_named and not rate_limit_checked:
        rate_limit_info = await check_rate_limit(raw_request, user_id)
    if response is not None and end_user_budget_id is not None:
        response.headers[END_USER_BUDGET_HEADER] = end_user_budget_id
    # Runs after the user and rate-limit checks and before anything is reserved, so a failure or
    # cancellation in the read leaves no hold behind.
    country_gate = await country_gate_for(config, raw_request, db, organization_id, api_key=api_key)

    _log_rejection = _rejection_logger(
        db=db,
        log_writer=log_writer,
        api_key_id=api_key_id,
        user_id=user_id,
        requested_model=model,
        endpoint=endpoint,
        started_at=started_at,
        request_id=request_id,
    )

    # What the guard below gives back when the request ends before the provider is called.
    open_reservation: ReservationHandle | None = None
    refunded = False
    deployment_charge: DeploymentCharge | None = None
    # The estimate is held on the organization's funds so concurrent calls cannot all pass the
    # deposit gate on the same money.
    held = ZERO
    # Names the call's hold and keys its charge, so a release or settlement retried after an unknown
    # commit outcome lands once.
    call_key = str(uuid.uuid4())

    async def _refund(reservation: ReservationHandle) -> None:
        nonlocal refunded
        if refunded:
            return
        try:
            await _finish_or_cancel(refund_reservation(db, reservation))
        except BaseException:
            # Only its ledger row stops a hold from being released twice, so one without a row is not released
            # again once a commit may have landed it.
            refunded = reservation.reservation_id is None and reservation.release_sent
            raise
        refunded = True

    async def _end_hold() -> bool:
        nonlocal held
        if deployment_charge is None or held <= 0:
            return True
        amount, held = held, ZERO
        try:
            async with db.begin_nested():
                await deployment_charge.release(amount, hold_id=call_key)
        except Exception as exc:
            logger.error(
                "Could not end a hold of %s on organization %s; it stays claimed until it lapses: %s",
                amount,
                deployment_charge.organization_id,
                describe_port_error(exc),
            )
            return False
        return True

    given_back = False

    async def release_and_refund(reservation: ReservationHandle) -> None:
        nonlocal given_back, held
        claimed = held
        released = await _end_hold()
        try:
            if refunded:
                await db.commit()
            else:
                await _refund(reservation)
        except BaseException:
            # The release lands with that commit, and its name makes a second one land nothing.
            held = claimed
            raise
        # Set here, since a cancelled caller gets the cancellation in place of a result.
        given_back = released

    async def release_or_log(reservation: ReservationHandle, ended: str) -> None:
        """Logs a failure rather than raising it, since ``run_to_completion`` would raise it in place of a
        cancellation.
        """
        try:
            await release_and_refund(reservation)
        except Exception as exc:
            logger.error(
                "Could not refund reservation %s for %s (%s); %s",
                reservation.reservation_id,
                ended,
                describe_port_error(exc),
                _fate_of_hold(reservation),
            )

    async def _reserve(estimated_cost: Decimal, *, row_model: str, row_provider: str | None) -> ReservationHandle:
        """``usage_logs.user_id`` is a foreign key to ``users``, so an unknown user's 404 is left
        unlogged.
        """

        async def take() -> ReservationHandle:
            nonlocal open_reservation
            open_reservation = await reserve_budget(
                db,
                user_id,
                estimated_cost,
                # Freeness is priced on the resolved target once there is one, as the request is billed.
                model=model if row_provider is None else row_model,
                pricing_provider=row_provider,
                estimated_tokens=estimated_tokens,
                strategy=config.budget_strategy,
                counts_toward_budget=not budget_exempt,
                scope=BudgetScopeRequest(api_key=api_key, provider_instance=row_provider),
                organization_id=organization_id,
                # A rate free for text that prices this request on another slot is held to the dollar budget.
                model_is_free=False if estimated_cost > ZERO else None,
                # A call made inside a request pays its cost; the request it serves was counted once.
                requests=0 if within_request is not None else 1,
                new_request=within_request is None,
            )
            return open_reservation

        try:
            # Shielded, so every hold it takes is on the handle.
            return await _finish_or_cancel(take())
        except HTTPException as exc:
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                await _log_rejection(
                    str(exc.detail),
                    row_model=row_model,
                    row_provider=row_provider,
                    status_code=exc.status_code,
                    error_code=error_code_of(exc.headers),
                    error_reason=error_reason_of(exc.headers),
                )
            raise

    async def _refuse(
        reservation: ReservationHandle, resolved: ResolvedProvider, status_code: int, detail: str, **headers: str
    ) -> RefusalException:
        await _refund(reservation)
        await _log_rejection(
            detail,
            row_model=resolved.model,
            row_provider=resolved.instance,
            status_code=status_code,
            error_code=error_code_of(headers),
            error_reason=error_reason_of(headers),
        )
        return RefusalException(status_code, detail, headers=headers or None)

    async def _roll_back(failed: str) -> None:
        try:
            await db.rollback()
        except Exception as exc:
            logger.warning("Could not roll back a failed %s: %s", failed, describe_port_error(exc))

    async def _serve_hosted(
        resolved: ResolvedProvider, reservation: ReservationHandle, country_gate: CountryGate
    ) -> tuple[ResolvedProvider, DeploymentCharge | None] | None:
        port = model_provider_port_on(raw_request, db)
        try:
            served = await serve_on_hosted_provider(
                config,
                port,
                resolved,
                organization_id=organization_id,
                workspace_id=workspace_id,
                country_gate=country_gate,
            )
        except HostedAccessDeniedError as exc:
            raise await _refuse(
                reservation,
                resolved,
                status.HTTP_403_FORBIDDEN,
                model_not_allowed_detail(model),
                **error_headers(MODEL_NOT_ALLOWED),
            ) from exc
        except CountryNotServedError as exc:
            refused = country_not_supported(exc, model)
            raise await _refuse(
                reservation, resolved, refused.status_code, str(refused.detail), **(refused.headers or {})
            ) from exc
        except Exception as exc:
            logger.error(
                "ModelProviderPort failed to resolve a credential for %s:%s: %s",
                resolved.instance,
                resolved.model,
                describe_port_error(exc),
            )
            await _roll_back("credential lookup")
            raise await _refuse(
                reservation, resolved, status.HTTP_502_BAD_GATEWAY, HOSTED_CREDENTIAL_UNUSABLE_DETAIL
            ) from exc
        if served is None:
            return None
        if capability is not None and not provider_supports(served.provider, capability):
            # The upstream a hosted credential names may lack what the provider asked for has.
            raise await _finish_or_cancel(
                _refuse(
                    reservation,
                    served,
                    status.HTTP_400_BAD_REQUEST,
                    unsupported_detail(served.provider, capability, alias=served.alias),
                    **error_headers(UNSUPPORTED_ENDPOINT),
                )
            )
        if not check_funds:
            return served, None
        try:
            charge = await admit_deployment_paid(
                billing_port_on(raw_request, db),
                deployment_paid=True,
                organization_id=organization_id,
                billed=billed_model(served.provider, served.model),
                api_key_id=api_key_id,
                user_id=user_id,
                request_id=request_id,
            )
        except InsufficientFundsError as exc:
            raise await _refuse(
                reservation,
                served,
                status.HTTP_402_PAYMENT_REQUIRED,
                exc.public_message,
                **exc.refusal_headers(),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a deployment-paid request: organization=%s: %s",
                organization_id,
                describe_port_error(exc),
            )
            await _roll_back("funding check")
            raise await _refuse(
                reservation, served, status.HTTP_503_SERVICE_UNAVAILABLE, FUNDS_CHECK_UNAVAILABLE_DETAIL
            ) from exc
        return served, charge

    def _rate_refusal_detail(selector: str, rate: ModelPricing | None, default: str) -> str:
        if rate is None or billing.bills is None:
            return default
        return unbillable_rate_detail(selector, unit=rate.unit or "token", bills=billing.bills)

    async def _hosted_rate(resolved: ResolvedProvider) -> ModelPricing | None:
        """A database error propagates once the gate has refunded the hold; the hosted dispatch
        answers the lookup's own refusals.
        """
        if not lookup_pricing:
            return None
        served = await serve_on_hosted_provider(
            config,
            model_provider_port_on(raw_request, db),
            resolved,
            organization_id=organization_id,
            workspace_id=workspace_id,
            country_gate=country_gate,
        )
        if served is None:
            return None
        found = await resolve_model_pricing(
            db,
            served.instance,
            served.model,
            use_defaults=pricing_use_defaults,
            organization_id=organization_id,
            deployment_paid=True,
        )
        return found.pricing if found is not None else None

    async def _refuse_unpriced(
        resolved: ResolvedProvider, reservation: ReservationHandle, rate: ModelPricing | None
    ) -> HTTPException:
        await _refund(reservation)
        unpriced = await unpriced_model_refusal(
            config,
            model,
            resolved,
            plan=None,
            hosted=model_provider_port_on(raw_request, db),
            organization_id=organization_id,
        )
        if unpriced.code == PRICING_REQUIRED:
            unpriced = ModelRefusal(
                code=unpriced.code,
                status_code=unpriced.status_code,
                detail=_rate_refusal_detail(model, rate, unpriced.detail),
            )
            logger.warning(
                "Rejected a request for model '%s' with 402: no pricing is configured and require_pricing is on",
                model,
            )
        await _log_rejection(
            unpriced.detail,
            row_model=resolved.model,
            row_provider=resolved.instance,
            status_code=unpriced.status_code,
            error_code=unpriced.code,
        )
        return HTTPException(
            status_code=unpriced.status_code,
            detail=unpriced.detail,
            headers=error_headers(unpriced.code),
        )

    pricing: ModelPricing | None = None
    found_pricing: ResolvedPricing | None = None
    # The gate found no rate and the hosted lookup that could have answered failed, so the hosted
    # dispatch answers.
    pricing_refusal_deferred = False
    # Read before the model resolves, so an endpoint's capability picks among the offerings the key may use.
    key_allowlist = await resolve_request_allowlist(db, api_key)

    async def _serving(resolved: ResolvedProvider) -> ResolvedProvider | None:
        """The upstream a hosted credential serves ``resolved`` on, which may implement what its name does
        not. None when the lookup failed, which the dispatch after this answers with its own status.
        """
        try:
            served = await serve_on_hosted_provider(
                config,
                model_provider_port_on(raw_request, db),
                resolved,
                organization_id=organization_id,
                workspace_id=workspace_id,
                country_gate=country_gate,
            )
        except asyncio.CancelledError:
            raise
        except (HostedAccessDeniedError, CountryNotServedError, UnknownHostedUpstreamError):
            return None
        except DATABASE_ERRORS:
            # Rolling back expires the key this request still reads, so the request ends here.
            await db.rollback()
            raise
        except Exception:
            return None
        return resolved if served is None else served

    async def _refuse_unsupported(resolved: ResolvedProvider, reservation: ReservationHandle) -> None:
        """The allow-list's own 403 comes first for an offering the key may not use."""
        if capability is None or provider_supports(resolved.provider, capability):
            return
        if not is_model_allowed(key_allowlist, f"{resolved.instance}:{resolved.model}"):
            return
        serving = await _serving(resolved)
        if serving is None or provider_supports(serving.provider, capability):
            return
        resolved = serving
        # Shielded, so a request canceled during the refusal still gives its reservation back.
        raise await _finish_or_cancel(
            _refuse(
                reservation,
                resolved,
                status.HTTP_400_BAD_REQUEST,
                unsupported_detail(resolved.provider, capability, alias=resolved.alias),
                **error_headers(UNSUPPORTED_ENDPOINT),
            )
        )

    try:
        if reserve_before_resolve:
            reservation = await _reserve(
                estimate(None) if estimate else ZERO,
                row_model=model,
                row_provider=None,
            )
            # The reservation is already held, so refund it before mapping an unresolvable selector to
            # 400.
            try:
                resolved = resolve_provider_selector(
                    config, model, user_id, workspace_id=workspace_id, capability=capability, allowlist=key_allowlist
                )
            except (ValueError, AnyLLMError) as exc:
                await _refund(reservation)
                detail = unresolvable_selector_detail(config, model, user_id, workspace_id=workspace_id)
                await _log_rejection(
                    detail,
                    row_model=model,
                    row_provider=None,
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code=INVALID_MODEL,
                )
                _raise_for_unresolvable_model(model, exc, detail=detail)
            await _refuse_unsupported(resolved, reservation)
            if lookup_pricing:
                found_pricing = await resolve_model_pricing(
                    db,
                    resolved.instance,
                    resolved.model,
                    use_defaults=pricing_use_defaults,
                    organization_id=organization_id,
                )
                pricing = found_pricing.pricing if found_pricing is not None else None
        else:
            try:
                resolved = resolve_provider_selector(
                    config, model, user_id, workspace_id=workspace_id, capability=capability, allowlist=key_allowlist
                )
            except (ValueError, AnyLLMError) as exc:
                detail = unresolvable_selector_detail(config, model, user_id, workspace_id=workspace_id)
                await _log_rejection(
                    detail,
                    row_model=model,
                    row_provider=None,
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code=INVALID_MODEL,
                )
                _raise_for_unresolvable_model(model, exc, detail=detail)
            if lookup_pricing:
                found_pricing = await resolve_model_pricing(
                    db,
                    resolved.instance,
                    resolved.model,
                    use_defaults=pricing_use_defaults,
                    organization_id=organization_id,
                )
                pricing = found_pricing.pricing if found_pricing is not None else None
            # Reserve first so user, blocked and budget rejections (404/403) precede the missing-pricing
            # rejection (402).
            reservation = await _reserve(
                estimate(pricing) if estimate else ZERO,
                row_model=resolved.model,
                row_provider=resolved.instance,
            )
            await _refuse_unsupported(resolved, reservation)
            # A budget-exempt key is never debited, so the require_pricing gate does not apply and the
            # call logs cost=null when unpriced.
            if (
                enforce_require_pricing
                and not budget_exempt
                and config.require_pricing
                and not _can_price(pricing, billing)
            ):
                try:
                    hosted_rate = await _hosted_rate(resolved)
                except (HostedAccessDeniedError, CountryNotServedError, UnknownHostedUpstreamError):
                    # The hosted dispatch repeats the lookup and answers the refusal with the status it
                    # owes and the refund.
                    pricing_refusal_deferred = True
                else:
                    if not _can_price(hosted_rate, billing):
                        raise await _refuse_unpriced(resolved, reservation, pricing)

        # The reservation is already taken, so refund before rejecting. Read again: routing used the list from
        # before the reservation, and a narrowing committed since must still refuse.
        if not is_model_allowed(await resolve_request_allowlist(db, api_key), f"{resolved.instance}:{resolved.model}"):
            await _refund(reservation)
            not_allowed_detail = model_not_allowed_detail(model)
            await _log_rejection(
                not_allowed_detail,
                row_model=resolved.model,
                row_provider=resolved.instance,
                status_code=status.HTTP_403_FORBIDDEN,
                error_code=MODEL_NOT_ALLOWED,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=not_allowed_detail,
                headers=error_headers(MODEL_NOT_ALLOWED),
            )

        refusal = organization_key_refusal(
            config,
            workspace_id,
            resolved.instance,
            resolved.provider.value,
            resolved.model,
            selector=model,
            through_alias=resolved.alias is not None,
        )
        if refusal is not None:
            await _refund(reservation)
            await _log_rejection(
                refusal.detail,
                row_model=resolved.model,
                row_provider=resolved.instance,
                status_code=refusal.status_code,
                error_code=refusal.code,
            )
            raise HTTPException(
                status_code=refusal.status_code,
                detail=refusal.detail,
                headers=error_headers(refusal.code),
            )

        try:
            ensure_provider_country(config, country_gate, resolved.instance, resolved.provider.value)
        except CountryNotServedError as exc:
            await _refund(reservation)
            refused = country_not_supported(exc, model)
            await _log_rejection(
                str(refused.detail),
                row_model=resolved.model,
                row_provider=resolved.instance,
                status_code=refused.status_code,
                error_code=error_code_of(refused.headers),
            )
            raise refused from exc

        hosted_instance: str | None = None
        hosted = await _serve_hosted(resolved, reservation, country_gate)
        if hosted is None and pricing_refusal_deferred:
            raise await _refuse_unpriced(resolved, reservation, pricing)
        if hosted is not None:
            hosted_instance = resolved.instance
            resolved, deployment_charge = hosted
            if lookup_pricing:
                # Settled at the rate a deployment-paid request settles at, which no organization
                # override reaches.
                found_pricing = await resolve_model_pricing(
                    db,
                    resolved.instance,
                    resolved.model,
                    use_defaults=pricing_use_defaults,
                    organization_id=organization_id,
                    deployment_paid=True,
                )
                pricing = found_pricing.pricing if found_pricing is not None else None
                if (
                    enforce_require_pricing
                    and not budget_exempt
                    and config.require_pricing
                    and not _can_price(pricing, billing)
                ):
                    logger.warning(
                        "Rejected a request for model '%s' with 402: "
                        "no pricing is configured and require_pricing is on",
                        f"{resolved.instance}:{resolved.model}",
                    )
                    label = f"{resolved.instance}:{resolved.model}"
                    raise await _refuse(
                        reservation,
                        resolved,
                        status.HTTP_402_PAYMENT_REQUIRED,
                        _rate_refusal_detail(label, pricing, no_pricing_error_detail(label)),
                        **error_headers(PRICING_REQUIRED),
                    )
                if estimate is not None:
                    try:
                        # Shielded, so the handle names every growth that landed.
                        await _finish_or_cancel(
                            increase_reservation(
                                db,
                                reservation,
                                estimate=estimate(pricing),
                                model=f"{resolved.instance}:{resolved.model}",
                                strategy=config.budget_strategy,
                            )
                        )
                    except HTTPException as exc:
                        refused = await _refuse(
                            reservation, resolved, exc.status_code, str(exc.detail), **(exc.headers or {})
                        )
                        refused.fields = body_fields_of(exc)
                        raise refused from exc

        refused_model = refuse_model(resolved) if refuse_model is not None else None
        if refused_model is not None:
            raise await _refuse(
                reservation,
                resolved,
                refused_model.status_code,
                str(refused_model.detail),
                **(refused_model.headers or {}),
            )
        refused_rate = refuse_unpriced(pricing) if refuse_unpriced is not None else None
        if refused_rate is not None:
            raise await _refuse(
                reservation,
                resolved,
                refused_rate.status_code,
                str(refused_rate.detail),
                **(refused_rate.headers or {}),
            )

        if (
            hosted is None
            and missing_declared_credential(config, resolved.instance, resolved.provider, resolved.kwargs) is not None
            and not hosted_lookup(resolved.provider).own_name_only
        ):
            unoffered = await _unoffered_model_detail(
                model_provider_port_on(raw_request, db), resolved, organization_id=organization_id
            )
            if unoffered is not None:
                raise await _finish_or_cancel(
                    _refuse(
                        reservation,
                        resolved,
                        status.HTTP_424_FAILED_DEPENDENCY,
                        unoffered,
                        **error_headers(PROVIDER_NOT_CONFIGURED),
                    )
                )

        if deployment_charge is not None and estimate is not None:
            try:
                held = await deployment_charge.hold(estimate(pricing), lasts=keep_hold or CALL_HOLD, hold_id=call_key)
            except InsufficientFundsError as exc:
                raise await _refuse(
                    reservation,
                    resolved,
                    status.HTTP_402_PAYMENT_REQUIRED,
                    exc.public_message,
                    **exc.refusal_headers(),
                ) from exc
            except Exception as exc:
                logger.error(
                    "BillingPort failed to hold a deployment-paid request's estimate: organization=%s: %s",
                    deployment_charge.organization_id,
                    describe_port_error(exc),
                )
                await _roll_back("funding hold")
                raise await _refuse(
                    reservation, resolved, status.HTTP_503_SERVICE_UNAVAILABLE, FUNDS_CHECK_UNAVAILABLE_DETAIL
                ) from exc

        # Nothing commits the session before the upstream call, so a long image or transcription holds
        # its connection and reaches the pool ceiling sooner.
        if not await release_session(db) and held > 0:
            # A commit that raised may still have landed, so the hold is ended by its name either way.
            logger.error(
                "Could not commit a deployment-paid call's hold: organization=%s request_id=%s",
                deployment_charge.organization_id if deployment_charge is not None else None,
                request_id,
            )
            await _finish_or_cancel(release_and_refund(reservation))
            raise await _refuse(
                reservation, resolved, status.HTTP_503_SERVICE_UNAVAILABLE, FUNDS_CHECK_UNAVAILABLE_DETAIL
            )

        if within_request is None:
            track_request(
                raw_request,
                endpoint=endpoint,
                model=resolved.model,
                provider=resolved.instance,
                user_id=user_id,
                api_key_id=api_key_id,
            )
    except BaseException:
        if open_reservation is not None and (held > 0 or not refunded):
            unused = open_reservation

            async def give_back() -> None:
                # An interrupted statement leaves the session unusable until it is rolled back.
                await _roll_back("request")
                await release_or_log(unused, "a request that ended before its provider call")

            await run_to_completion(give_back())
        raise

    usage_workspace_id = workspace_id

    def _usage_row(row_status: str, **outcome: Any) -> UsageLog:
        return UsageLog(
            id=str(uuid.uuid4()),
            workspace_id=usage_workspace_id,
            api_key_id=api_key_id,
            user_id=user_id,
            timestamp=datetime.now(UTC),
            model=resolved.model,
            requested_model=model,
            provider=resolved.instance,
            endpoint=endpoint,
            status=row_status,
            latency_ms=_elapsed_ms(started_at),
            counts_toward_budget=not budget_exempt,
            deployment_paid=deployment_charge is not None,
            request_group_id=request_id,
            **outcome,
        )

    served = False
    cost: Decimal | None = None
    billed_on_completion = billing.bills_on_completion

    try:
        require_declared_credential(config, resolved.instance, resolved.provider, resolved.kwargs)
        result = await call_provider(resolved)
        served = True

    except (HTTPException, TenancyError) as refusal:
        # A cancellation that arrives meanwhile is raised here in place of the refusal, which a caller may go on after.
        await run_to_completion(release_or_log(reservation, "a refused request"))
        if isinstance(refusal, StoppedBeforeSendingError) and not given_back:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, FUNDS_CHECK_UNAVAILABLE_DETAIL) from refusal
        raise
    except asyncio.CancelledError:
        # A task cancelled during the provider call was never served, so its hold goes back here;
        # CancelledError never reaches the handler below.
        await run_to_completion(release_or_log(reservation, "a request cancelled before the provider answered"))
        raise
    except Exception as e:
        if hosted_instance is not None:
            unavailable_model_reporter.report(
                e, instance=hosted_instance, model=resolved.model, uses_deployment_credential=True
            )
        caller_params = frozenset(request_params) - SENSITIVE_PARAM_FIELDS
        failure = UpstreamFailure(e, request_params=caller_params)
        failed_row = _usage_row(
            "error",
            error_message=stored_error_message(str(e)),
            status_code=failure.logged_status,
        )
        if not served:
            record_attempt(
                resolved.instance,
                resolved.model,
                failed=True,
                status_code=failed_row.status_code,
                fallback=False,
                latency_ms=failed_row.latency_ms,
                ttft_ms=None,
                completion_tokens=None,
            )

        async def record_failure_and_refund() -> None:
            await _put_usage_row(log_writer, failed_row, reservation)
            await _end_hold()
            await refund_reservation(db, reservation)

        # Shielded like the cancellation branch: a task cancelled mid-refund must not strand the hold.
        await _finish_or_cancel(record_failure_and_refund())

        missing = missing_credential(e)
        if missing is not None:
            logger.warning("No credential configured for %s:%s", resolved.provider, resolved.model)
            raise missing_credential_error(missing.behind_alias(resolved.alias)) from e

        mapped = map_provider_error(e) if map_provider_error else None
        if mapped is not None:
            raise mapped from e

        mapping = failure.mapping
        if mapping is not None:
            logger.warning(
                "Provider call failed for %s:%s (status %s)", resolved.provider, resolved.model, mapping.status_code
            )
            raise HTTPException(
                status_code=mapping.status_code,
                detail=hide_alias_target(
                    mapping.detail,
                    alias=resolved.alias,
                    instance=resolved.instance,
                    model=resolved.model,
                    dispatch_model=resolved.dispatch_model,
                ),
                headers=with_retry_hint(e, mapping.status_code, failure.headers),
            ) from e

        _, error_class = classify_local_attempt_error(e)
        logger.error("Provider call failed for %s:%s (%s): %s", resolved.provider, resolved.model, error_class, e)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=failure.unclassified_detail(PASSTHROUGH_PROVIDER_ERROR_DETAIL),
            headers=with_retry_hint(e, status.HTTP_502_BAD_GATEWAY, None),
        ) from e

    # The provider was paid, so the request settles at what its answer priced and never refunds;
    # every step through the commit runs under the shield.
    reported: ReportedUsage | None = None
    charge: UsageCharge | None = None
    row_written = False
    priced = False
    call_hold = held
    dropped: asyncio.CancelledError | None = None
    settlement_failure: Exception | None = None

    def settled_tokens() -> int:
        return max(reported.total_tokens or 0, 0) if reported is not None else 0

    async def settle_served(owed: Decimal | None) -> None:
        """Both land in the request's transaction ahead of its one commit, so the charge and the
        released hold cannot part.
        """
        if deployment_charge is not None:
            await deployment_charge.settle(
                owed,
                tools=NO_TOOLS,
                model=resolved.model,
                description=f"{resolved.instance}:{resolved.model}",
                expects_cost=not billed_on_completion,
                savepoint=db.begin_nested,
                key=call_key,
            )
        await reconcile_reservation(
            db,
            reservation,
            owed if owed is not None else ZERO,
            actual_tokens=settled_tokens(),
        )

    async def reapply_deployment_charge(owed: Decimal) -> None:
        """The first charge went inside a savepoint the failure rolled back, so this one is written
        on the fallback's session under the call's key.
        """
        assert deployment_charge is not None
        await deployment_charge.settle(
            owed,
            tools=NO_TOOLS,
            model=resolved.model,
            description=f"{resolved.instance}:{resolved.model}",
            expects_cost=True,
            savepoint=db.begin_nested,
            key=call_key,
        )

    async def restore_and_end_hold() -> None:
        """The first release went with the rolled-back savepoint; a release of a hold the adapter no
        longer holds lands nothing.
        """
        nonlocal held
        if call_hold <= 0:
            return
        held = call_hold
        await _end_hold()

    async def settle_answer() -> None:
        nonlocal reported, cost, charge, row_written, priced
        reported = billing.report(result)
        row = _usage_row(
            "success",
            prompt_tokens=reported.input_tokens,
            completion_tokens=reported.output_tokens,
            total_tokens=reported.total_tokens,
        )
        charge = price_usage(
            pricing,
            tokens=_billable_tokens(reported),
            units=reported.units,
            quantities=reported.quantities,
            slot=billing.slot,
            facts=replace(price_facts, at=request_started(row)),
        )
        priced = True
        cost = charge.cost if charge is not None else None
        if charge is not None:
            row.cost = charge.cost
            row.calculated_at = row.timestamp
            row.token_rates = dict(charge.token_rates)
            if found_pricing is not None:
                row.pricing_source, row.pricing_reference, row.pricing_effective_at = pricing_provenance(found_pricing)
            if charge.meters:
                row.billing_meters, row.pricing_breakdown = dict(charge.meters), charge.lines
        record_attempt(
            resolved.instance,
            resolved.model,
            failed=False,
            status_code=None,
            fallback=False,
            latency_ms=row.latency_ms,
            ttft_ms=None,
            completion_tokens=row.completion_tokens,
        )
        # A sick writer must not turn a served request into a failed one or stop its settle.
        row_written = await _put_usage_row(log_writer, row, reservation)
        # A call billed when its job completes keeps its hold for the job; every other call ends its
        # hold on the way to the settle.
        if keep_hold is None:
            await _end_hold()
        await settle_served(cost)

    async def run_on_served() -> None:
        """Its failure is raised past the fallback so a job the gateway cannot find again is not
        handed out as started.
        """
        if on_served is None:
            return
        await on_served(
            PassthroughOutcome(
                result=result,
                resolved=resolved,
                headers={},
                user_id=user_id,
                workspace_id=workspace_id,
                pricing=found_pricing,
                cost=cost,
                charge=charge,
                deployment_charge=deployment_charge,
                held=held,
                hold_id=call_key,
            )
        )

    try:
        await run_to_completion(settle_answer())
    except asyncio.CancelledError as cancellation:
        # The settlement still ran to its end; the cancellation is raised once the request is done.
        dropped = cancellation
    except Exception as failure:
        # The answer was served, so it still settles at what it owed rather than being refunded.
        settlement_failure = failure
        logger.error(
            "Settling reservation %s after a served request failed (%s); recording what it owed",
            reservation.reservation_id,
            describe_port_error(failure),
        )
        # A budget-exempt key or a user with no budget holds nothing, so _owed is zero while the
        # organization still owes the deployment's call.
        charge_here = (
            None
            if deployment_charge is None or keep_hold is not None
            else ZERO
            if priced and cost is None
            else _deployment_owed(reservation, cost, call_hold, estimate, pricing)
        )
        # An exempt key adds no user spend, a job billed on completion settles at zero, and an
        # answer the price could not price settles at zero too.
        owed_here = ZERO if keep_hold is not None or (priced and cost is None) else _owed(reservation, cost)
        try:
            settled = await _record_what_was_owed(
                db,
                reservation,
                cost=owed_here,
                tokens=settled_tokens(),
                # A job billed on completion keeps its hold for the job, which ends it when it
                # charges or fails.
                reapply_charge=(
                    None if deployment_charge is None or charge_here is None else reapply_deployment_charge
                ),
                charge=charge_here,
                release_hold=None if deployment_charge is None or keep_hold is not None else restore_and_end_hold,
            )
        except asyncio.CancelledError as cancellation:
            # The recovery ran to its end; the cancellation is raised once the request is done.
            settled = True
            if dropped is None:
                dropped = cancellation
        if not row_written:
            # A served request is in the log either way, and a settled one lands a success row so
            # the log shows no error beside a call the caller paid for.
            if settled:
                row = _usage_row(
                    "success",
                    cost=charge_here if deployment_charge is not None else owed_here or None,
                )
                if priced and cost is None:
                    # The rate priced the answer at no cost, so the row carries none, as the normal
                    # path's does.
                    row.cost = None
                    row.calculated_at = None
            else:
                row = _usage_row(
                    "error",
                    # A fixed message: the failure's text can carry row data or a credential from
                    # the database error under it.
                    error_message=PASSTHROUGH_PROVIDER_ERROR_DETAIL,
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    cost=owed_here,
                )
            await _put_usage_row(log_writer, row, reservation)
        if settled:
            # The request is settled, so the caller gets the provider's answer; a video start's hold
            # outlives the request for its read or the sweep to charge.
            settlement_failure = None
            # A priced answer already reports its price, None when the rate priced it at no cost; an
            # unpriced one reports what the recovery charged.
            if not priced:
                cost = charge_here if charge_here is not None else owed_here
    if on_served is not None and settlement_failure is None:
        # The caller's own record runs under its own shield so a cancellation that cut the settle
        # short still lands it.
        try:
            await run_to_completion(run_on_served())
        except asyncio.CancelledError as cancellation:
            if dropped is None:
                dropped = cancellation
    if dropped is not None:
        raise dropped
    if settlement_failure is not None:
        # Neither the settle nor the fallback recorded the charge, so the request is reported as
        # failed rather than answered free.
        if isinstance(settlement_failure, HTTPException):
            raise settlement_failure
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=UpstreamFailure(settlement_failure).unclassified_detail(PASSTHROUGH_PROVIDER_ERROR_DETAIL),
        ) from settlement_failure
    # A cancellation that arrived while the settlement was shielded is redelivered here, so a
    # dropped request still reports the drop rather than answering into it.
    await anyio.lowlevel.checkpoint()

    headers = rate_limit_headers(rate_limit_info) if rate_limit_info else {}
    if end_user_budget_id is not None:
        headers[END_USER_BUDGET_HEADER] = end_user_budget_id
    if response is not None:
        for key, value in headers.items():
            response.headers[key] = value
    headers[REQUEST_ID_HEADER] = request_id

    if relabel and resolved.alias is not None:
        relabel_model(result, resolved.alias)

    return PassthroughOutcome(
        result=result,
        resolved=resolved,
        headers=headers,
        user_id=user_id,
        workspace_id=workspace_id,
        pricing=found_pricing,
        cost=cost,
        charge=charge,
        deployment_charge=deployment_charge,
        held=held,
        hold_id=call_key,
    )


def _can_price(pricing: ModelPricing | None, billing: PassthroughBilling) -> bool:
    return can_price(
        pricing,
        meter=billing.meter,
        reports_tokens=billing.reports_tokens,
        slot=billing.slot,
        measures=billing.measures,
    )


def _billable_tokens(reported: ReportedUsage) -> BillableUsage | None:
    if not reported.input_tokens and not reported.output_tokens:
        return None
    return billable_usage(
        input_tokens=reported.input_tokens or 0,
        output_tokens=reported.output_tokens or 0,
        cache_tokens_included=True,
        image_output_tokens=reported.image_output_tokens,
    )


def _deployment_owed(
    reservation: ReservationHandle,
    cost: Decimal | None,
    call_hold: Decimal,
    estimate: Callable[[ModelPricing | None], Decimal] | None,
    pricing: ModelPricing | None,
) -> Decimal:
    """A budget-exempt key holds nothing, so the hold alone would leave the organization paying
    nothing for a call the deployment paid for.
    """
    if cost is not None:
        return cost
    return max(_owed(reservation, None), call_hold, estimate(pricing) if estimate is not None else ZERO)


def _owed(reservation: ReservationHandle, cost: Decimal | None) -> Decimal:
    """The user leg holds nothing for a user with no budget, so its estimate alone would settle a
    served request at zero.
    """
    return cost if cost is not None else max(reservation.estimate, reservation.scoped_estimate)


async def _put_usage_row(log_writer: LogWriter, usage_log: UsageLog, reservation: ReservationHandle) -> bool:
    try:
        return await log_writer.put(usage_log)
    except (Exception, asyncio.CancelledError):
        logger.warning(
            "Could not write the usage row for reservation %s; settling it anyway", reservation.reservation_id
        )
        return False


async def _record_what_was_owed(
    db: AsyncSession,
    reservation: ReservationHandle,
    *,
    cost: Decimal | None,
    tokens: int,
    reapply_charge: Callable[[Decimal], Awaitable[None]] | None = None,
    charge: Decimal | None = None,
    release_hold: Callable[[], Awaitable[None]] | None = None,
) -> bool:
    """The recovery is one shielded unit after a session rollback: a cancellation between its writes
    would lose what a paid request owes.
    """
    owed = _owed(reservation, cost)

    async def recover() -> None:
        try:
            await db.rollback()
        except Exception as rollback_error:
            logger.warning(
                "Could not roll back before recording what reservation %s owed: %s",
                reservation.reservation_id,
                describe_port_error(rollback_error),
            )
        if release_hold is not None:
            await release_hold()
        if reapply_charge is not None and charge is not None:
            await reapply_charge(charge)
        await reconcile_reservation(db, reservation, owed, actual_tokens=tokens)

    try:
        await run_to_completion(recover())
    except asyncio.CancelledError:
        # The recovery ran to its end, so this is the cancellation arriving once it had landed, and
        # it is raised again where the caller reports it rather than as a failure here.
        raise
    except Exception as retry:
        logger.error(
            "Could not record what reservation %s owed either (%r); %s",
            reservation.reservation_id,
            describe_port_error(retry),
            _fate_of_hold(reservation),
        )
        return False
    return True


# An answer is a handful of tokens (one label, or a number), so the reservation
# holds this many output tokens per question rather than a completion's default.
ESTIMATED_OUTPUT_TOKENS_PER_QUESTION = 32
# An image costs the model a fixed token budget, not its base64 length, so the
# estimate counts each one as this many characters of prompt (about 1024 tokens).
_ESTIMATED_CHARS_PER_IMAGE = 4096

_DECISION_INVALID_DETAIL = "The provider rejected the request as invalid"
_DECISION_RATE_LIMITED_DETAIL = "The provider is rate limiting requests; retry with backoff"
_DECISION_UNSUPPORTED_DETAIL = (
    "The model cannot answer this request; it may not be a decision model or may not accept images"
)
_DECISION_NO_ORGANIZATION_DETAIL = "This request belongs to no organization the call could be billed to"


@dataclass(frozen=True)
class DecisionQuote:
    """``charge`` None leaves the estimate to the deployment's pricing row, the open-source case
    where the caller pays what the upstream charged.
    """

    provider: str
    model: str
    charge: Decimal | None = None
    served_by: str | None = None
    served_model: str | None = None
    provider_type: str | None = None
    """The type ``provider`` is an instance of, where its name need not say it."""


@dataclass(frozen=True)
class DecisionOutcome(Generic[ResultT]):
    result: ResultT
    input_tokens: int
    output_tokens: int
    charge: Decimal | None = None
    """The final price where the call names one. ``None`` prices the tokens, or settles the quote."""


@dataclass(frozen=True)
class DecisionSettled(Generic[ResultT]):
    result: ResultT
    request_id: str
    """The id the call's usage row carries as ``request_group_id``."""
    workspace_id: uuid.UUID
    user_id: str
    cost: Decimal | None
    """What the caller was charged. ``None`` where the call had no price."""


class DecisionUnavailableError(Exception): ...


class DecisionCallError(Exception):
    def __init__(self, message: str, *, logged_status: int, response: HTTPException) -> None:
        super().__init__(message)
        self.logged_status = logged_status
        self.response = response


class DecisionCall(Protocol[ResultT]):
    """:meth:`resolve` runs before anything is held, so a call with nothing to dispatch to is
    refused without a reservation.
    """

    def resolve(self) -> DecisionQuote: ...

    async def dispatch(self) -> DecisionOutcome[ResultT]: ...


@dataclass(frozen=True)
class _Funding:
    """``bounded`` caps the charge at the hold, for a price quoted before the call."""

    organization_id: uuid.UUID
    hold: Decimal
    bounded: bool = True


def decision_status_error(status_code: int | None) -> HTTPException:
    if status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_422_UNPROCESSABLE_CONTENT):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_DECISION_INVALID_DETAIL)
    # llama-server's answer to a model that is not a decision model, or to images it cannot read.
    if status_code == status.HTTP_501_NOT_IMPLEMENTED:
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_DECISION_UNSUPPORTED_DETAIL)
    if status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=_DECISION_RATE_LIMITED_DETAIL)
    if status_code in (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN):
        return HTTPException(
            status_code=status.HTTP_424_FAILED_DEPENDENCY,
            detail=ProviderDetail.CREDENTIALS,
            headers=error_headers(PROVIDER_CREDENTIAL_REJECTED),
        )
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=PASSTHROUGH_PROVIDER_ERROR_DETAIL)


def decision_input_chars(request: DecisionRequest) -> int:
    body = decision_body(request, request.model)
    return (
        len(json.dumps(body["state"]))
        + len(json.dumps(body["questions"]))
        + _ESTIMATED_CHARS_PER_IMAGE * len(request.images or ())
    )


class SelectorDecision:
    def __init__(self, config: GatewayConfig, request: DecisionRequest) -> None:
        self._config = config
        self._request = request
        self.prompt_chars = decision_input_chars(request)
        self.default_output_tokens = ESTIMATED_OUTPUT_TOKENS_PER_QUESTION * len(request.questions)
        self._provider: DecisionProvider | None = None
        self._model = ""

    def resolve(self) -> DecisionQuote:
        try:
            self._provider, self._model = resolve_decision_provider(self._config, self._request.model)
        except UnknownDecisionProviderError as exc:
            raise DecisionUnavailableError(str(exc)) from exc
        return DecisionQuote(provider=self._provider.name, model=self._model, provider_type=self._provider.provider)

    async def dispatch(self) -> DecisionOutcome[DecisionResponse]:
        if self._provider is None:
            msg = "dispatch() before resolve()"
            raise RuntimeError(msg)
        body = decision_body(self._request, self._model)
        try:
            result = DecisionResponse.model_validate(await request_decision(self._provider, body))
        except DecisionProviderError as exc:
            raise DecisionCallError(
                str(exc),
                logged_status=UpstreamFailure(exc).logged_status,
                response=decision_status_error(exc.status_code),
            ) from exc
        except ValidationError as exc:
            # The error's own text quotes the upstream body, so only its size is kept.
            detail = f"{self._provider.provider} decisions returned an answer with {exc.error_count()} invalid field(s)"
            unreadable = HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail=PASSTHROUGH_PROVIDER_ERROR_DETAIL
            )
            raise DecisionCallError(detail, logged_status=status.HTTP_502_BAD_GATEWAY, response=unreadable) from exc
        usage = result.usage
        return DecisionOutcome(
            result=result,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            charge=reported_charge(result),
        )


async def run_decision(
    *,
    raw_request: Request,
    response: Response,
    auth_result: tuple[APIKey | None, bool],
    db: AsyncSession,
    config: GatewayConfig,
    log_writer: LogWriter,
    billing: BillingPort,
    budgets: BudgetService,
    selector: str,
    user: str | None,
    prompt_chars: int,
    default_output_tokens: int,
    call: DecisionCall[ResultT],
) -> DecisionSettled[ResultT]:
    """A decision is answered by whatever ``call`` resolves to, so run_passthrough cannot resolve it
    against the any-llm provider instances.
    """
    started_at = time.monotonic()
    request_id = str(uuid.uuid4())
    set_request_id(raw_request, response, request_id)
    api_key, _ = auth_result
    api_key_id = api_key.id if api_key else None
    budget_exempt = api_key is not None and api_key.exclude_from_budget
    workspace_id = await resolve_workspace_id(db, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)

    # A service key's limit is its owner's, shared by every end user it names, so the bucket is
    # charged before the end user is resolved.
    end_user_named = names_end_user(api_key, user)
    if end_user_named and api_key is not None:
        rate_limit_info = await check_rate_limit(raw_request, str(api_key.user_id))
    try:
        user_id, end_user_budget_id = await resolve_passthrough_billed_user(
            raw_request, auth_result, user, budgets=budgets, reject_mismatch=config.reject_user_mismatch
        )
    except HTTPException as exc:
        await _log_early_rejection(
            exc,
            raw_request=raw_request,
            api_key=api_key,
            api_key_id=api_key_id,
            db=db,
            log_writer=log_writer,
            model=selector,
            endpoint=DECISIONS_ENDPOINT,
            started_at=started_at,
            request_id=request_id,
        )
        raise

    if not end_user_named:
        rate_limit_info = await check_rate_limit(raw_request, user_id)
    if end_user_budget_id is not None:
        response.headers[END_USER_BUDGET_HEADER] = end_user_budget_id

    log_rejection = _rejection_logger(
        db=db,
        log_writer=log_writer,
        api_key_id=api_key_id,
        user_id=user_id,
        requested_model=selector,
        endpoint=DECISIONS_ENDPOINT,
        started_at=started_at,
        request_id=request_id,
    )

    try:
        quote = call.resolve()
    except DecisionUnavailableError as exc:
        await log_rejection(str(exc), row_model=selector, row_provider=None, status_code=400)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    provider_name, model = quote.provider, quote.model
    # The allow-list and pricing rows are checked against the quoted label, which a bound
    # recommender may answer with in place of the selector.
    quoted = f"{provider_name}:{model}"

    key_allowlist = await resolve_request_allowlist(db, api_key)
    if key_allowlist is not None and not is_model_allowed(key_allowlist, quoted):
        not_allowed_detail = model_not_allowed_detail(quoted)
        await log_rejection(
            not_allowed_detail,
            row_model=model,
            row_provider=provider_name,
            status_code=403,
            error_code=MODEL_NOT_ALLOWED,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=not_allowed_detail,
            headers=error_headers(MODEL_NOT_ALLOWED),
        )
    await load_request_provider_filter(db, organization_id, workspace_id)
    upstream = quote.served_by or provider_name
    filtered = provider_filter_refusal(
        workspace_id,
        names=filter_names_of(upstream, quote.provider_type),
        implementation=quote.provider_type or upstream,
        # A label says nothing about who made the model behind it.
        model=quote.served_model if quote.served_by is not None else model,
    )
    if filtered is not None:
        is_label = quote.served_by is not None
        filtered_detail = provider_filtered_detail(quoted, filtered, through_alias=is_label, is_label=is_label)
        await log_rejection(
            filtered_detail,
            row_model=model,
            row_provider=provider_name,
            status_code=403,
            error_code=PROVIDER_FILTERED,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=filtered_detail,
            headers=error_headers(PROVIDER_FILTERED),
        )
    try:
        gate = await country_gate_for(config, raw_request, db, organization_id, api_key=api_key)
        ensure_provider_country(
            config,
            gate,
            upstream,
            quote.provider_type,
            type_decides=quote.provider_type is not None,
        )
    except CountryNotServedError as exc:
        refused = country_not_supported(exc, quoted)
        await log_rejection(
            str(refused.detail),
            row_model=model,
            row_provider=provider_name,
            status_code=403,
            error_code=error_code_of(refused.headers),
        )
        raise refused from exc

    pricing: ModelPricing | None = None
    if quote.charge is None:
        # A decisions model is not in the community pricing dataset, where a bare-model-name match
        # would be false.
        pricing = await find_model_pricing(
            db,
            provider_name,
            model,
            use_defaults=False,
            organization_id=organization_id,
            deployment_paid=organization_id is not None,
        )
    elif organization_id is None:
        no_organization_detail = _DECISION_NO_ORGANIZATION_DETAIL
        await log_rejection(no_organization_detail, row_model=model, row_provider=provider_name, status_code=402)
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=no_organization_detail)
    estimated = (
        quote.charge
        if quote.charge is not None
        else estimate_cost(
            pricing,
            prompt_chars=prompt_chars,
            max_output_tokens=None,
            default_output_tokens=default_output_tokens,
        )
    )
    reservation: ReservationHandle | None = None
    funding: _Funding | None = None
    # Names the decision's hold and keys its charge, so settling again after an unknown commit
    # outcome releases and charges once.
    call_key = str(uuid.uuid4())
    given_back = False

    async def undo(*, keep_writes: bool = False) -> None:
        """The port commits nothing, so the session is rolled back first and the release lands in
        the refund's commit; one already released lands nothing. ``keep_writes`` commits what the
        port wrote with the refund instead. A failure is logged, never raised, so the caller gets
        what ended the request.
        """
        nonlocal given_back
        if given_back or reservation is None:
            return
        given_back = True
        try:
            if not keep_writes:
                with contextlib.suppress(*DATABASE_IO_ERRORS):
                    await db.rollback()
            try:
                if funding is not None and funding.hold > 0:
                    try:
                        await billing.release_hold(
                            organization_id=funding.organization_id, amount=funding.hold, hold_id=call_key
                        )
                    except BaseException:
                        logger.exception(
                            "The hold of %s on organization %s is still claimed; release it by hand",
                            funding.hold,
                            funding.organization_id,
                        )
                        await db.rollback()
                        raise
            finally:
                await refund_reservation(db, reservation)
        except Exception as exc:
            logger.error(
                "Could not give back a decision's holds: request_id=%s: %s", request_id, describe_port_error(exc)
            )

    def usage_row(**outcome: Any) -> UsageLog:
        return UsageLog(
            id=str(uuid.uuid4()),
            workspace_id=workspace_id,
            api_key_id=api_key_id,
            user_id=user_id,
            timestamp=datetime.now(UTC),
            model=model,
            requested_model=selector,
            provider=provider_name,
            endpoint=DECISIONS_ENDPOINT,
            latency_ms=_elapsed_ms(started_at),
            counts_toward_budget=not budget_exempt,
            deployment_paid=funding is not None,
            request_group_id=request_id,
            **outcome,
        )

    async def admission_failed(exc: Exception) -> HTTPException:
        nonlocal funding
        logger.error(
            "BillingPort failed to admit a decision: organization=%s: %s", organization_id, describe_port_error(exc)
        )
        # A hold the port failed to place goes with the rollback.
        funding = None
        await _finish_or_cancel(undo())
        await log_rejection(
            FUNDS_CHECK_UNAVAILABLE_DETAIL, row_model=model, row_provider=provider_name, status_code=503
        )
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL)

    async def reserve() -> None:
        nonlocal reservation
        reservation = await reserve_budget(
            db,
            user_id,
            estimated,
            estimated_tokens=estimate_tokens(
                prompt_chars=prompt_chars,
                max_output_tokens=None,
                default_output_tokens=default_output_tokens,
            ),
            # Not the selector: ``model`` only drives reserve_budget's free-model shortcut, which
            # splits it through any-llm.
            model=None,
            strategy=config.budget_strategy,
            counts_toward_budget=not budget_exempt,
            scope=BudgetScopeRequest(api_key=api_key, provider_instance=provider_name),
            organization_id=organization_id,
        )

    # Whatever ends the request before the provider answered gives every hold back.
    try:
        try:
            # Shielded, so a hold it takes is never left without a handle.
            await run_to_completion(reserve())
        except HTTPException as exc:
            # An unknown user's 404 cannot satisfy usage_logs.user_id's foreign key.
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                await log_rejection(
                    str(exc.detail),
                    row_model=model,
                    row_provider=provider_name,
                    status_code=exc.status_code,
                    error_code=error_code_of(exc.headers),
                    error_reason=error_reason_of(exc.headers),
                )
            raise
        if (
            quote.charge is None
            and not budget_exempt
            and pricing_required_but_missing(pricing, require_pricing=config.require_pricing)
        ):
            await _finish_or_cancel(undo())
            no_pricing_detail = no_pricing_error_detail(quoted)
            logger.warning(
                "Rejected a request for model '%s' with 402: no pricing is configured and require_pricing is on", quoted
            )
            await log_rejection(
                no_pricing_detail,
                row_model=model,
                row_provider=provider_name,
                status_code=402,
                error_code=PRICING_REQUIRED,
            )
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=no_pricing_detail,
                headers=error_headers(PRICING_REQUIRED),
            )

        if quote.charge is not None and organization_id is not None:
            funding = _Funding(organization_id=organization_id, hold=quote.charge)
            try:
                # A port refuses a hold of nothing, which a router priced at zero quotes.
                if funding.hold > 0:
                    await billing.hold(organization_id=funding.organization_id, amount=funding.hold, hold_id=call_key)
            except InsufficientFundsError as exc:
                funding = None
                await _finish_or_cancel(undo(keep_writes=True))
                await log_rejection(
                    exc.public_message,
                    row_model=model,
                    row_provider=provider_name,
                    status_code=402,
                    error_code=INSUFFICIENT_FUNDS,
                    error_reason=exc.reason,
                )
                raise HTTPException(
                    status_code=status.HTTP_402_PAYMENT_REQUIRED,
                    detail=exc.public_message,
                    headers=exc.refusal_headers(),
                ) from exc
            except Exception as exc:
                raise await admission_failed(exc) from exc
        elif organization_id is not None:
            funding = _Funding(organization_id=organization_id, hold=max(estimated, ZERO), bounded=False)
            try:
                await billing.apply_due_credit(organization_id=organization_id)
                await billing.require_funds_on_deposit(
                    organization_id=organization_id,
                    billed=None,
                    tools=frozenset(),
                    actor_user_id=actor_user_id_for(user_id),
                    api_key_id=api_key_id,
                )
                if funding.hold > 0:
                    await billing.hold(organization_id=organization_id, amount=funding.hold, hold_id=call_key)
            except InsufficientFundsError as exc:
                funding = None
                await _finish_or_cancel(undo(keep_writes=True))
                await log_rejection(
                    exc.public_message,
                    row_model=model,
                    row_provider=provider_name,
                    status_code=402,
                    error_code=INSUFFICIENT_FUNDS,
                    error_reason=exc.reason,
                )
                raise HTTPException(
                    status_code=status.HTTP_402_PAYMENT_REQUIRED,
                    detail=exc.public_message,
                    headers=exc.refusal_headers(),
                ) from exc
            except Exception as exc:
                raise await admission_failed(exc) from exc

        if not await release_session(db) and funding is not None and funding.hold > 0:
            # A commit that raised may still have landed, so the hold is ended by its name either way.
            logger.error(
                "Could not commit a decision's hold: organization=%s request_id=%s", funding.organization_id, request_id
            )
            await _finish_or_cancel(undo())
            await log_rejection(
                FUNDS_CHECK_UNAVAILABLE_DETAIL, row_model=model, row_provider=provider_name, status_code=503
            )
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL)
        track_request(
            raw_request,
            endpoint=DECISIONS_ENDPOINT,
            model=model,
            provider=provider_name,
            user_id=user_id,
            api_key_id=api_key_id,
        )

        try:
            outcome = await call.dispatch()
        except DecisionCallError as exc:
            failed_row = usage_row(
                status="error", error_message=stored_error_message(str(exc)), status_code=exc.logged_status
            )

            async def record_and_undo() -> None:
                try:
                    await log_writer.put(failed_row)
                finally:
                    await undo()

            await run_to_completion(record_and_undo())
            logger.error("Decision failed for %s:%s: %s", provider_name, model, exc)
            raise exc.response from exc
    except BaseException:
        await _finish_or_cancel(undo())
        raise

    # Set once the writer has the row, so settling again never publishes a second priced one.
    published = False

    async def settle(row: UsageLog, cost: Decimal | None) -> None:
        """The release and charge land once however often it runs, keyed by ``call_key``; a request
        with no reservation row has its spend counted again.
        """
        nonlocal published
        assert reservation is not None
        if funding is not None:
            if funding.hold > 0:
                await billing.release_hold(
                    organization_id=funding.organization_id, amount=funding.hold, hold_id=call_key
                )
            if cost is None:
                logger.warning(
                    "Decision on %s:%s settled with no price; organization %s is not charged (request_id=%s)",
                    provider_name,
                    model,
                    funding.organization_id,
                    request_id,
                )
            await billing.charge(
                organization_id=funding.organization_id,
                amount=cost if cost is not None else ZERO,
                billed=None,
                tools=NO_TOOLS,
                description=f"{provider_name}:{model}",
                api_key_id=api_key_id,
                idempotency_key=call_key,
            )
        if not published:
            published = await log_writer.put(row)
        await reconcile_reservation(
            db,
            reservation,
            cost if cost is not None else ZERO,
            actual_tokens=outcome.input_tokens + outcome.output_tokens,
        )

    try:
        row = usage_row(
            status="success",
            prompt_tokens=outcome.input_tokens,
            completion_tokens=outcome.output_tokens,
            total_tokens=outcome.input_tokens + outcome.output_tokens,
        )
        cost: Decimal | None = None
        if pricing is not None:
            applied = apply_rules(pricing, PriceFacts(context=outcome.input_tokens, at=request_started(row)))
            cost, row.billing_meters, lines = price_billable_usage(
                applied.rate,
                billable_usage(
                    input_tokens=outcome.input_tokens, output_tokens=outcome.output_tokens, cache_tokens_included=True
                ),
            )
            row.pricing_breakdown = applied.explain(lines)
        elif outcome.charge is not None:
            cost = outcome.charge
        elif quote.charge is not None:
            cost = quote.charge
        row.cost = cost
        if funding is not None and funding.bounded:
            # The port bounds a charge by its hold, so a figure past the quote is charged as the quote.
            if cost is not None and cost > funding.hold:
                logger.warning(
                    "%s:%s reported a charge of %s above its quote of %s", provider_name, model, cost, funding.hold
                )
            cost = funding.hold if cost is None else min(cost, funding.hold)
            row.cost = cost
    except BaseException:
        await _finish_or_cancel(undo())
        raise

    async def settle_served() -> None:
        try:
            await settle(row, cost)
        except Exception as exc:
            # The provider billed the call, so it is settled again rather than undone; a commit that
            # landed before raising makes the second land nothing.
            logger.error(
                "Settling a served decision on %s:%s failed (%s); settling it again",
                provider_name,
                model,
                type(exc).__name__,
            )
            try:
                await db.rollback()
                await settle(row, cost)
            except BaseException as retry_error:
                logger.error(
                    "Charge for %s:%s failed after the call was served; it goes unanswered: %s",
                    provider_name,
                    model,
                    describe_database_error(retry_error)
                    if isinstance(retry_error, DATABASE_ERRORS)
                    else type(retry_error).__name__,
                )
                await undo()
                raise
        except BaseException:
            await undo()
            raise

    # A cancellation waits for the charge, since undoing it here would refund a call the provider billed.
    await run_to_completion(settle_served())

    if rate_limit_info:
        for header, value in rate_limit_headers(rate_limit_info).items():
            response.headers[header] = value
    return DecisionSettled(
        result=outcome.result, request_id=request_id, workspace_id=workspace_id, user_id=user_id, cost=cost
    )


@dataclass(frozen=True)
class DecisionScaffold:
    db: AsyncSession
    config: GatewayConfig
    log_writer: LogWriter
    billing: BillingPort
    budgets: BudgetService

    async def run(
        self,
        *,
        raw_request: Request,
        response: Response,
        request: DecisionRequest,
        auth_result: tuple[APIKey | None, bool],
    ) -> DecisionResponse:
        call = SelectorDecision(self.config, request)
        settled = await self.run_call(
            raw_request=raw_request,
            response=response,
            auth_result=auth_result,
            selector=request.model,
            user=request.user,
            prompt_chars=call.prompt_chars,
            default_output_tokens=call.default_output_tokens,
            call=call,
        )
        return settled.result

    async def run_call(
        self,
        *,
        raw_request: Request,
        response: Response,
        auth_result: tuple[APIKey | None, bool],
        selector: str,
        user: str | None,
        prompt_chars: int,
        default_output_tokens: int,
        call: DecisionCall[ResultT],
    ) -> DecisionSettled[ResultT]:
        return await run_decision(
            raw_request=raw_request,
            response=response,
            auth_result=auth_result,
            db=self.db,
            config=self.config,
            log_writer=self.log_writer,
            billing=self.billing,
            budgets=self.budgets,
            selector=selector,
            user=user,
            prompt_chars=prompt_chars,
            default_output_tokens=default_output_tokens,
            call=call,
        )


def get_decision_scaffold(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    container: ContainerDep,
    budgets: BudgetServiceDep,
) -> DecisionScaffold:
    """The billing port is resolved on the request's own session so a deployment-paid call's wallet
    entries land in its usage row's transaction.
    """
    return DecisionScaffold(
        db=db,
        config=config,
        log_writer=log_writer,
        billing=container.resolve(BillingPort, db),
        budgets=budgets,
    )
