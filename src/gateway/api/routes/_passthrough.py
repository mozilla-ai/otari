"""Shared request scaffold for the pass-through provider routes.

The pass-through endpoints (audio, images, embeddings, moderations, rerank)
follow one scaffold: resolve the billed user, rate limit, resolve the provider
selector, reserve budget, call the provider, write a usage log, and reconcile
(success) or refund (failure) the reservation. :func:`run_passthrough` owns
that scaffold; each route supplies only its endpoint-specific pieces: the budget
estimate, the provider call, and its ``PassthroughBilling``, which says what the
result reports. The pricing domain prices that report; no route prices itself.

Provider failures are classified by :class:`UpstreamFailure`, the classifier the
chat, messages, and responses routes use, so a provider's refusal of the
caller's request (an upstream 400 or 404, an operation or parameter the provider
does not support) answers with the same 4xx and redacted detail there, a
missing or rejected credential with a 424, and an upstream outage with a 502
whose detail is fixed. The usage log's ``error_message`` gets the provider
message through the same redaction, because every member of the workspace can
read it.

Every row this scaffold writes comes from one of two places: ``_usage_row`` for
the outcomes of an attempted provider call (success, provider error), and the
shared ``log_gateway_rejection`` for requests the gateway refused before ever
calling a provider, which the chat/messages/responses pipeline uses too so both
scaffolds record a rejection identically.
"""

from __future__ import annotations

import asyncio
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
    log_gateway_rejection,
    request_started,
    throttle_early_rejection,
)
from gateway.api.routes._policy_model_access import model_access_check, policy_only_error
from gateway.core.config import END_USER_BUDGET_HEADER, REQUEST_ID_HEADER, GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import (
    INSUFFICIENT_FUNDS,
    MODEL_NOT_ALLOWED,
    PRICING_REQUIRED,
    PROVIDER_CREDENTIAL_REJECTED,
    USER_MISMATCH,
    RefusalException,
    body_fields_of,
    error_code_of,
    error_headers,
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
from gateway.rate_limit import check_rate_limit, rate_limit_headers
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
from gateway.services.catalog import hide_alias_target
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
    missing_credential,
    org_key_slug_provider,
    require_declared_credential,
    resolve_provider_selector,
)
from gateway.services.providers import (
    CountryGate,
    CountryNotServedError,
    UnknownHostedUpstreamError,
    ensure_provider_country,
    hosted_implementation,
    serve_on_hosted_provider,
    unpriced_model_refusal,
)
from gateway.services.upstream_redaction import PASSTHROUGH_PROVIDER_ERROR_DETAIL, stored_error_message
from gateway.services.workspace_scope import organization_for_workspace_id, resolve_workspace_id

ResultT = TypeVar("ResultT")


def provider_call_failure(exc: Exception) -> HTTPException:
    """The answer to a failed provider call on a job's lifecycle.

    A rejected credential is a 424. Any failure the classifier can name (a
    rejected request, a rate limit, a timeout) answers with its mapped status
    and detail, as on the completion routes, so a caller corrects a request or
    backs off rather than reading a 502. Anything else is a 502.
    """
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


def parse_provider(provider: str) -> LLMProvider:
    """Parse a provider string into an LLMProvider enum, raising 400 on invalid values."""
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
) -> tuple[LLMProvider, dict[str, Any], bool]:
    """Resolve a provider named on its own into (implementation, kwargs, deployment-paid).

    ``provider`` is a configured instance name (resolved to its ``provider_type``
    with the instance's credentials), a hosted provider's name, or a real
    any-llm provider: what a job's creation echoed back as its ``provider``.
    ``workspace_id`` reaches ``get_provider_kwargs`` unchanged, consulted only
    when ``provider`` names no configured instance, so a job created against an
    organization key stays reachable by every later call on it. A lifecycle
    call passes the job's own stored workspace, not necessarily the caller's,
    so credentials resolve from the organization that created the job even for
    a master-key or cross-workspace call. A provider nothing declared is served
    on the deployment's own credential where one serves it, as the creation
    was. ``country_gate`` holds the call to the countries the provider serves,
    as it held the creation; ``None`` holds nothing, for a worker settling a job
    its creation already gated.
    """
    try:
        ensure_provider_country(config, country_gate, provider)
    except CountryNotServedError as exc:
        raise country_not_supported(exc.gate, provider, noun="Provider") from exc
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
        )
    except HostedAccessDeniedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=model_not_allowed_detail(provider),
            headers=error_headers(MODEL_NOT_ALLOWED),
        ) from exc
    except CountryNotServedError as exc:
        raise country_not_supported(exc.gate, provider, noun="Provider") from exc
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
    """The 502 for a port that failed to resolve a credential, logged by class: its message may carry a row."""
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
    """The billed user, and the end user's budget when a service key named one of its owner's end users.

    A service key is not governed by ``reject_user_mismatch``: anyone but its own
    user names one of its owner's end users, which is found or created here on the
    budget ``Otari-End-User-Budget`` names when it is new, as a completion request
    does. A request naming that budget without naming an end user is refused.
    Any other request is billed as :func:`resolve_passthrough_user_id` says.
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
    """Resolve the billed user with the standard pass-through error responses."""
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
    """A successful pass-through provider call plus response metadata."""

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


# How long a deployment-paid call's hold may stay claimed: past any call this scaffold makes.
CALL_HOLD = timedelta(minutes=15)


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
) -> PassthroughOutcome[ResultT]:
    """Run the shared pass-through scaffold around a single provider call.

    ``price_facts`` is what the request says about itself that a price's rules
    ask (an image's size and quality); the result settles at the rules it meets.

    Steps: resolve the billed user (honoring ``config.reject_user_mismatch``),
    rate limit, resolve the provider selector, look up pricing, reserve the
    estimated cost, invoke ``call_provider``, write the usage log, and
    reconcile (success) or refund (failure) the reservation.

    Args:
        endpoint: Path recorded on usage log rows (e.g. ``"/v1/embeddings"``).
        raw_request: Incoming request, used for rate limiting.
        response: When given, the request id and rate-limit headers are set on
            it. Routes that return their own response object pass ``None`` and
            read ``PassthroughOutcome.headers`` instead.
        auth_result: The ``verify_api_key_or_master_key`` dependency result.
        model: The raw request selector; used for the reservation and error
            text, while the resolved short name reaches the provider and logs.
        user: The request's ``user`` field, if any.
        budgets: The request's budget service, which finds or creates the end
            user a service key named.
        call_provider: Awaits the provider call for the resolved selector. An
            ``HTTPException`` or a domain error (a ``TenancyError``, which
            carries its own status) raised here, such as an upload size check,
            refunds the reservation and propagates unchanged.
        lookup_pricing: Whether to resolve :class:`ModelPricing` for the model.
        pricing_use_defaults: Whether the pricing lookup may fall back to the
            models.dev catalog, which prices each slot in its own unit.
        estimate: Maps the pricing row to the reservation estimate in USD.
            Defaults to zero, which still enforces per-user state (user exists,
            not blocked, not already over budget).
        enforce_require_pricing: When True and ``config.require_pricing`` is
            set, reject unpriced models with 402. The check runs after the
            reservation (so its 404/403 rejections take precedence) and the
            reservation is refunded before raising. Honored only on the
            resolve-first path: a ``reserve_before_resolve`` route resolves
            pricing after its reservation and skips this gate, so setting both
            silently serves an unpriced model. No route sets both today.
        billing: How the endpoint is billed: what its result reports and
            measures, which the pricing domain prices at the rate found under
            the slot the endpoint bills under. An attempt no rate prices is
            recorded with no cost.
        map_provider_error: Route-specific provider-exception mapping checked
            before the shared classification (the error log and refund happen
            either way).
        refuse_model: Route-specific refusal of the model a request resolved
            to, checked after every gate and before the provider is called.
            The refusal is recorded and the reservation refunded, as for a
            gate's own.
        refuse_unpriced: Route-specific refusal of the rate found for the
            model, checked after ``refuse_model`` with the rate a hosted
            dispatch settles at. For an endpoint priced from the rates block
            rather than through a meter, which the ``require_pricing`` gate
            cannot check.
        request_params: The names of the request fields the caller set. A
            provider SDK refusing one of them as an unexpected keyword answers
            400 naming it; any other unexpected keyword stays a 502.
        reserve_before_resolve: Preserve the audio routes' historical ordering,
            reserving budget before the selector is resolved. Routes that need
            pricing resolve first (the pricing key is the resolved instance).
        relabel: Rewrite the result's ``model`` field to the configured alias
            the caller used, so responses do not echo the aliased target.
        keep_hold: For a call whose cost is charged after it returns (a video
            job): how long the deployment-paid hold on its estimate lasts. The
            hold then outlives a successful call, in ``PassthroughOutcome.held``,
            for the caller to end when it charges the job. Otherwise the hold
            ends with the call.
        on_served: Work that must land with the answer, run under its own shield
            once the settle has committed, with the outcome it settled. A caller
            whose record is what a later read needs to find the job (a video
            start) passes one, so a task cancelled after the answer is recorded,
            not lost with the request. It runs only once the request is settled,
            and its failure is the caller's to report rather than a settlement's
            to make good.

    Returns:
        The provider result plus the resolved selector and rate-limit headers.
    """
    # Sent on the answer, refusals included, and stamped as every row's
    # `request_group_id`, as the completion pipeline does.
    request_id = str(uuid.uuid4())
    set_request_id(raw_request, response, request_id)
    unavailable_model_reporter = get_unavailable_model_reporter(raw_request)
    # Anchor request latency at the earliest point in the scaffold (monotonic,
    # so it is immune to wall-clock steps); recorded on the usage log below.
    started_at = time.monotonic()
    api_key, is_master_key = auth_result
    api_key_id = api_key.id if api_key else None
    # Zero I/O for a keyed request (see `_pipeline.resolve_request_context`'s
    # equivalent comment); only a master-key request pays a lookup. Fixed for
    # the whole request, so this also becomes the usage row's workspace below.
    workspace_id = await resolve_workspace_id(db, api_key)
    # Derived from the workspace already resolved above, not via
    # `organization_for_key_id` (which would re-derive the same workspace from
    # `api_key_id` internally): a master-key request's workspace lookup is
    # deliberately never memoized, so re-deriving it here would pay that cost
    # twice for one request. Decides both what the model costs and whether the
    # free-model shortcut applies.
    organization_id = await organization_for_workspace_id(db, workspace_id)
    # A key flagged exclude_from_budget logs cost but is never reserved or folded
    # into users.spend. Threaded through the reservation handle (so reconcile skips
    # the spend write) and stamped on the usage row.
    budget_exempt = api_key is not None and api_key.exclude_from_budget

    # A service key's limit is its owner's, shared by every end user it names, so
    # the bucket is charged before the end user is resolved, as a completion
    # request charges it (`_pipeline.py`), and never the end user's in its place.
    end_user_named = names_end_user(api_key, user)
    if end_user_named and api_key is not None:
        rate_limit_info = await check_rate_limit(raw_request, str(api_key.user_id))
    try:
        user_id, end_user_budget_id = await resolve_passthrough_billed_user(
            raw_request, auth_result, user, budgets=budgets, reject_mismatch=config.reject_user_mismatch
        )
    except HTTPException as exc:
        # Only the user/key mismatch (403) has a user to attribute the drop to;
        # see log_gateway_rejection for the rejections that deliberately do not
        # log. Like its counterpart in the pipeline, this row carries the raw
        # selector and no provider: nothing is resolved this early, and resolving
        # purely to shape a log row is not worth it on a refusal path.
        # Also like its counterpart, this gate precedes check_rate_limit, so the
        # write is charged to the key's own bucket and skipped once throttled
        # (see throttle_early_rejection). The response stays 403.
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
                endpoint=endpoint,
                detail=str(exc.detail),
                status_code=exc.status_code,
                started_at=started_at,
                request_id=request_id,
            )
        raise

    if not end_user_named:
        rate_limit_info = await check_rate_limit(raw_request, user_id)
    if response is not None and end_user_budget_id is not None:
        response.headers[END_USER_BUDGET_HEADER] = end_user_budget_id
    # After the user and rate-limit checks, so a refused or throttled request
    # pays no adapter read, and before anything is reserved, so a failure or
    # cancellation in that read leaves no hold behind.
    country_gate = await country_gate_for(config, raw_request, db, organization_id, api_key=api_key)

    async def _log_rejection(
        detail: str, *, row_model: str, row_provider: str | None, status_code: int, error_code: str | None = None
    ) -> None:
        """Record a gateway-side rejection of this request.

        Call after refunding the reservation, if one is held; this only writes a
        row (see :func:`log_gateway_rejection`) and never touches the budget.
        ``status_code`` is the status this rejection is about to return, which the
        row keeps so the failure taxonomy can tell a refusal from a provider fault.
        """
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=row_model,
            requested_model=model,
            provider=row_provider,
            endpoint=endpoint,
            detail=detail,
            status_code=status_code,
            started_at=started_at,
            request_id=request_id,
            error_code=error_code,
        )

    async def _reserve(estimated_cost: Decimal, *, row_model: str, row_provider: str | None) -> ReservationHandle:
        """Reserve the estimate, recording a blocked/over-budget refusal.

        ``reserve_budget`` reserves nothing on the paths that raise, so there is
        nothing to refund here. The 404 for an unknown user is left unlogged:
        ``usage_logs.user_id`` is a foreign key to ``users``, so a row naming a
        user that does not exist could not be inserted.
        """
        try:
            return await reserve_budget(
                db,
                user_id,
                estimated_cost,
                model=model,
                strategy=config.budget_strategy,
                counts_toward_budget=not budget_exempt,
                scope=BudgetScopeRequest(api_key=api_key, provider_instance=row_provider),
                organization_id=organization_id,
                # A rate free for text that prices this request on another slot is held to the dollar budget.
                model_is_free=False if estimated_cost > ZERO else None,
            )
        except HTTPException as exc:
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                await _log_rejection(
                    str(exc.detail),
                    row_model=row_model,
                    row_provider=row_provider,
                    status_code=exc.status_code,
                )
            raise

    async def _refuse(
        reservation: ReservationHandle, resolved: ResolvedProvider, status_code: int, detail: str, **headers: str
    ) -> RefusalException:
        """Refund ``reservation``, record the refusal, and return the exception to raise."""
        await refund_reservation(db, reservation)
        await _log_rejection(
            detail,
            row_model=resolved.model,
            row_provider=resolved.instance,
            status_code=status_code,
            error_code=error_code_of(headers),
        )
        return RefusalException(status_code, detail, headers=headers or None)

    async def _serve_hosted(
        resolved: ResolvedProvider, reservation: ReservationHandle, country_gate: CountryGate
    ) -> tuple[ResolvedProvider, DeploymentCharge | None] | None:
        """Serve ``resolved`` on the deployment's own credential where nothing declared serves it.

        Returns the deployment-paid dispatch and what settlement charges it
        through, or ``None`` to dispatch as resolved. Every refusal refunds
        ``reservation`` and is recorded.
        """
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
        except asyncio.CancelledError:
            await refund_reservation(db, reservation)
            raise
        except HostedAccessDeniedError as exc:
            raise await _refuse(
                reservation,
                resolved,
                status.HTTP_403_FORBIDDEN,
                model_not_allowed_detail(model),
                **error_headers(MODEL_NOT_ALLOWED),
            ) from exc
        except CountryNotServedError as exc:
            refused = country_not_supported(exc.gate, model)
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
            raise await _refuse(
                reservation, resolved, status.HTTP_502_BAD_GATEWAY, HOSTED_CREDENTIAL_UNUSABLE_DETAIL
            ) from exc
        if served is None:
            return None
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
                **error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a deployment-paid request: organization=%s: %s",
                organization_id,
                describe_port_error(exc),
            )
            try:
                await db.rollback()
            except DATABASE_ERRORS as rollback_error:
                logger.warning(
                    "Could not roll back a failed funding check: %s", describe_database_error(rollback_error)
                )
            raise await _refuse(
                reservation, served, status.HTTP_503_SERVICE_UNAVAILABLE, FUNDS_CHECK_UNAVAILABLE_DETAIL
            ) from exc
        return served, charge

    def _rate_refusal_detail(selector: str, rate: ModelPricing | None, default: str) -> str:
        """``default``, or the detail naming the unit of ``rate`` where the endpoint says what it bills instead."""
        if rate is None or billing.bills is None:
            return default
        return unbillable_rate_detail(selector, unit=rate.unit or "token", bills=billing.bills)

    async def _hosted_rate(resolved: ResolvedProvider) -> ModelPricing | None:
        """The rate a deployment-hosted dispatch of ``resolved`` settles at, or ``None`` when nothing hosts it.

        Asked before refusing on the rate the organization resolves to, which may
        be its own override under a key it no longer uses, and which prices
        nothing the deployment hosts. The hosted dispatch below resolves and
        judges that rate again, and answers for the refusals the lookup raises
        (an upstream the workspace may not use, a country not served, an
        upstream any-llm lacks), so those are left to it. Anything else, a
        database error among them, propagates once the gate has refunded the hold.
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
        """Refund ``reservation``, record that no rate can bill the request, and return the refusal to raise."""
        await refund_reservation(db, reservation)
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
        # Record the rejection so dropped traffic is visible in the activity
        # log and countable as an error, rather than only reaching the
        # operator as a user complaint. cost stays null: nothing was spent.
        await _log_rejection(
            unpriced.detail,
            row_model=resolved.model,
            row_provider=resolved.instance,
            status_code=unpriced.status_code,
        )
        return HTTPException(
            status_code=unpriced.status_code,
            detail=unpriced.detail,
            headers=error_headers(unpriced.code),
        )

    pricing: ModelPricing | None = None
    # ``pricing`` with where it came from, recorded on the row it prices.
    found_pricing: ResolvedPricing | None = None
    # The gate found no rate it could bill and the hosted lookup that could have
    # answered for the deployment failed, so the hosted dispatch below answers.
    pricing_refusal_deferred = False
    allows_model = await model_access_check(db, config, workspace_id, user_id, model, static_only=True)
    if reserve_before_resolve:
        # Nothing is resolved yet, so a rejection here records the requested
        # selector with no provider.
        reservation = await _reserve(
            estimate(None) if estimate else ZERO,
            row_model=model,
            row_provider=None,
        )
        # The reservation is already held, so refund it before mapping an
        # unresolvable selector to 400; otherwise the estimate leaks.
        try:
            resolved = resolve_provider_selector(config, model, user_id, workspace_id=workspace_id)
        except (ValueError, AnyLLMError) as exc:
            await refund_reservation(db, reservation)
            detail = unresolvable_selector_detail(config, model, user_id, workspace_id=workspace_id)
            await _log_rejection(
                detail,
                row_model=model,
                row_provider=None,
                status_code=status.HTTP_400_BAD_REQUEST,
            )
            _raise_for_unresolvable_model(model, exc, detail=detail)
        if not allows_model(f"{resolved.instance}:{resolved.model}"):
            refusal = policy_only_error()
            raise await _refuse(
                reservation, resolved, refusal.status_code, str(refusal.detail), **(refusal.headers or {})
            )
        if lookup_pricing:
            # Unlike the branch below, the reservation is already held here, so a
            # failed lookup must refund before propagating or the estimate leaks.
            try:
                found_pricing = await resolve_model_pricing(
                    db,
                    resolved.instance,
                    resolved.model,
                    use_defaults=pricing_use_defaults,
                    organization_id=organization_id,
                )
            except Exception:
                # The realistic failure is a DB error, which leaves the session
                # needing a rollback: without one the refund's own UPDATE raises
                # PendingRollbackError, masking this exception and leaking the
                # hold this block exists to release. ``reserve_budget`` already
                # committed, so the rollback discards nothing of its own.
                await db.rollback()
                await refund_reservation(db, reservation)
                raise
            pricing = found_pricing.pricing if found_pricing is not None else None
    else:
        try:
            resolved = resolve_provider_selector(config, model, user_id, workspace_id=workspace_id)
        except (ValueError, AnyLLMError) as exc:
            # Nothing is reserved yet on this branch, so there is no refund to do.
            detail = unresolvable_selector_detail(config, model, user_id, workspace_id=workspace_id)
            await _log_rejection(
                detail,
                row_model=model,
                row_provider=None,
                status_code=status.HTTP_400_BAD_REQUEST,
            )
            _raise_for_unresolvable_model(model, exc, detail=detail)
        if not allows_model(f"{resolved.instance}:{resolved.model}"):
            refusal = policy_only_error()
            await _log_rejection(
                str(refusal.detail),
                row_model=resolved.model,
                row_provider=resolved.instance,
                status_code=refusal.status_code,
            )
            raise refusal
        if lookup_pricing:
            found_pricing = await resolve_model_pricing(
                db,
                resolved.instance,
                resolved.model,
                use_defaults=pricing_use_defaults,
                organization_id=organization_id,
            )
            pricing = found_pricing.pricing if found_pricing is not None else None
        # Reserve first so user/blocked/budget rejections (404/403) precede the
        # missing-pricing rejection (402); refund if we then reject for no pricing.
        reservation = await _reserve(
            estimate(pricing) if estimate else ZERO,
            row_model=resolved.model,
            row_provider=resolved.instance,
        )
        # A budget-exempt key is never debited, so the require_pricing safety gate
        # does not apply: the call proceeds and logs cost=null when unpriced.
        if (
            enforce_require_pricing
            and not budget_exempt
            and config.require_pricing
            and not _can_price(pricing, billing)
        ):
            try:
                hosted_rate = await _hosted_rate(resolved)
            except (HostedAccessDeniedError, CountryNotServedError, UnknownHostedUpstreamError):
                # The hosted dispatch below repeats the lookup and answers for
                # the refusal with the status it owes and the refund, where a
                # refusal over pricing would name the wrong cause.
                pricing_refusal_deferred = True
            except asyncio.CancelledError:
                await refund_reservation(db, reservation)
                raise
            except Exception:
                # As on the reserve-first branch above: a failed read leaves the
                # session needing a rollback, without which the refund's own
                # UPDATE raises PendingRollbackError and the hold leaks.
                await db.rollback()
                await refund_reservation(db, reservation)
                raise
            else:
                if not _can_price(hosted_rate, billing):
                    raise await _refuse_unpriced(resolved, reservation, pricing)

    # Model access control (per-key). The reservation is already taken above (the
    # audio branch reserves before resolve), so refund before rejecting. A key with
    # no list of its own inherits its user's default.
    key_allowlist = await resolve_request_allowlist(db, api_key)
    if key_allowlist is not None and not is_model_allowed(key_allowlist, f"{resolved.instance}:{resolved.model}"):
        await refund_reservation(db, reservation)
        not_allowed_detail = model_not_allowed_detail(model)
        await _log_rejection(
            not_allowed_detail,
            row_model=resolved.model,
            row_provider=resolved.instance,
            status_code=status.HTTP_403_FORBIDDEN,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=not_allowed_detail,
            headers=error_headers(MODEL_NOT_ALLOWED),
        )

    # Organization-scoped model restriction (otari#643): mirrors `_pipeline.py`'s
    # equivalent gate; `organization_key_refusal` decides when it applies.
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
        await refund_reservation(db, reservation)
        await _log_rejection(
            refusal.detail,
            row_model=resolved.model,
            row_provider=resolved.instance,
            status_code=refusal.status_code,
        )
        raise HTTPException(
            status_code=refusal.status_code,
            detail=refusal.detail,
            headers=error_headers(refusal.code),
        )

    try:
        ensure_provider_country(config, country_gate, resolved.instance)
    except CountryNotServedError as exc:
        await refund_reservation(db, reservation)
        refused = country_not_supported(exc.gate, model)
        await _log_rejection(
            str(refused.detail),
            row_model=resolved.model,
            row_provider=resolved.instance,
            status_code=refused.status_code,
        )
        raise refused from exc

    # The last rung of the credential ladder, past every gate on the name the caller wrote.
    deployment_charge: DeploymentCharge | None = None
    # The roster's name for a hosted model, which dispatch replaces with the upstream's.
    hosted_instance: str | None = None
    hosted = await _serve_hosted(resolved, reservation, country_gate)
    if hosted is None and pricing_refusal_deferred:
        # The lookup that failed at the gate found nothing to host this time, so the gate's refusal stands.
        raise await _refuse_unpriced(resolved, reservation, pricing)
    if hosted is not None:
        hosted_instance = resolved.instance
        resolved, deployment_charge = hosted
        if not allows_model(f"{resolved.instance}:{resolved.model}"):
            refusal = policy_only_error()
            raise await _refuse(
                reservation, resolved, refusal.status_code, str(refusal.detail), **(refusal.headers or {})
            )
        if lookup_pricing:
            # Settled at the rate a deployment-paid request settles at, which no
            # organization override reaches.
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
                    "Rejected a request for model '%s' with 402: no pricing is configured and require_pricing is on",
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
                    await increase_reservation(
                        db,
                        reservation,
                        estimate=estimate(pricing),
                        model=f"{resolved.instance}:{resolved.model}",
                        strategy=config.budget_strategy,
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
            reservation, resolved, refused_model.status_code, str(refused_model.detail), **(refused_model.headers or {})
        )
    refused_rate = refuse_unpriced(pricing) if refuse_unpriced is not None else None
    if refused_rate is not None:
        raise await _refuse(
            reservation, resolved, refused_rate.status_code, str(refused_rate.detail), **(refused_rate.headers or {})
        )

    # The estimate is held on the organization's funds, so concurrent calls
    # cannot all pass the deposit gate on the same money.
    held = ZERO
    # Names the call's hold and keys its charge, so a release or a settlement retried
    # after a commit whose outcome is unknown lands once.
    call_key = str(uuid.uuid4())
    if deployment_charge is not None and estimate is not None:
        try:
            held = await deployment_charge.hold(estimate(pricing), lasts=keep_hold or CALL_HOLD, hold_id=call_key)
        except InsufficientFundsError as exc:
            raise await _refuse(
                reservation,
                resolved,
                status.HTTP_402_PAYMENT_REQUIRED,
                exc.public_message,
                **error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to hold a deployment-paid request's estimate: organization=%s: %s",
                deployment_charge.organization_id,
                describe_port_error(exc),
            )
            await db.rollback()
            raise await _refuse(
                reservation, resolved, status.HTTP_503_SERVICE_UNAVAILABLE, FUNDS_CHECK_UNAVAILABLE_DETAIL
            ) from exc

    async def _end_hold() -> None:
        """End the call's hold before the commit that settles it. One that cannot be ended lapses."""
        nonlocal held
        if deployment_charge is None or held <= 0:
            return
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

    # Already resolved above (needed there for organization-scoped provider
    # credentials); reused here rather than re-derived, since it is fixed for
    # the whole request either way.
    usage_workspace_id = workspace_id

    def _usage_row(row_status: str, **outcome: Any) -> UsageLog:
        """Build this request's usage row, varying only the outcome columns.

        The identity and attribution columns are identical for every outcome, so
        they live here once: a new column is added in one place rather than at
        each of the call sites below.
        """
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

    # Every gate has passed and the provider is about to be called, so the request
    # is genuinely in flight from here until its response has been sent. Registered
    # for the same reason as on the chat/messages/responses path, and it matters as
    # much: an image generation routinely runs longer than a completion, and until
    # it settles the activity log has nothing to show for it. The entry is dropped
    # by InFlightMiddleware, not here.
    #
    # The upstream call starts here, and these endpoints held their connection
    # across it exactly as the completion routes did: the allow-list read above
    # is the last statement on the request session and nothing commits it. An
    # image generation or a long transcription outlasts a completion, so this
    # path reaches the pool ceiling sooner rather than later.
    if not await release_session(db) and held > 0:
        # A commit that raised may still have landed, so the hold is ended by its name either way.
        logger.error(
            "Could not commit a deployment-paid call's hold: organization=%s request_id=%s",
            deployment_charge.organization_id if deployment_charge is not None else None,
            request_id,
        )
        await _end_hold()
        raise await _refuse(reservation, resolved, status.HTTP_503_SERVICE_UNAVAILABLE, FUNDS_CHECK_UNAVAILABLE_DETAIL)

    track_request(
        raw_request,
        endpoint=endpoint,
        # The same pair `_usage_row` stamps, so the row does not appear to change
        # model when it settles.
        model=resolved.model,
        provider=resolved.instance,
        user_id=user_id,
        api_key_id=api_key_id,
    )

    served = False
    cost: Decimal | None = None
    # A call billed when its job completes keeps its hold on the job record instead.
    billed_on_completion = billing.bills_on_completion

    async def release_and_refund() -> None:
        """Give back the deployment's hold, then the reservation, in the refund's commit."""
        await _end_hold()
        await refund_reservation(db, reservation)

    try:
        require_declared_credential(config, resolved.instance, resolved.provider, resolved.kwargs)
        result = await call_provider(resolved)
        served = True

    except (HTTPException, TenancyError):
        # Nothing was served, so nothing is owed. Shielded like the cancellation below, so a task
        # cancelled between the two writes does not keep the hold it was about to give back; the
        # refusal is raised again once both have landed.
        try:
            await run_to_completion(release_and_refund())
        except asyncio.CancelledError:
            # A refusal raised from inside a cancelled scope carries that cancellation. It is the
            # caller's to act on, and the refund it shielded has landed, so only the refusal goes.
            pass
        except Exception as refund_error:
            logger.error(
                "Could not refund reservation %s for a refused request (%s); its hold waits for the sweep",
                reservation.reservation_id,
                describe_port_error(refund_error),
            )
        raise
    except asyncio.CancelledError:
        # A task cancelled during the provider call (a shutdown or a cancelled scope; the ASGI
        # server does not cancel a request when its socket closes) was never served, so its hold
        # goes back here. ``CancelledError`` is a ``BaseException`` and never reaches the handler
        # below.
        try:
            await run_to_completion(release_and_refund())
        except asyncio.CancelledError:
            # Refunding is shielded from this cancellation, so one raised from it is the
            # cancellation arriving again, not a failure of the refund.
            pass
        except Exception as refund_error:
            # Nothing was served, so nothing is owed: the hold stays for the sweep rather than
            # being recorded as spend.
            logger.error(
                "Could not refund reservation %s after a cancelled request before the provider answered (%s); "
                "its hold waits for the sweep",
                reservation.reservation_id,
                describe_port_error(refund_error),
            )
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
            """Nothing was served, so the hold goes back with the reservation, not to a charge."""
            await _put_usage_row(log_writer, failed_row, reservation)
            await _end_hold()
            await refund_reservation(db, reservation)

        # Shielded like the cancellation branch: a task cancelled mid-refund must not strand the hold.
        await run_to_completion(record_failure_and_refund())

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

    # The provider was paid for this one, so the request settles at what its answer priced and
    # never refunds a hold the provider's bill kept. Every step from the answer to the commit runs
    # through the shield below, so a task cancelled while it runs cannot cut one off, and a step
    # that fails outright records what the request owed instead of leaving the spend for the
    # sweep. The session closes when this returns, so whatever is still unwritten would go with
    # it. A socket that closes is not a cancellation: under the ASGI server these routes run to
    # the end of the settle either way, and this shield covers a shutdown or a cancelled scope.
    reported: ReportedUsage | None = None
    charge: UsageCharge | None = None
    # Whether the request's own row is in the log, which the failure path must not double.
    row_written = False
    # Whether the answer was priced, which a row written without a cost cannot say on its own.
    priced = False
    # What the call holds before the settle ends it, restored so the fallback can end it again.
    call_hold = held
    dropped: asyncio.CancelledError | None = None
    settlement_failure: Exception | None = None

    def settled_tokens() -> int:
        """The measured total, so a token ceiling counts a request these paths hold no token estimate for."""
        return max(reported.total_tokens or 0, 0) if reported is not None else 0

    async def settle_served(owed: Decimal | None) -> None:
        """Charge the deployment for the answer at ``owed`` and settle the reservation at it.

        Both land in the request's transaction and ahead of its one commit, so the charge and the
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
        """Charge the deployment what a failed settle's rollback undid, beside the settle that replaces it.

        The first charge went inside a savepoint of the transaction the failure rolled back, so
        nothing of it landed, and the organization would pay nothing for a call the deployment
        paid for. This one is written on the session the fallback starts and committed with the
        spend it settles beside, under the call's key, so an adapter that already holds the key
        charges nothing twice.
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
        """End the call's hold again, once the failed settle's rollback has undone the first release.

        ``_end_hold`` released the hold inside a savepoint of the transaction the failure rolled
        back, so that release went with it. The fallback owes the same release, written on the
        session it settles on and committed with it. A release of a hold the adapter no longer
        holds lands nothing, so a rollback that did not undo the first one releases once.
        """
        nonlocal held
        if call_hold <= 0:
            return
        held = call_hold
        await _end_hold()

    async def settle_answer() -> None:
        """Price the answer, record it, end its hold, charge the deployment and settle the reservation."""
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
        # A sick writer must not turn a served request into a failed one, or stop its settle:
        # the row is the log of the answer, the charge is what the answer owes.
        row_written = await _put_usage_row(log_writer, row, reservation)
        # A call billed when its job completes keeps its hold for the job, which ends it when it
        # charges; every other call ends its hold on the way to the settle that releases it.
        if keep_hold is None:
            await _end_hold()
        await settle_served(cost)

    async def run_on_served() -> None:
        """Record what the caller needs once the answer has settled, inside the same shield.

        Its failure is the caller's, not a settlement's, so it is raised past the fallback that
        handles a failed settle: a job the gateway cannot find again must not be handed out as
        started, and the fallback would otherwise answer it as served.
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
        # What the deployment is charged, which is not always what the user owes. A budget-exempt
        # key or a user with no budget holds nothing, so ``_owed`` is zero there while the
        # organization still owes the call the deployment paid for. A call billed when its job
        # completes owes nothing here either: its job folds the actual cost into the owner's spend
        # when it is charged, so counting an estimate as well would take it twice. A request
        # served on the caller's own credential charges the deployment nothing, so it owes nothing.
        # A price that ran and answered no cost owes nothing on either leg, as the normal path
        # settles it, and the estimate it was admitted on is not a substitute for a price.
        charge_here = (
            None
            if deployment_charge is None or keep_hold is not None
            else ZERO
            if priced and cost is None
            else _deployment_owed(reservation, cost, call_hold, estimate, pricing)
        )
        # The budget leg settles at what it would have settled at on the normal path. An exempt
        # key adds no user spend, a job billed on completion settles here at zero, and an answer
        # the price could not price settles at zero too, as ``amount_due`` answers ``None``.
        owed_here = ZERO if keep_hold is not None or (priced and cost is None) else _owed(reservation, cost)
        try:
            settled = await _record_what_was_owed(
                db,
                reservation,
                cost=owed_here,
                tokens=settled_tokens(),
                # A job billed when it completes keeps its hold for the job, which records it and
                # ends the hold when it charges or fails; every other served call is charged and
                # released again beside its settle.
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
            # The settle failed before the answer's row went in, so the request lands one here, and
            # a served request is in the log either way. A settle that settled still lands a
            # success row: the caller is answered the call it paid for, so the log must not show an
            # error beside it. Its cost is what the caller was charged: the deployment's charge
            # where it served the call, the user's own spend otherwise, which are the same figure
            # once the request was priced. A job billed on completion leaves it unpriced, as the
            # normal path does, because the job records what it cost when it is charged.
            if settled:
                row = _usage_row(
                    "success",
                    cost=charge_here if deployment_charge is not None else owed_here or None,
                )
                if priced and cost is None:
                    # The rate priced the answer at no cost, so the row carries none, as the
                    # normal path's does, rather than the estimate the recovery settled at.
                    row.cost = None
                    row.calculated_at = None
            else:
                row = _usage_row(
                    "error",
                    # A fixed message: the failure is a settlement's own, and its text can carry
                    # row data or a credential from the database error under it. The log line
                    # above names the failure by kind for an operator.
                    error_message=PASSTHROUGH_PROVIDER_ERROR_DETAIL,
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    cost=owed_here,
                )
            await _put_usage_row(log_writer, row, reservation)
        if settled:
            # The request is settled, so the caller gets the answer the provider gave rather than
            # an error for a call it has already paid for. A video start is recorded from this
            # outcome, so its hold outlives the request and its read or the sweep charges it.
            settlement_failure = None
            # A priced answer already reports its price, which is ``None`` when the rate priced it
            # at no cost, as the normal path answers. One that was never priced reports what the
            # recovery charged its caller.
            if not priced:
                cost = charge_here if charge_here is not None else owed_here
    if on_served is not None and settlement_failure is None:
        # The caller's own record of the answer runs under its own shield, once the settle that
        # may have fallen back has run. A cancellation that cut the settle short still lands the
        # record, and a failure of it is the caller's to report rather than a settlement's to
        # settle around.
        try:
            await run_to_completion(run_on_served())
        except asyncio.CancelledError as cancellation:
            if dropped is None:
                dropped = cancellation
    if dropped is not None:
        raise dropped
    if settlement_failure is not None:
        # Neither the settle nor the fallback could record the charge, so the request is reported
        # as failed rather than answered free: the caller must not read it as served and paid.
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
    """Whether ``pricing`` could price what an endpoint billed as ``billing`` reports."""
    return can_price(
        pricing,
        meter=billing.meter,
        reports_tokens=billing.reports_tokens,
        slot=billing.slot,
        measures=billing.measures,
    )


def _billable_tokens(reported: ReportedUsage) -> BillableUsage | None:
    """The tokens a result reported, as the cost core meters them, or ``None`` when it reported none."""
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
    """What a served request owes the organization whose credential served it.

    Its price when it was priced. Otherwise the most the request can be shown to have been worth:
    the hold the call placed, what the budget legs held, and the estimate the call was admitted
    on. A budget-exempt key holds nothing, so the hold alone would leave the organization paying
    nothing for a call the deployment already paid the provider for.
    """
    if cost is not None:
        return cost
    return max(_owed(reservation, None), call_hold, estimate(pricing) if estimate is not None else ZERO)


def _owed(reservation: ReservationHandle, cost: Decimal | None) -> Decimal:
    """What a served request owes: what it priced at, else the larger of the holds its legs placed.

    The user leg holds nothing for a user with no budget, so its estimate alone would settle a
    request that was served at zero.
    """
    return cost if cost is not None else max(reservation.estimate, reservation.scoped_estimate)


async def _put_usage_row(log_writer: LogWriter, usage_log: UsageLog, reservation: ReservationHandle) -> bool:
    """Write an answered request's row, logging rather than raising when the writer refuses it.

    The row is the record of a served request, not the charge, so a sick writer must not turn a
    served request into a failed one or stop the settle that follows. Returns whether the writer
    took the row.
    """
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
    """Settle a served request whose own settlement failed, at what it is known to owe.

    The priced ``cost`` when the request was priced, otherwise the larger of the estimate it held
    and what its scoped ceilings held, which is the only amount left when the user leg held
    nothing. A call billed when its job completes settles at zero, because its job folds the
    actual cost into the owner's spend when it is charged, and counting it here would take it
    twice. ``tokens`` is the measured total, so a token ceiling counts the request.

    ``charge`` is what the organization is charged, which is ``None`` when nothing is owed there.
    It is not ``cost``: the two legs hold different amounts, and a budget-exempt key holds nothing
    while the call the deployment paid for still owes its price.

    The whole recovery is one cancellation-shielded unit. The session is rolled back first,
    because a failed statement leaves it unusable until it is, and that rollback also undoes the
    hold release and the deployment charge the failed settle wrote. Releasing the hold, charging
    it again and settling the reservation after it are as one: a cancellation between them would
    lose a write a request the deployment already paid for owes.

    Returns whether the settlement landed; a cancellation caught while it ran still lets it land.
    ``False`` means the caller must not answer as though it had: neither the spend nor the charge
    the request owes is recorded, so the hold is left for the sweep and the request is reported as
    failed.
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
            "Could not record what reservation %s owed either (%r); its hold waits for the sweep",
            reservation.reservation_id,
            describe_port_error(retry),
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
    """What a decision call knows before it is made.

    ``provider`` and ``model`` are the label the call is priced, allow-listed and
    recorded under. ``charge`` is the price of one call where whoever answers
    owns the price: the scaffold holds and charges it, through the budgets and
    the billing port, and looks up no rate. ``None`` leaves the estimate to the
    deployment's pricing row, which is the open-source case, where the caller
    pays whatever the upstream charged. ``served_by`` is the provider the
    country gate checks where the label names none; ``None`` checks
    ``provider``.
    """

    provider: str
    model: str
    charge: Decimal | None = None
    served_by: str | None = None


@dataclass(frozen=True)
class DecisionOutcome(Generic[ResultT]):
    """A decision call that returned, and what it consumed."""

    result: ResultT
    input_tokens: int
    output_tokens: int
    charge: Decimal | None = None
    """The final price where the call names one. ``None`` prices the tokens, or settles the quote."""


@dataclass(frozen=True)
class DecisionSettled(Generic[ResultT]):
    """A decision call that was answered and settled, and whom it was settled against."""

    result: ResultT
    request_id: str
    """The id the call's usage row carries as ``request_group_id``."""
    workspace_id: uuid.UUID
    user_id: str
    cost: Decimal | None
    """What the caller was charged. ``None`` where the call had no price."""


class DecisionUnavailableError(Exception):
    """The call resolved to nothing to dispatch to. The message is the caller's detail."""


class DecisionCallError(Exception):
    """The call failed. ``logged_status`` goes on the usage row and ``response`` to the caller."""

    def __init__(self, message: str, *, logged_status: int, response: HTTPException) -> None:
        super().__init__(message)
        self.logged_status = logged_status
        self.response = response


class DecisionCall(Protocol[ResultT]):
    """One decision call, split where the scaffold steps in between.

    :meth:`resolve` runs before anything is held, so a call with nothing to
    dispatch to is refused without a reservation. :meth:`dispatch` runs once
    the budget is held and the request is in flight.
    """

    def resolve(self) -> DecisionQuote:
        """Name what the call is metered under.

        Raises:
            DecisionUnavailableError: there is nothing to dispatch to.

        """
        ...

    async def dispatch(self) -> DecisionOutcome[ResultT]:
        """Make the call.

        Raises:
            DecisionCallError: the call failed, with what to record and what to answer.

        """
        ...


@dataclass(frozen=True)
class _Funding:
    """A deployment-paid call's hold on the billing port, and whose funds it is on.

    ``hold`` is zero when nothing could be estimated, and nothing is held.
    ``bounded`` caps the charge at the hold, for a price quoted before the call.
    """

    organization_id: uuid.UUID
    hold: Decimal
    bounded: bool = True


def decision_status_error(status_code: int | None) -> HTTPException:
    """Return the caller-facing status for an upstream failure, with no upstream text."""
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
    """How much of ``request`` reaches the decision model, in the characters the budget estimate counts.

    The state and the questions as they are sent, plus a fixed allowance per image.
    """
    body = decision_body(request, request.model)
    return (
        len(json.dumps(body["state"]))
        + len(json.dumps(body["questions"]))
        + _ESTIMATED_CHARS_PER_IMAGE * len(request.images or ())
    )


class SelectorDecision:
    """The call behind a decisions request: the selector names a ``decision_providers`` entry, asked as is."""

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
        return DecisionQuote(provider=self._provider.name, model=self._model)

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
    """Run the decisions scaffold around ``call``: resolve, gate, reserve, call, log, settle.

    The same steps as :func:`run_passthrough`, which cannot run them: it resolves the model
    against the any-llm provider instances, and a decision is answered by whatever ``call``
    resolves to. Billing is per token, priced from the ``<provider>:<model>`` rate when one
    is configured, otherwise from the charge the call reports, which only OpenRouter does.
    A call whose quote names a price of its own is deployment-paid instead: that price is
    held and charged through ``billing`` as well as the budgets, and no rate is looked up.
    A ``decision_providers`` entry runs on the deployment's own key, so a call on one
    made for an organization is deployment-paid too: it must find funds, its estimate
    is held, and its priced cost is charged through ``billing``.
    """
    started_at = time.monotonic()
    request_id = str(uuid.uuid4())
    set_request_id(raw_request, response, request_id)
    api_key, _ = auth_result
    api_key_id = api_key.id if api_key else None
    budget_exempt = api_key is not None and api_key.exclude_from_budget
    workspace_id = await resolve_workspace_id(db, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)

    # A service key's limit is its owner's, shared by every end user it names, so
    # the bucket is charged before the end user is resolved, as ``run_passthrough`` does.
    end_user_named = names_end_user(api_key, user)
    if end_user_named and api_key is not None:
        rate_limit_info = await check_rate_limit(raw_request, str(api_key.user_id))
    try:
        user_id, end_user_budget_id = await resolve_passthrough_billed_user(
            raw_request, auth_result, user, budgets=budgets, reject_mismatch=config.reject_user_mismatch
        )
    except HTTPException as exc:
        # As in run_passthrough: only the mismatch has a user to attribute the refusal to.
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
                model=selector,
                requested_model=selector,
                provider=None,
                endpoint=DECISIONS_ENDPOINT,
                detail=str(exc.detail),
                status_code=exc.status_code,
                started_at=started_at,
                request_id=request_id,
            )
        raise

    if not end_user_named:
        rate_limit_info = await check_rate_limit(raw_request, user_id)
    if end_user_budget_id is not None:
        response.headers[END_USER_BUDGET_HEADER] = end_user_budget_id

    async def log_rejection(
        detail: str, *, row_model: str, row_provider: str | None, status_code: int, error_code: str | None = None
    ) -> None:
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=row_model,
            requested_model=selector,
            provider=row_provider,
            endpoint=DECISIONS_ENDPOINT,
            detail=detail,
            status_code=status_code,
            started_at=started_at,
            request_id=request_id,
            error_code=error_code,
        )

    try:
        quote = call.resolve()
    except DecisionUnavailableError as exc:
        await log_rejection(str(exc), row_model=selector, row_provider=None, status_code=400)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    provider_name, model = quote.provider, quote.model
    # A refusal after the quote names what was quoted: the allow-list and the
    # pricing rows are checked against that label, which a bound recommender
    # may answer with in place of the selector.
    quoted = f"{provider_name}:{model}"

    allows_model = await model_access_check(db, config, workspace_id, user_id, selector, allow_policy=False)
    if not allows_model(quoted) or (quote.served_by is not None and not allows_model(f"{quote.served_by}:{model}")):
        refusal = policy_only_error()
        await log_rejection(
            str(refusal.detail), row_model=model, row_provider=provider_name, status_code=refusal.status_code
        )
        raise refusal

    key_allowlist = await resolve_request_allowlist(db, api_key)
    if key_allowlist is not None and not is_model_allowed(key_allowlist, quoted):
        not_allowed_detail = model_not_allowed_detail(quoted)
        await log_rejection(not_allowed_detail, row_model=model, row_provider=provider_name, status_code=403)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=not_allowed_detail)
    try:
        gate = await country_gate_for(config, raw_request, db, organization_id, api_key=api_key)
        ensure_provider_country(config, gate, quote.served_by or provider_name)
    except CountryNotServedError as exc:
        refused = country_not_supported(exc.gate, quoted)
        await log_rejection(str(refused.detail), row_model=model, row_provider=provider_name, status_code=403)
        raise refused from exc

    pricing: ModelPricing | None = None
    if quote.charge is None:
        # A decisions model is not in the community pricing dataset, which could
        # only produce a false match on the bare model name.
        # With an organization the call is deployment-paid, so no override it wrote prices it.
        pricing = await find_model_pricing(
            db,
            provider_name,
            model,
            use_defaults=False,
            organization_id=organization_id,
            deployment_paid=organization_id is not None,
        )
    elif organization_id is None:
        # Deployment-paid, and nobody to bill: refused before anything is held.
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
    try:
        reservation = await reserve_budget(
            db,
            user_id,
            estimated,
            estimated_tokens=estimate_tokens(
                prompt_chars=prompt_chars,
                max_output_tokens=None,
                default_output_tokens=default_output_tokens,
            ),
            # Not the selector: ``model`` only drives reserve_budget's free-model
            # shortcut, which splits it through any-llm (see search.py).
            model=None,
            strategy=config.budget_strategy,
            counts_toward_budget=not budget_exempt,
            scope=BudgetScopeRequest(api_key=api_key, provider_instance=provider_name),
            organization_id=organization_id,
        )
    except HTTPException as exc:
        # As in run_passthrough's _reserve: an unknown user's 404 cannot satisfy usage_logs.user_id's foreign key.
        if exc.status_code != status.HTTP_404_NOT_FOUND:
            await log_rejection(
                str(exc.detail), row_model=model, row_provider=provider_name, status_code=exc.status_code
            )
        raise
    if (
        quote.charge is None
        and not budget_exempt
        and pricing_required_but_missing(pricing, require_pricing=config.require_pricing)
    ):
        await refund_reservation(db, reservation)
        no_pricing_detail = no_pricing_error_detail(quoted)
        logger.warning(
            "Rejected a request for model '%s' with 402: no pricing is configured and require_pricing is on", quoted
        )
        await log_rejection(no_pricing_detail, row_model=model, row_provider=provider_name, status_code=402)
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=no_pricing_detail,
            headers=error_headers(PRICING_REQUIRED),
        )

    funding: _Funding | None = None
    # Names the decision's hold and keys its charge, so settling it again after a
    # commit whose outcome is unknown releases and charges it once.
    call_key = str(uuid.uuid4())
    if quote.charge is not None and organization_id is not None:
        funding = _Funding(organization_id=organization_id, hold=quote.charge)
        try:
            await billing.hold(organization_id=funding.organization_id, amount=funding.hold, hold_id=call_key)
        except InsufficientFundsError as exc:
            await refund_reservation(db, reservation)
            await log_rejection(
                exc.public_message,
                row_model=model,
                row_provider=provider_name,
                status_code=402,
                error_code=INSUFFICIENT_FUNDS,
            )
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=exc.public_message,
                headers=error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url),
            ) from exc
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
            await refund_reservation(db, reservation)
            await log_rejection(
                exc.public_message,
                row_model=model,
                row_provider=provider_name,
                status_code=402,
                error_code=INSUFFICIENT_FUNDS,
            )
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=exc.public_message,
                headers=error_headers(INSUFFICIENT_FUNDS, billing_url=exc.action_url),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a decision: organization=%s: %s",
                organization_id,
                describe_port_error(exc),
            )
            await db.rollback()
            await refund_reservation(db, reservation)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL
            ) from exc

    async def undo() -> None:
        """Give back what the request holds: the billing hold, then the budget reservation.

        The session is rolled back first. The port commits nothing, so whatever
        it wrote before the failure goes with the rollback, and the release here
        lands in the refund's commit; one already released lands nothing. The
        refund runs even when the release fails, and a hold still claimed after
        that is logged for releasing by hand.
        """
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

    # As in run_passthrough: nothing else runs on the session before settlement.
    if not await release_session(db) and funding is not None and funding.hold > 0:
        # A commit that raised may still have landed, so the hold is ended by its name either way.
        logger.error(
            "Could not commit a decision's hold: organization=%s request_id=%s", funding.organization_id, request_id
        )
        try:
            await billing.release_hold(organization_id=funding.organization_id, amount=funding.hold, hold_id=call_key)
        except Exception as exc:
            logger.error(
                "Could not end a decision's hold of %s on organization %s; it stays claimed until it lapses: %s",
                funding.hold,
                funding.organization_id,
                describe_port_error(exc),
            )
        await refund_reservation(db, reservation)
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
        await log_writer.put(
            usage_row(status="error", error_message=stored_error_message(str(exc)), status_code=exc.logged_status)
        )
        await undo()
        logger.error("Decision failed for %s:%s: %s", provider_name, model, exc)
        raise exc.response from exc
    except BaseException:
        await undo()
        raise

    # Set once the writer has the row, so settling again never publishes a second priced one.
    published = False

    async def settle(row: UsageLog, cost: Decimal | None) -> None:
        """End the hold, charge, record and settle the budget, whose commit lands them all.

        The release and the charge land once however often it runs, keyed by
        ``call_key``, and so does the budget's settlement where the request holds
        a reservation row; a request with none has its spend counted again.
        """
        nonlocal published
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
                # A decision is priced by the service that answers it, not by a model's rates.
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
        await undo()
        raise
    try:
        await settle(row, cost)
    except Exception as exc:
        # The provider answered and billed the call, so it is settled again rather
        # than undone. The port commits nothing, so the rollback takes whatever the
        # failed attempt wrote, and a commit that landed before it raised makes the
        # second settlement land nothing.
        logger.error(
            "Settling a served decision on %s:%s failed (%s); settling it again",
            provider_name,
            model,
            type(exc).__name__,
        )
        # Shielded, so a cancellation cannot stop the request between its two
        # settlements with its hold claimed and nothing charged.
        with anyio.CancelScope(shield=True):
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

    if rate_limit_info:
        for header, value in rate_limit_headers(rate_limit_info).items():
            response.headers[header] = value
    return DecisionSettled(
        result=outcome.result, request_id=request_id, workspace_id=workspace_id, user_id=user_id, cost=cost
    )


@dataclass(frozen=True)
class DecisionScaffold:
    """:func:`run_decision`, bound to the request's session, so the route never names one."""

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
        """Run the scaffold for one decisions request, against the provider its selector names."""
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
        """Run the scaffold around ``call``, with ``selector`` as the name a refusal reports."""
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
    """Build the decisions scaffold on the request's session.

    The billing port is resolved on that same session rather than through
    ``get_billing_port``, which would open a second one: a deployment-paid
    call's wallet entries have to land in the transaction its usage row and
    budget settlement do.
    """
    return DecisionScaffold(
        db=db,
        config=config,
        log_writer=log_writer,
        billing=container.resolve(BillingPort, db),
        budgets=budgets,
    )
