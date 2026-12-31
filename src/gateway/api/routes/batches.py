import asyncio
import contextlib
import json
import os
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any

import anyio
from any_llm import AnyLLM, LLMProvider
from any_llm.api import acancel_batch, acreate_batch, alist_batches, aretrieve_batch, aretrieve_batch_results
from any_llm.exceptions import AnyLLMError, BatchNotCompleteError, MissingApiKeyError, UnsupportedParameterError
from any_llm.types.batch import Batch, BatchResult
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    BatchResultsServiceDep,
    billing_port_on,
    get_config,
    get_db,
    get_log_writer,
    model_provider_port_on,
    verify_api_key_or_master_key,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import (
    country_gate_for,
    country_not_supported,
    database_error,
    hold_releaser,
    missing_credential_error,
)
from gateway.api.routes._passthrough import (
    hosted_credential_unusable,
    provider_call_failure,
    resolve_provider_by_name,
)
from gateway.api.routes._pipeline import (
    _raise_for_unresolvable_model,
)
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, release_session
from gateway.core.error_codes import (
    MODEL_NOT_ALLOWED,
    PRICING_REQUIRED,
    USER_MISMATCH,
    error_headers,
)
from gateway.core.metered_pricing import allocate_rounded_total, calculate_token_cost
from gateway.core.usage import cache_read_tokens_of
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.inference import BatchRecord
from gateway.models.money import MAX_USD_COST
from gateway.models.pricing import ModelPricing
from gateway.models.usage import UsageLog
from gateway.ports.billing_port import FUNDS_CHECK_UNAVAILABLE_DETAIL, BillingPort, InsufficientFundsError
from gateway.ports.model_provider_port import HostedAccessDeniedError
from gateway.rate_limit import check_rate_limit, rate_limit_headers
from gateway.services.api_keys import USER_MISMATCH_DETAIL, resolve_user_id
from gateway.services.batch_service import (
    OWNER_METADATA_KEY,
    BatchPrincipal,
    get_batch_record,
    get_batch_records,
    owns_batch,
    record_batch,
    record_visible_to,
)
from gateway.services.budgets import (
    BudgetScopeRequest,
    ReservationHandle,
    clamp_output_tokens,
    estimate_cost,
    reconcile_reservation,
    refund_reservation,
    reserve_budget,
)
from gateway.services.catalog import ModelLimits
from gateway.services.inference import (
    BatchLineError,
    BatchResultsService,
    DeferredChargeError,
    DeploymentCharge,
    UpstreamFailure,
    admit_deployment_paid,
    billed_model,
    deferred_charge,
    describe_port_error,
)
from gateway.services.log_writer import LogWriter
from gateway.services.model_access import (
    is_model_allowed,
    model_not_allowed_detail,
    organization_key_refusal,
    resolve_request_allowlist,
    unresolvable_selector_detail,
)
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.pricing import PriceFacts, apply_rules
from gateway.services.pricing_service import (
    find_model_pricing,
    no_pricing_error_detail,
    pricing_required_but_missing,
    unbillable_rate_detail,
)
from gateway.services.provider_kwargs import (
    MissingCredential,
    ResolvedProvider,
    require_declared_credential,
    resolve_provider_selector,
)
from gateway.services.providers import (
    CountryNotServedError,
    HostedRegionIndex,
    ensure_provider_country,
    load_request_provider_filter,
    serve_on_hosted_provider,
)
from gateway.services.upstream_redaction import stored_error_message
from gateway.services.workspace_scope import (
    organization_for_workspace_id,
    resolve_workspace_id,
    workspace_for_key_id,
)
from gateway.types.key_scope import KeyScope

router = APIRouter(prefix="/batches", tags=["batches"])

USAGE_ENDPOINT = "/v1/batches"
USAGE_ENDPOINT_RESULTS = "/v1/batches/results"

_MAX_FILTERED_LIST_PAGES = 5

# Mistral raises ValueError and Together UnsupportedParameterError for a list cursor they cannot
# page by; NotImplementedError means unsupported.
_CURSOR_UNSUPPORTED_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    NotImplementedError,
    UnsupportedParameterError,
)


@dataclass(frozen=True)
class _BatchResultLine:
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cache_read_tokens: int | None
    has_usage: bool
    error: BatchLineError | None


class BatchRequestItem(BaseModel):
    custom_id: str
    body: dict[str, Any]


class CreateBatchRequest(BaseModel):
    model: str
    requests: list[BatchRequestItem] = Field(min_length=1, max_length=10_000)
    completion_window: str = "24h"
    metadata: dict[str, str] | None = None
    user: str | None = None


# The hold outlasts the 24 hour completion window, leaving room for the settlement sweep to end it
# first.
BATCH_HOLD = timedelta(hours=50)


_BATCH_UNBILLED_FIELDS = frozenset({"model", "max_tokens", "max_completion_tokens", "max_output_tokens", "metadata"})

# A caller names the cap and the choices, so their product needs a bound that keeps the price computable.
_MAX_LINE_OUTPUT_TOKENS = 2**31 - 1
_CHOICES = TypeAdapter(int)


def _batch_choices(body: dict[str, Any]) -> int:
    """``n`` choices share the cap, so the line may write that many times the tokens one allows."""
    try:
        # A provider may read ``8.0`` or ``"8"`` as eight.
        choices = _CHOICES.validate_python(body.get("n"))
    except ValidationError:
        return 1
    return max(choices, 1)


def batch_estimate(
    pricing: ModelPricing | None,
    items: list[BatchRequestItem],
    *,
    default_output_tokens: int,
    model_output_limit: int | None = None,
) -> Decimal:
    unset = model_output_limit if model_output_limit is not None else default_output_tokens
    total = Decimal("0")
    for item in items:
        body = item.body
        billed = {name: value for name, value in body.items() if name not in _BATCH_UNBILLED_FIELDS}
        caps = (body.get(name) for name in ("max_completion_tokens", "max_tokens", "max_output_tokens"))
        declared: object = next((cap for cap in caps if cap is not None), None)
        per_choice: int = (
            declared if isinstance(declared, int) and not isinstance(declared, bool) and declared >= 0 else unset
        )
        output_tokens = clamp_output_tokens(per_choice, model_output_limit) * _batch_choices(body)
        total += estimate_cost(
            pricing,
            prompt_chars=len(json.dumps(billed, default=str)),
            max_output_tokens=min(output_tokens, _MAX_LINE_OUTPUT_TOKENS),
            default_output_tokens=default_output_tokens,
            facts=PriceFacts(batch=True),
        )
    return min(total, MAX_USD_COST)


_BATCH_BILLS = "each line's tokens: price it per million input and output tokens"


def _batch_pricing_refusal(
    pricing: ModelPricing | None, selector: str, *, owes_price: bool, require_pricing: bool
) -> str | None:
    if not owes_price:
        return None
    if pricing is not None and (pricing.unit or "token") != "token":
        return unbillable_rate_detail(selector, unit=pricing.unit, bills=_BATCH_BILLS)
    if pricing_required_but_missing(pricing, require_pricing=require_pricing):
        return no_pricing_error_detail(selector)
    return None


def _served_location(resolved: ResolvedProvider) -> str | None:
    return HostedRegionIndex.data_location_of(resolved.instance) if resolved.deployment_paid else None


def _holding_provider(record: BatchRecord | None, provider: str) -> str:
    """A hosted provider's own name may no longer resolve to the region that holds the batch."""
    if (
        record is not None
        and HostedRegionIndex.parent_of(record.provider) == provider
        and HostedRegionIndex.served(record.provider)
    ):
        return record.provider
    return provider


async def log_batch_usage(
    db: AsyncSession,
    api_key_id: str | None,
    model: str,
    provider: str,
    endpoint: str,
    user_id: str | None = None,
    error: str | None = None,
    status_code: int | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    cache_read_tokens: int | None = None,
    cost: Decimal | None = None,
    counts_toward_budget: bool = True,
    workspace_id: uuid.UUID | None = None,
    deployment_paid: bool = False,
    data_location: str | None = None,
) -> UsageLog:
    """workspace_id overrides the one derived from api_key_id: the row lands in the creator's
    workspace while api_key_id stays the retriever's.
    """
    # latency_ms is NULL: a batch is submitted and polled later, so there is no synchronous
    # duration.
    usage_log = UsageLog(
        id=str(uuid.uuid4()),
        workspace_id=workspace_id if workspace_id is not None else await workspace_for_key_id(db, api_key_id),
        api_key_id=api_key_id,
        user_id=user_id,
        timestamp=datetime.now(UTC),
        model=model,
        provider=provider,
        endpoint=endpoint,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cache_read_tokens=cache_read_tokens,
        cost=cost,
        status="success" if error is None else "error",
        error_message=error,
        status_code=status_code,
        counts_toward_budget=counts_toward_budget,
        deployment_paid=deployment_paid,
        data_location=data_location,
    )
    return usage_log


async def _lifecycle_workspace_id(db: AsyncSession, record: BatchRecord | None, api_key: APIKey | None) -> uuid.UUID:
    if record is not None and record.workspace_id is not None:
        return record.workspace_id
    return await resolve_workspace_id(db, api_key)


def _authorize_record(
    record: BatchRecord,
    batch_id: str,
    api_key: APIKey | None,
    is_master_key: bool,
) -> None:
    """Runs before provider dispatch so a foreign caller cannot spend another organization's
    credential; denial is a 404 to hide batch ids.
    """
    if is_master_key:
        return
    if not record_visible_to(record, BatchPrincipal.of(api_key)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Batch '{batch_id}' not found",
        )


def _authorize_legacy_batch(
    batch: Batch,
    batch_id: str,
    api_key: APIKey | None,
    is_master_key: bool,
) -> None:
    if not is_master_key and not owns_batch(batch.metadata, api_key.user_id if api_key else None):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Batch '{batch_id}' not found",
        )


async def _retrieve_batch_or_502(
    provider_enum: LLMProvider,
    batch_id: str,
    provider: str,
    provider_kwargs: dict[str, Any],
) -> Batch:
    try:
        batch: Batch = await aretrieve_batch(
            provider=provider_enum,
            batch_id=batch_id,
            **provider_kwargs,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Batch retrieve failed for %s: %s", provider, e)
        raise provider_call_failure(e) from e
    return batch


@router.post("", response_model=None, openapi_extra=key_scope(KeyScope.BATCHES_WRITE))
async def create_batch(
    raw_request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    request: CreateBatchRequest,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
) -> dict[str, Any]:
    """Create a batch of LLM requests for asynchronous processing.

    Authentication modes:
    - Master key: the ``user`` field is required and may name any existing user.
    - API key: usage and spend bind to the key's own user; a ``user`` naming a
      different user is rejected with 403, or ignored when ``reject_user_mismatch`` is off.
    """
    api_key, is_master_key = auth_result
    api_key_id = api_key.id if api_key else None

    user_id = resolve_user_id(
        user_id_from_request=request.user,
        api_key=api_key,
        is_master_key=is_master_key,
        master_key_error=HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="When using master key, 'user' field is required in request body",
        ),
        no_api_key_error=HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key validation failed",
        ),
        no_user_error=HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key has no associated user",
        ),
        forbidden_user_error=HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=USER_MISMATCH_DETAIL,
            headers=error_headers(USER_MISMATCH),
        ),
        reject_mismatch=config.reject_user_mismatch,
    )

    rate_limit_info = await check_rate_limit(raw_request, user_id)

    workspace_id = await resolve_workspace_id(db, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)
    await load_request_provider_filter(db, organization_id, workspace_id)
    try:
        resolved = resolve_provider_selector(config, request.model, user_id, workspace_id=workspace_id)
    except (ValueError, AnyLLMError) as exc:
        detail = unresolvable_selector_detail(config, request.model, user_id, workspace_id=workspace_id)
        _raise_for_unresolvable_model(request.model, exc, detail=detail)
    provider, model = resolved.provider, resolved.model

    key_allowlist = await resolve_request_allowlist(db, api_key)
    if key_allowlist is not None and not is_model_allowed(key_allowlist, f"{resolved.instance}:{resolved.model}"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=model_not_allowed_detail(request.model),
            headers=error_headers(MODEL_NOT_ALLOWED),
        )

    refusal = organization_key_refusal(
        config,
        workspace_id,
        resolved.instance,
        provider.value,
        model,
        selector=request.model,
        through_alias=resolved.alias is not None,
    )
    if refusal is not None:
        raise HTTPException(
            status_code=refusal.status_code,
            detail=refusal.detail,
            headers=error_headers(refusal.code),
        )
    country_gate = await country_gate_for(config, raw_request, db, organization_id, api_key=api_key)
    try:
        ensure_provider_country(config, country_gate, resolved.instance, resolved.provider.value)
    except CountryNotServedError as exc:
        raise country_not_supported(exc, request.model) from exc

    provider_class = AnyLLM.get_provider_class(provider)
    if not getattr(provider_class, "SUPPORTS_BATCH", False):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Provider '{provider.value}' does not support batch operations",
        )

    try:
        served = await serve_on_hosted_provider(
            config,
            model_provider_port_on(raw_request, db),
            resolved,
            organization_id=organization_id,
            workspace_id=workspace_id,
            country_gate=country_gate,
        )
    except HostedAccessDeniedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=model_not_allowed_detail(request.model),
            headers=error_headers(MODEL_NOT_ALLOWED),
        ) from exc
    except CountryNotServedError as exc:
        raise country_not_supported(exc, request.model) from exc
    except Exception as exc:
        raise hosted_credential_unusable(resolved.instance, exc) from exc
    if served is not None:
        resolved, provider = served, served.provider
    provider_kwargs = resolved.kwargs
    try:
        require_declared_credential(config, resolved.instance, provider, provider_kwargs)
    except MissingApiKeyError as exc:
        raise missing_credential_error(MissingCredential.from_error(exc)) from exc

    budget_exempt = api_key is not None and api_key.exclude_from_budget

    reservation = await reserve_budget(
        db,
        user_id,
        Decimal(0),
        model=request.model,
        strategy=config.budget_strategy,
        counts_toward_budget=not budget_exempt,
        scope=BudgetScopeRequest(api_key=api_key, provider_instance=resolved.instance),
        organization_id=organization_id,
    )

    pricing = await find_model_pricing(
        db,
        resolved.instance,
        model,
        organization_id=organization_id,
        deployment_paid=resolved.deployment_paid,
    )
    pricing_refusal = _batch_pricing_refusal(
        pricing,
        request.model,
        owes_price=resolved.deployment_paid or not budget_exempt,
        require_pricing=config.require_pricing,
    )
    if pricing_refusal is not None:
        await refund_reservation(db, reservation)
        logger.warning("Rejected a batch for model '%s' with 402: it has no price a batch can be billed at", model)
        await log_writer.put(
            await log_batch_usage(
                db=db,
                api_key_id=api_key_id,
                model=model,
                provider=resolved.instance,
                endpoint=USAGE_ENDPOINT,
                user_id=user_id,
                error=pricing_refusal,
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                counts_toward_budget=not budget_exempt,
                workspace_id=workspace_id,
            )
        )
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=pricing_refusal,
            headers=error_headers(PRICING_REQUIRED),
        )

    deployment_charge: DeploymentCharge | None = None
    if served is not None:
        try:
            deployment_charge = await admit_deployment_paid(
                billing_port_on(raw_request, db),
                deployment_paid=True,
                organization_id=organization_id,
                billed=billed_model(served.provider, served.model),
                api_key_id=api_key_id,
                user_id=user_id,
                request_id=None,
            )
        except InsufficientFundsError as exc:
            await refund_reservation(db, reservation)
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=exc.public_message,
                headers=exc.refusal_headers(),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a deployment-paid batch: organization=%s: %s",
                organization_id,
                describe_port_error(exc),
            )
            await db.rollback()
            await refund_reservation(db, reservation)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL
            ) from exc

    held = Decimal("0")
    estimate: Decimal | None = None
    hold_id = str(uuid.uuid4())
    if deployment_charge is not None:
        estimate = batch_estimate(
            pricing,
            request.requests,
            default_output_tokens=config.budget_estimate_default_output_tokens,
            model_output_limit=ModelLimits.of(
                config,
                cached_models_dev_catalog(),
                f"{resolved.instance}:{resolved.model}",
                organization_id,
                provider_type=provider.value,
            ).max_output_tokens,
        )
        try:
            held = await deployment_charge.hold(estimate, lasts=BATCH_HOLD, hold_id=hold_id)
        except InsufficientFundsError as exc:
            await refund_reservation(db, reservation)
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=exc.public_message,
                headers=exc.refusal_headers(),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to hold a deployment-paid batch's estimate: organization=%s: %s",
                organization_id,
                describe_port_error(exc),
            )
            await db.rollback()
            await refund_reservation(db, reservation)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL
            ) from exc

    async def end_hold() -> None:
        if deployment_charge is None or held <= 0:
            return
        try:
            await deployment_charge.release(held, hold_id)
            await db.commit()
        except Exception as exc:
            with contextlib.suppress(*DATABASE_ERRORS):
                await db.rollback()
            logger.error(
                "Could not end a batch's hold of %s on organization %s; it stays claimed until it lapses: %s",
                held,
                organization_id,
                describe_port_error(exc),
            )

    # The hold lands before the provider is called, so a batch it accepts is never left without one.
    if not await release_session(db) and held > 0:
        # A commit that raised may still have landed, so the hold is ended either way; releasing one
        # that never landed lands nothing.
        logger.error(
            "A deployment-paid batch's hold may not have committed; it is ended and no batch is created: "
            "organization=%s",
            organization_id,
        )
        await end_hold()
        await refund_reservation(db, reservation)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL)

    # Stamped into the provider-side metadata to enforce ownership on retrieve, cancel and results;
    # a client-supplied value never wins.
    metadata = {**(request.metadata or {}), OWNER_METADATA_KEY: user_id}

    try:
        tmp_path = _write_batch_input(request.requests, model)
    except OSError as exc:
        logger.error("Could not write a batch's input file (%s)", type(exc).__name__)
        await end_hold()
        await refund_reservation(db, reservation)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Could not prepare the batch's input"
        ) from exc

    try:
        batch: Batch = await acreate_batch(
            provider=provider,
            input_file_path=tmp_path,
            endpoint="/v1/chat/completions",
            completion_window=request.completion_window,
            metadata=metadata,
            **provider_kwargs,
        )
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            if held > 0:
                logger.warning(
                    "A batch create was cancelled before the provider answered; its hold of %s on organization %s "
                    "is given back. Reconcile it upstream if the provider took the batch.",
                    held,
                    organization_id,
                )
            await end_hold()
            await refund_reservation(db, reservation)
        raise
    except HTTPException:
        await end_hold()
        await refund_reservation(db, reservation)
        raise
    except Exception as e:
        await end_hold()
        await log_writer.put(
            await log_batch_usage(
                db=db,
                api_key_id=api_key_id,
                model=model,
                provider=resolved.instance,
                endpoint=USAGE_ENDPOINT,
                user_id=user_id,
                error=stored_error_message(str(e)),
                status_code=UpstreamFailure(e).logged_status,
                counts_toward_budget=not budget_exempt,
                deployment_paid=resolved.deployment_paid,
                data_location=_served_location(resolved),
            )
        )
        await refund_reservation(db, reservation)
        logger.error("Batch create failed for %s: %s", provider, e)
        raise provider_call_failure(e) from e
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            logger.warning("Failed to remove temp file %s", tmp_path)

    # The provider took the batch, so a cancellation now must not cut off the record that settles it.
    with anyio.CancelScope(shield=True):
        recorded = await _record_accepted_batch(
            db,
            batch,
            log_writer=log_writer,
            reservation=reservation,
            resolved=resolved,
            api_key_id=api_key_id,
            user_id=user_id,
            model=model,
            workspace_id=workspace_id,
            budget_exempt=budget_exempt,
            held=held,
            hold_id=hold_id,
            estimate=estimate,
        )
    if not recorded and deployment_charge is not None:
        # Kept, not released: the provider runs the batch, and its hold lapses rather than freeing funds now.
        logger.error(
            "Batch %s on %s has no record to settle it: organization=%s estimate=%s held=%s. It goes uncharged; "
            "reconcile it upstream.",
            batch.id,
            resolved.instance,
            organization_id,
            estimate,
            held,
        )

    if rate_limit_info:
        for key, value in rate_limit_headers(rate_limit_info).items():
            response.headers[key] = value

    response_data = batch.model_dump()
    response_data["provider"] = resolved.instance
    return response_data


def _write_batch_input(requests: list[BatchRequestItem], model: str) -> str:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115
    try:
        with tmp:
            for req_item in requests:
                line = {
                    "custom_id": req_item.custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {**req_item.body, "model": model},
                }
                tmp.write(json.dumps(line) + "\n")
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp.name)
        raise
    return tmp.name


async def _record_accepted_batch(
    db: AsyncSession,
    batch: Batch,
    *,
    log_writer: LogWriter,
    reservation: ReservationHandle,
    resolved: ResolvedProvider,
    api_key_id: str | None,
    user_id: str,
    model: str,
    workspace_id: uuid.UUID,
    budget_exempt: bool,
    held: Decimal,
    hold_id: str,
    estimate: Decimal | None,
) -> bool:
    """The record is written first: it is what settles the batch, so a later row or reservation
    failure leaves it chargeable.
    """
    served_location = _served_location(resolved)
    # Best-effort: the batch already exists upstream, so a persistence failure must not fail the
    # request.
    recorded = await record_batch(
        db,
        batch_id=batch.id,
        provider=resolved.instance,
        user_id=user_id,
        api_key_id=api_key_id,
        model=model,
        workspace_id=workspace_id,
        data_location=served_location,
        held=held,
        hold_id=hold_id,
        estimate=estimate,
        deployment_paid=resolved.deployment_paid,
    )
    await log_writer.put(
        await log_batch_usage(
            db=db,
            api_key_id=api_key_id,
            model=model,
            provider=resolved.instance,
            endpoint=USAGE_ENDPOINT,
            user_id=user_id,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            counts_toward_budget=not budget_exempt,
            deployment_paid=resolved.deployment_paid,
            data_location=served_location,
        )
    )
    await reconcile_reservation(db, reservation, Decimal(0))
    return recorded


@router.get("/{batch_id}", response_model=None, openapi_extra=key_scope(KeyScope.BATCHES_READ))
async def retrieve_batch(
    batch_id: str,
    provider: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> dict[str, Any]:
    """Retrieve the status of a batch."""
    api_key, is_master_key = auth_result
    record = await get_batch_record(db, batch_id)
    if record is not None:
        _authorize_record(record, batch_id, api_key, is_master_key)
    workspace_id = await _lifecycle_workspace_id(db, record, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)
    provider_enum, provider_kwargs, _ = await resolve_provider_by_name(
        config,
        _holding_provider(record, provider),
        port=model_provider_port_on(raw_request, db),
        country_gate=await country_gate_for(
            config, raw_request, db, organization_id, api_key=api_key, accepted_work=True
        ),
        organization_id=organization_id,
        workspace_id=workspace_id,
        accepted_work=True,
    )

    batch = await _retrieve_batch_or_502(provider_enum, batch_id, provider, provider_kwargs)
    if record is None:
        _authorize_legacy_batch(batch, batch_id, api_key, is_master_key)

    response_data = batch.model_dump()
    response_data["provider"] = provider
    return response_data


@router.post("/{batch_id}/cancel", response_model=None, openapi_extra=key_scope(KeyScope.BATCHES_WRITE))
async def cancel_batch(
    batch_id: str,
    provider: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> dict[str, Any]:
    """Cancel a batch."""
    api_key, is_master_key = auth_result
    record = await get_batch_record(db, batch_id)
    if record is not None:
        _authorize_record(record, batch_id, api_key, is_master_key)
    workspace_id = await _lifecycle_workspace_id(db, record, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)
    provider_enum, provider_kwargs, _ = await resolve_provider_by_name(
        config,
        _holding_provider(record, provider),
        port=model_provider_port_on(raw_request, db),
        country_gate=await country_gate_for(
            config, raw_request, db, organization_id, api_key=api_key, accepted_work=True
        ),
        organization_id=organization_id,
        workspace_id=workspace_id,
        accepted_work=True,
    )

    existing = await _retrieve_batch_or_502(provider_enum, batch_id, provider, provider_kwargs)
    if record is None:
        _authorize_legacy_batch(existing, batch_id, api_key, is_master_key)

    try:
        batch: Batch = await acancel_batch(
            provider=provider_enum,
            batch_id=batch_id,
            **provider_kwargs,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Batch cancel failed for %s: %s", provider, e)
        raise provider_call_failure(e) from e

    response_data = batch.model_dump()
    response_data["provider"] = provider
    return response_data


@router.get("", response_model=None, openapi_extra=key_scope(KeyScope.BATCHES_READ))
async def list_batches(
    provider: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    after: str | None = None,
    limit: Annotated[int | None, Query(ge=1, le=100)] = None,
) -> dict[str, Any]:
    """List batches for a provider.

    A non-master key sees the batches it owns, decided by which ownership
    anchor the batch has: a batch with a stored record needs the same user and
    the same recorded workspace, so a record with no workspace (one predating
    the column, or its workspace since deleted) is listed for the master key
    only; a batch with no stored record (created before the table existed)
    needs a matching ``otari_user_id`` owner marker in the provider's
    metadata, which names no workspace to match. The master key sees every
    batch. The page is filtered after the provider call, so a page may contain
    fewer than ``limit`` items.

    Up to five provider pages are read while every page so far is entirely
    hidden. ``last_id`` is the cursor to pass as ``after`` on the next call; it
    may name a batch that is not in ``data`` when the walk stopped with nothing
    visible. It is null when the provider returned an empty page or cannot
    continue from this response, and a non-null value does not guarantee there
    are more batches.
    """
    api_key, is_master_key = auth_result
    # Read off the key before the walk's first release: a rollback there expires it.
    principal = BatchPrincipal.of(api_key)
    workspace_id = await resolve_workspace_id(db, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)
    provider_enum, provider_kwargs, _ = await resolve_provider_by_name(
        config,
        provider,
        port=model_provider_port_on(raw_request, db),
        country_gate=await country_gate_for(
            config, raw_request, db, organization_id, api_key=api_key, accepted_work=True
        ),
        organization_id=organization_id,
        workspace_id=workspace_id,
        accepted_work=True,
    )

    def _visible(batch: Batch, records: dict[str, BatchRecord]) -> bool:
        if is_master_key:
            return True
        record = records.get(batch.id)
        if record is not None:
            return record_visible_to(record, principal)
        return owns_batch(batch.metadata, principal.user_id)

    visible: list[Batch] = []
    last_id: str | None = None
    cursor: str | None = after
    for attempt in range(_MAX_FILTERED_LIST_PAGES):
        await release_session(db)
        list_kwargs: dict[str, Any] = {**provider_kwargs}
        if cursor is not None:
            list_kwargs["after"] = cursor
        if limit is not None:
            list_kwargs["limit"] = limit

        try:
            page: Sequence[Batch] = await alist_batches(
                provider=provider_enum,
                **list_kwargs,
            )
        except HTTPException:
            raise
        except _CURSOR_UNSUPPORTED_ERRORS as e:
            # A provider that cannot page by cursor rejects after; the walk's follow-up then ends
            # with what it has gathered.
            if attempt == 0:
                logger.error("Batch list failed for %s: %s", provider, e)
                raise provider_call_failure(e) from e
            last_id = None
            break
        except Exception as e:
            logger.error("Batch list failed for %s: %s", provider, e)
            raise provider_call_failure(e) from e
        if not page:
            last_id = None
            break

        records: dict[str, BatchRecord] = {}
        if not is_master_key:
            try:
                records = await get_batch_records(db, [batch.id for batch in page])
            except DATABASE_ERRORS as exc:
                raise database_error("list stored batch records", exc) from None
        visible = [batch for batch in page if _visible(batch, records)]
        if visible:
            last_id = visible[-1].id
            break
        last_id = page[-1].id
        cursor = last_id

    return {
        "data": [{**batch.model_dump(), "provider": provider} for batch in visible],
        "last_id": last_id,
    }


@router.get(
    "/{batch_id}/results",
    response_model=None,
    responses={
        status.HTTP_409_CONFLICT: {"description": "Batch is not yet complete"},
        status.HTTP_502_BAD_GATEWAY: {"description": "LLM provider error"},
    },
    openapi_extra=key_scope(KeyScope.BATCHES_READ),
)
async def retrieve_batch_results(
    batch_id: str,
    provider: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    batch_results: BatchResultsServiceDep,
) -> dict[str, Any]:
    """Retrieve the results of a completed batch."""
    api_key, is_master_key = auth_result
    api_key_id = api_key.id if api_key else None

    record = await get_batch_record(db, batch_id)
    if record is not None:
        _authorize_record(record, batch_id, api_key, is_master_key)
    origin_workspace_id = await _lifecycle_workspace_id(db, record, api_key)
    origin_organization_id = await organization_for_workspace_id(db, origin_workspace_id)
    provider_enum, provider_kwargs, deployment_paid = await resolve_provider_by_name(
        config,
        _holding_provider(record, provider),
        port=model_provider_port_on(raw_request, db),
        country_gate=await country_gate_for(
            config, raw_request, db, origin_organization_id, api_key=api_key, accepted_work=True
        ),
        organization_id=origin_organization_id,
        workspace_id=origin_workspace_id,
        accepted_work=True,
    )

    deployment_paid = funded_by_deployment(record, current=deployment_paid)

    batch = await _retrieve_batch_or_502(provider_enum, batch_id, provider, provider_kwargs)
    if record is None:
        _authorize_legacy_batch(batch, batch_id, api_key, is_master_key)

    metadata_owner = (batch.metadata or {}).get(OWNER_METADATA_KEY)
    user_id = (record.user_id if record else None) or metadata_owner or (api_key.user_id if api_key else None)

    # Budget exemption follows the key that created the batch; a deleted creating key defaults to
    # enforced.
    batch_exempt = await created_exempt(db, record)

    try:
        result = await aretrieve_batch_results(
            provider=provider_enum,
            batch_id=batch_id,
            **provider_kwargs,
        )
    except HTTPException:
        raise
    except BatchNotCompleteError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Batch '{batch_id}' is not yet complete (status: {e.batch_status}). "
                f"Call GET /api/v1/batches/{batch_id}?provider={provider} to check the current status."
            ),
        ) from e
    except Exception as e:
        logger.error("Batch results retrieve failed for %s: %s", provider, e)
        raise provider_call_failure(e) from e

    try:
        result_lines, _ = await account_batch_results(
            result,
            db=db,
            record=record,
            batch=batch,
            batch_id=batch_id,
            provider=provider,
            provider_enum=provider_enum,
            deployment_paid=deployment_paid,
            origin_workspace_id=origin_workspace_id,
            origin_organization_id=origin_organization_id,
            user_id=user_id,
            api_key_id=api_key_id,
            batch_exempt=batch_exempt,
            log_writer=log_writer,
            batch_results=batch_results,
            billing=billing_port_on(raw_request, db),
        )
    except DeferredChargeError as exc:
        # Nothing was accounted, so the batch is charged when the results are read again or by the sweep.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL
        ) from exc

    return {
        "results": [
            {
                "custom_id": item.custom_id,
                "result": item.result.model_dump() if item.result else None,
                "error": line.error.public if line.error is not None else None,
            }
            for item, line in zip(result.results, result_lines, strict=True)
        ]
    }


def funded_by_deployment(record: BatchRecord | None, *, current: bool) -> bool:
    if record is None or record.deployment_paid is None:
        return current
    return record.deployment_paid


async def created_exempt(db: AsyncSession, record: BatchRecord | None) -> bool:
    if record is None or record.api_key_id is None:
        return False
    origin_key = await db.get(APIKey, record.api_key_id)
    return origin_key is not None and origin_key.exclude_from_budget


async def account_batch_results(
    result: BatchResult,
    *,
    db: AsyncSession,
    record: BatchRecord | None,
    batch: Batch,
    batch_id: str,
    provider: str,
    provider_enum: LLMProvider,
    deployment_paid: bool,
    origin_workspace_id: uuid.UUID,
    origin_organization_id: uuid.UUID | None,
    user_id: str | None,
    api_key_id: str | None,
    batch_exempt: bool,
    log_writer: LogWriter,
    batch_results: BatchResultsService,
    billing: BillingPort,
) -> tuple[list[_BatchResultLine], bool]:
    """The batch hold ends in the same transaction as its charge, and a batch already ended is never
    accounted again.
    """

    release_hold = hold_releaser(billing, origin_organization_id)

    batch_model = record.model if record is not None else "batch"
    for item in result.results:
        if item.result is not None:
            batch_model = item.result.model
            break

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cache_read_tokens = 0
    result_lines: list[_BatchResultLine] = []
    for item in result.results:
        usage = item.result.usage if item.result is not None else None
        if usage is not None:
            line_prompt = usage.prompt_tokens
            line_completion = usage.completion_tokens
            line_total = usage.total_tokens
            line_cache_read = cache_read_tokens_of(usage)
            prompt_tokens += line_prompt or 0
            completion_tokens += line_completion or 0
            cache_read_tokens += line_cache_read
            total_tokens += line_total or 0
        else:
            line_prompt = None
            line_completion = None
            line_total = None
            line_cache_read = None

        result_lines.append(
            _BatchResultLine(
                model=item.result.model if item.result is not None else batch_model,
                prompt_tokens=line_prompt,
                completion_tokens=line_completion,
                total_tokens=line_total,
                cache_read_tokens=line_cache_read,
                has_usage=usage is not None,
                error=BatchLineError.of(item.error) if item.error is not None else None,
            )
        )

    cost: Decimal | None = None
    line_costs: list[Decimal | None] = [None] * len(result_lines)
    if total_tokens:
        # Priced at the creator's organization rates, not the retriever's, under the instance and
        # model the batch was created against.
        pricing = await find_model_pricing(
            db,
            record.provider if record is not None else (provider if deployment_paid else provider_enum.value),
            record.model if record is not None else batch_model,
            organization_id=origin_organization_id,
            deployment_paid=deployment_paid,
        )
        if pricing:
            started = record.created_at if record is not None else datetime.fromtimestamp(batch.created_at, UTC)
            # Each line is priced alone because threshold tiers are per request; the batch is summed
            # exactly and rounded once (quantize=False).
            for index, line in enumerate(result_lines):
                if not line.has_usage:
                    continue
                line_prompt = line.prompt_tokens or 0
                line_completion = line.completion_tokens or 0
                line_cache_read = line.cache_read_tokens or 0
                line_costs[index] = calculate_token_cost(
                    apply_rules(pricing, PriceFacts(context=line_prompt, at=started, batch=True)).rate,
                    input_tokens=line_prompt,
                    output_tokens=line_completion,
                    cache_read_tokens=line_cache_read,
                    cache_tokens_included=True,
                    quantize=False,
                )
            cost, line_costs = allocate_rounded_total(line_costs)

    # A batch with billable tokens but no pricing row stays unaccounted so a later retrieval can
    # bill it; legacy batches log one aggregate row each time.
    owes_price = deployment_paid or not batch_exempt
    pricing_missing = record is not None and bool(total_tokens) and cost is None and owes_price
    if not pricing_missing:
        batch_usage_logs: list[UsageLog] = []
        if result_lines and record is not None:
            for line, line_cost in zip(result_lines, line_costs, strict=True):
                batch_usage_logs.append(
                    await log_batch_usage(
                        db=db,
                        api_key_id=api_key_id,
                        model=line.model,
                        provider=provider,
                        endpoint=USAGE_ENDPOINT_RESULTS,
                        user_id=user_id,
                        error=line.error.public["message"] if line.error is not None else None,
                        status_code=line.error.logged_status if line.error is not None else None,
                        prompt_tokens=line.prompt_tokens,
                        completion_tokens=line.completion_tokens,
                        total_tokens=line.total_tokens,
                        cache_read_tokens=line.cache_read_tokens,
                        cost=line_cost,
                        counts_toward_budget=not batch_exempt,
                        workspace_id=origin_workspace_id,
                        deployment_paid=deployment_paid,
                        data_location=record.data_location if record is not None else None,
                    )
                )
        else:
            batch_usage_logs.append(
                await log_batch_usage(
                    db=db,
                    api_key_id=api_key_id,
                    model=batch_model,
                    provider=provider,
                    endpoint=USAGE_ENDPOINT_RESULTS,
                    user_id=user_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    cache_read_tokens=cache_read_tokens,
                    cost=cost,
                    counts_toward_budget=not batch_exempt,
                    workspace_id=origin_workspace_id,
                    deployment_paid=deployment_paid,
                    data_location=record.data_location if record is not None else None,
                )
            )
        charge = None
        if deployment_paid and record is not None and origin_organization_id is not None:
            charge = deferred_charge(
                billing,
                organization_id=origin_organization_id,
                api_key_id=record.api_key_id,
                creator_user_id=record.user_id,
                provider=provider_enum,
                model=record.model,
            )
        await batch_results.account(
            batch_id=batch_id,
            recorded=record is not None,
            logs=batch_usage_logs,
            writer=log_writer,
            cost=cost,
            total_tokens=total_tokens,
            user_id=user_id,
            batch_exempt=batch_exempt,
            charge=charge,
            model=batch_model,
            description=f"{provider}:{batch_model}",
            release_hold=release_hold,
        )
    return result_lines, not pricing_missing
