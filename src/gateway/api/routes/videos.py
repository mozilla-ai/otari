"""OpenAI-shaped video generation: start a job, poll it, fetch its video, and list the caller's jobs.

A video takes minutes, so every provider returns a job first. ``POST /videos``
starts one through any-llm and returns it, ``GET /videos/{video_id}`` reads it
back from the provider that runs it, ``GET /videos/{video_id}/content`` serves
the finished video's bytes, and ``GET /videos`` lists the caller's own jobs
from the gateway's records.

Billing follows the batch pattern. Starting a job runs the pass-through
scaffold (auth, rate limit, model access, the budget reservation, the hosted
credential ladder, the usage row) with the estimate for the length asked for at
the model's per-second video rate, and settles at no cost: the length is known
only when the job completes. On a credential the deployment pays for, that
estimate is held on the organization's funds until the job is charged or
fails, so concurrent jobs cannot all start on the same funds. The first
retrieval, or the settlement sweep (``_video_settlement``), that finds the job
completed bills it once through the video job service, which owns the length,
the price and the claim: a job whose length nobody states is billed what the
provider charged, else the length the estimate assumed. A model with no
per-second video rate is refused before the job starts.

A completed job is remembered on its record, so a later read answers from it
even where the provider keeps no job to look up, as DeepInfra does. A record
that kept no output address, because the provider returned the video inline,
does not answer a read: the provider is asked again.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any

from any_llm import AnyLLM, LLMProvider, aretrieve_video, avideo_generation
from any_llm.exceptions import InvalidRequestError
from any_llm.types.video import VideoJob, VideoOutput
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from gateway.api.deps import (
    BudgetServiceDep,
    PortSessionDep,
    VideoJobServiceDep,
    billing_port_on,
    get_config,
    get_log_writer,
    model_provider_port_on,
    verify_api_key_or_master_key,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import country_gate_for, database_error
from gateway.api.routes._passthrough import provider_call_failure, resolve_provider_by_name, run_passthrough
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.error_codes import PRICING_REQUIRED, error_headers
from gateway.inflight import track_request
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.inference import VideoJobRecord
from gateway.models.pricing import ModelPricing
from gateway.ports.billing_port import FUNDS_CHECK_UNAVAILABLE_DETAIL, BillingPort
from gateway.repositories.tenancy import OrgProviderKeyRepository, WorkspaceRepository
from gateway.schemas.inference import (
    VideoError,
    VideoGenerationRequest,
    VideoJobList,
    VideoJobResponse,
    VideoJobSummary,
)
from gateway.services.budgets import BudgetService
from gateway.services.inference import (
    ESTIMATED_VIDEO_SECONDS,
    VIDEO_BILLING,
    DeferredChargeError,
    DeploymentCharge,
    VideoJobService,
    deferred_charge,
)
from gateway.services.log_writer import LogWriter
from gateway.services.pricing import PriceFacts, estimate_video_cost, video_rate
from gateway.services.provider_kwargs import ResolvedProvider, serves_on_organization_key
from gateway.services.providers import hosted_implementation
from gateway.services.upstream_redaction import redact_upstream_message
from gateway.services.workspace_scope import organization_for_workspace_id, resolve_workspace_id
from gateway.types.key_scope import KeyScope

router = APIRouter(prefix="/videos", tags=["videos"])

# See chat.USAGE_ENDPOINT. A job writes one row when it starts and one when its
# completion is billed.
USAGE_ENDPOINT = "/v1/videos"
USAGE_ENDPOINT_COMPLETED = "/v1/videos/completed"

# How long a deployment-paid job's hold on its estimate lasts: past any render,
# with room for the settlement sweep to end it first.
VIDEO_HOLD = timedelta(hours=26)

ConfigDep = Annotated[GatewayConfig, Depends(get_config)]
LogWriterDep = Annotated[LogWriter, Depends(get_log_writer)]


def no_video_price_detail(model: str) -> str:
    """The 402 body for a video model with no per-second price: what is missing and how to set it."""
    return (
        f"Model '{model}' has no per-second video price, so a video cannot be billed. Add a rates block that "
        f"prices video output per second (POST {API_ROOT}/pricing, or the pricing section of config.yml)."
    )


def job_response(job: VideoJob, *, provider: str) -> VideoJobResponse:
    """The job as the caller sees it: what the provider reports, under the instance that runs it.

    A failed job's message is the provider's own, redacted and capped as any upstream message is.
    """
    error = (
        None
        if job.error is None
        else VideoError(message=redact_upstream_message(job.error.message), code=job.error.code)
    )
    return VideoJobResponse(
        id=job.id,
        model=job.model,
        provider=provider,
        status=job.status,
        created_at=job.created_at,
        completed_at=job.completed_at,
        progress=job.progress,
        seconds=job.seconds,
        size=job.size,
        error=error,
    )


@router.post("", response_model=VideoJobResponse, openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
async def create_video(
    raw_request: Request,
    response: Response,
    request: VideoGenerationRequest,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: PortSessionDep,
    config: ConfigDep,
    log_writer: LogWriterDep,
    jobs: VideoJobServiceDep,
    budgets: BudgetServiceDep,
) -> VideoJobResponse:
    """Start a video generation job.

    The job is returned at once. Poll ``GET /api/v1/videos/{video_id}`` until
    its status is ``completed``, then fetch the video from
    ``GET /api/v1/videos/{video_id}/content``. The model must have a per-second
    video price, from the catalog or set through the pricing API; one with none
    is refused with 402. The length asked for is reserved against the budget at
    that price while the job starts, and the job is billed when a retrieval
    finds it completed. A provider that renders inside this call returns the
    job already completed, billed, and ready for its content.

    Authentication modes:
    - Master key + user field: Use specified user (must exist)
    - API key + user field: Use specified user (must exist)
    - API key without user field: Use the shared "default" user
    - Service key: a ``user`` field names one of the key owner's end users,
      created on first use on the budget ``Otari-End-User-Budget`` names (or
      the key's default), and the job is reserved against that end user's budget.
    """
    api_key, _ = auth_result
    estimated_seconds = request.seconds if request.seconds is not None else ESTIMATED_VIDEO_SECONDS
    forward = request.model_dump(exclude_unset=True, exclude={"model", "prompt", "user"})

    async def call_provider(resolved: ResolvedProvider) -> VideoJob:
        return await avideo_generation(
            resolved.model, request.prompt, provider=resolved.provider, **resolved.kwargs, **forward
        )

    def refuse_model(resolved: ResolvedProvider) -> HTTPException | None:
        if getattr(AnyLLM.get_provider_class(resolved.provider), "SUPPORTS_VIDEO_GENERATION", False):
            return None
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Provider '{resolved.provider.value}' does not support video generation",
        )

    def refuse_unpriced(pricing: ModelPricing | None) -> HTTPException | None:
        if video_rate(pricing) is not None:
            return None
        return HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=no_video_price_detail(request.model),
            headers=error_headers(PRICING_REQUIRED),
        )

    # A provider takes a size where it takes no resolution; a price's rules name either as the resolution.
    resolution = request.resolution or request.size
    # A job is billed at the rules of the time it started, which a render inside the start call outlasts.
    started = datetime.now(UTC)
    input_video = bool(request.reference_videos)
    facts = PriceFacts(
        resolution=resolution,
        aspect_ratio=request.aspect_ratio,
        duration=estimated_seconds,
        at=started,
        input_video=input_video,
        generate_audio=request.generate_audio,
    )
    outcome = await run_passthrough(
        endpoint=USAGE_ENDPOINT,
        raw_request=raw_request,
        response=response,
        auth_result=auth_result,
        db=db,
        config=config,
        log_writer=log_writer,
        model=request.model,
        user=request.user,
        budgets=budgets,
        call_provider=call_provider,
        request_params=request.model_fields_set,
        estimate=lambda pricing: estimate_video_cost(pricing, estimated_seconds, facts=facts),
        billing=VIDEO_BILLING,
        refuse_model=refuse_model,
        refuse_unpriced=refuse_unpriced,
        relabel=False,
        keep_hold=VIDEO_HOLD,
    )
    job = outcome.result
    try:
        await jobs.record(
            video_id=job.id,
            provider=outcome.resolved.instance,
            model=outcome.resolved.model,
            user_id=outcome.user_id,
            api_key_id=api_key.id if api_key else None,
            workspace_id=outcome.workspace_id,
            seconds=request.seconds,
            counts_toward_budget=api_key is None or not api_key.exclude_from_budget,
            resolution=resolution,
            aspect_ratio=request.aspect_ratio,
            input_video=input_video,
            generate_audio=request.generate_audio,
            created_at=started,
            deployment_paid=outcome.resolved.deployment_paid,
            held=outcome.held,
            hold_id=outcome.hold_id,
            # Whether an organization's own credential ran this job, so its output keeps that rule for good.
            on_tenant_credential=outcome.resolved.on_organization_key,
        )
    except DATABASE_ERRORS as exc:
        raise database_error("Recording the video job", exc) from exc
    if job.status == "failed":
        charge = outcome.deployment_charge
        try:
            await jobs.end_uncharged(job.id, release_hold=None if charge is None else charge.release)
        except DATABASE_ERRORS as exc:
            # The job stays recorded with its hold, so a read or the sweep ends it.
            logger.warning("Could not end failed video job %s: %s", job.id, describe_database_error(exc))
    elif job.status == "completed":
        # A provider that renders inside the start call reports the length now,
        # and may have no job to read back later, so the result is kept and the
        # bill lands here.
        record = await jobs.find(job.id)
        if record is not None:
            await jobs.remember_completed(record, job)
            charge = outcome.deployment_charge
            try:
                await _settle(
                    record,
                    job,
                    jobs=jobs,
                    workspace_id=outcome.workspace_id,
                    organization_id=await organization_for_workspace_id(db, outcome.workspace_id),
                    deployment_charge=charge,
                    release_hold=None if charge is None else charge.release,
                )
            except DeferredChargeError:
                # The job is recorded unsettled, so a read or the sweep charges it.
                pass
    return job_response(job, provider=outcome.resolved.instance)


async def _settle(
    record: VideoJobRecord,
    job: VideoJob,
    *,
    jobs: VideoJobService,
    workspace_id: uuid.UUID,
    organization_id: uuid.UUID | None,
    deployment_charge: DeploymentCharge | None,
    release_hold: Callable[[Decimal, str], Awaitable[None]] | None,
) -> bool:
    """Bill a completed job once through the service, ending its hold and charging the deployment where it paid.

    True when this call billed it, as at :meth:`VideoJobService.settle_completed`.

    Raises:
        DeferredChargeError: If the charge fails, which leaves the job unbilled.

    """
    charge_deployment = None
    if deployment_charge is not None:

        async def charge_deployment(cost: Decimal | None) -> None:
            # Keyed by the job, so a settlement retried after a commit that raised charges it once.
            await deployment_charge.charge_owed(
                cost,
                model=record.model,
                description=f"{record.provider}:{record.model}",
                expects_cost=True,
                key=f"video:{record.id}",
            )

    return await jobs.settle_completed(
        record,
        reported_seconds=job.seconds,
        reported_cost=job.cost,
        endpoint=USAGE_ENDPOINT_COMPLETED,
        workspace_id=workspace_id,
        organization_id=organization_id,
        deployment_paid=deployment_charge is not None,
        charge_deployment=charge_deployment,
        release_hold=release_hold,
    )


async def _readable_user_ids(api_key: APIKey | None, record: VideoJobRecord, *, budgets: BudgetService) -> list[str]:
    """The users a key reads this job as: its own user, and the end user a service key started it for.

    A job started by a service key naming an end user is stored under that end
    user's id, so the key that started it reads it only when that end user is
    one of its owner's. Another tenant's end user never is, so this widens
    nothing across tenants.
    """
    if api_key is None or not api_key.user_id:
        return []
    user_ids = [str(api_key.user_id)]
    if (
        api_key.is_service_key
        and record.user_id != api_key.user_id
        and await budgets.has_end_user(api_key=api_key, user_id=record.user_id)
    ):
        user_ids.append(record.user_id)
    return user_ids


async def _retrieve(
    video_id: str,
    *,
    raw_request: Request,
    auth_result: tuple[APIKey | None, bool],
    db: PortSessionDep,
    config: GatewayConfig,
    jobs: VideoJobService,
    budgets: BudgetService,
) -> tuple[VideoJobRecord, VideoJob, LLMProvider, dict[str, Any], bool]:
    """The job as its record remembers it, else as the provider reports it, for a caller allowed to see it.

    A completed job is billed once. Also gives the implementation and
    credentials a further call on the job dispatches with, and whether that
    credential is an organization's own.
    """
    api_key, is_master_key = auth_result
    found = await jobs.find(video_id)
    user_ids = [] if is_master_key or found is None else await _readable_user_ids(api_key, found, budgets=budgets)
    record = jobs.authorize(
        found,
        video_id,
        user_ids=user_ids,
        workspace_id=api_key.workspace_id if api_key else None,
        is_master_key=is_master_key,
    )
    # The job's own workspace, so credentials and rates follow the organization that started it.
    workspace_id = record.workspace_id if record.workspace_id is not None else await resolve_workspace_id(db, api_key)
    organization_id = await organization_for_workspace_id(db, workspace_id)
    provider, kwargs, deployment_paid = await resolve_provider_by_name(
        config,
        record.provider,
        port=model_provider_port_on(raw_request, db),
        organization_id=organization_id,
        country_gate=await country_gate_for(config, raw_request, db, organization_id, api_key=api_key),
        workspace_id=workspace_id,
    )
    on_organization_key = serves_on_organization_key(config, record.provider, provider, workspace_id=workspace_id)
    # The provider call can outlast a completion, and the billing after it
    # opens its own transaction, so the connection goes back to the pool here.
    await release_session(db)
    track_request(
        raw_request,
        endpoint=USAGE_ENDPOINT,
        model=record.model,
        provider=record.provider,
        user_id=record.user_id,
        api_key_id=api_key.id if api_key else None,
    )
    job = jobs.remembered(record)
    if job is None:
        try:
            job = await aretrieve_video(provider, video_id, **kwargs)
        except InvalidRequestError:
            # A provider that keeps no job to look up, as DeepInfra does, raises
            # this for a job it has forgotten, which it does for one whose video
            # it returned inline. The record still states how it ended, and the
            # bytes are no longer reachable. Any other failure says nothing about
            # the job, so it stays a provider failure rather than reading as the
            # record.
            job = jobs.as_recorded(record)
            if job is None:
                logger.error("Video retrieve failed for %s (%s)", record.provider, InvalidRequestError.__name__)
                raise provider_call_failure(InvalidRequestError("the provider does not hold this video job")) from None
            logger.info("Video %s is no longer held by %s; it reads from its record", video_id, record.provider)
        except Exception as exc:
            logger.error("Video retrieve failed for %s (%s)", record.provider, type(exc).__name__)
            raise provider_call_failure(exc) from exc
        if job.status == "completed":
            await jobs.remember_completed(record, job)
    try:
        await settle_job(
            record,
            job,
            jobs=jobs,
            billing=billing_port_on(raw_request, db),
            provider=provider,
            workspace_id=workspace_id,
            organization_id=organization_id,
            deployment_paid=deployment_paid,
        )
    except DeferredChargeError as exc:
        # Nothing was billed, so the job is charged when it is read again or by the sweep.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=FUNDS_CHECK_UNAVAILABLE_DETAIL
        ) from exc
    return record, job, provider, kwargs, on_organization_key


async def settle_job(
    record: VideoJobRecord,
    job: VideoJob,
    *,
    jobs: VideoJobService,
    billing: BillingPort,
    provider: LLMProvider,
    workspace_id: uuid.UUID,
    organization_id: uuid.UUID | None,
    deployment_paid: bool,
) -> bool:
    """Bill a job the provider reports completed, once, or end one it reports failed; either ends its hold.

    True once the job is billed or ended. A job still running, or completed
    with no price to bill it at, is left for a later read or the settlement sweep.
    ``deployment_paid`` is the provider's funding now, which counts only for a
    job recorded before its start's funding was kept.

    Raises:
        DeferredChargeError: If the charge fails, which leaves the job unbilled.

    """

    async def release_hold(held: Decimal, hold_id: str) -> None:
        if organization_id is not None:
            await billing.release_hold(organization_id=organization_id, amount=held, hold_id=hold_id)

    if job.status == "failed":
        if record.ended_at is None and record.accounted_at is None:
            await jobs.end_uncharged(record.id, release_hold=release_hold)
        return True
    if job.status != "completed":
        return False
    if record.accounted_at is not None:
        return True
    if record.deployment_paid is not None:
        deployment_paid = record.deployment_paid
    deployment_charge = None
    if deployment_paid and organization_id is not None:
        deployment_charge = deferred_charge(
            billing,
            organization_id=organization_id,
            api_key_id=record.api_key_id,
            creator_user_id=record.user_id,
            provider=provider,
            model=record.model,
        )
    return await _settle(
        record,
        job,
        jobs=jobs,
        workspace_id=workspace_id,
        organization_id=organization_id,
        deployment_charge=deployment_charge,
        release_hold=release_hold,
    )


@router.get("/{video_id}", response_model=VideoJobResponse, openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
async def retrieve_video(
    video_id: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: PortSessionDep,
    config: ConfigDep,
    jobs: VideoJobServiceDep,
    budgets: BudgetServiceDep,
) -> VideoJobResponse:
    """The job's status, from its record once it completed, else from the provider that runs it.

    The first retrieval that finds the job completed bills its length at the
    model's per-second video price. A job whose length neither the provider
    nor the request states is billed what the provider charged for it, else
    the length its reservation assumed. A key reads only the jobs its user
    started in its workspace, and a service key also those it started for its
    owner's end users; the master key reads any job.
    """
    record, job, _, _, _ = await _retrieve(
        video_id, raw_request=raw_request, auth_result=auth_result, db=db, config=config, jobs=jobs, budgets=budgets
    )
    return job_response(job, provider=record.provider)


@router.get(
    "/{video_id}/content",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {"content": {"video/*": {}}, "description": "The video, in the provider's media type"},
        status.HTTP_409_CONFLICT: {
            "description": (
                "The job has not completed, or it completed with no downloadable output: the provider returned the "
                "video inline only, and may or may not still hold the job"
            )
        },
        status.HTTP_502_BAD_GATEWAY: {"description": "LLM provider error"},
    },
    openapi_extra=key_scope(KeyScope.INFERENCE_RUN),
)
async def retrieve_video_content(
    video_id: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: PortSessionDep,
    config: ConfigDep,
    jobs: VideoJobServiceDep,
    budgets: BudgetServiceDep,
) -> Response:
    """The finished video's bytes, in the provider's media type.

    Reads the job first, so a completed job is billed here as it would be on
    ``GET /api/v1/videos/{video_id}``. A job still running, or one that failed,
    is a 409 naming its status. A job whose provider returned the video inline,
    with no URL saved from a later response, is asked of the provider on each
    read. A completion with no downloadable output is a 409 whether the provider
    still holds the job or has forgotten it: Otari keeps no video bytes of its own.
    """
    record, job, provider, kwargs, on_organization_key = await _retrieve(
        video_id, raw_request=raw_request, auth_result=auth_result, db=db, config=config, jobs=jobs, budgets=budgets
    )
    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Video '{video_id}' is not yet complete (status: {job.status}). "
                f"Call GET {API_ROOT}/videos/{video_id} to check the current status."
            ),
        )
    if not job.outputs:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Video '{video_id}' completed, but the provider returned no downloadable output: Otari keeps no "
                f"video bytes of its own."
            ),
        )
    output = job.outputs[0]
    provider_name = record.provider  # read before a write that can expire the record
    # A job records whether an organization's credential ran it, and that outlives a later key change.
    if record.on_tenant_credential is None:
        on_tenant_credential = await _unrecorded_on_tenant_credential(config, record, db)
    else:
        on_tenant_credential = record.on_tenant_credential
    private_hosts = config.provider_allow_private_hosts and not on_tenant_credential
    operator_instance = provider is LLMProvider.GEMINI and not on_tenant_credential
    try:
        content = await jobs.download_output(
            output, provider, kwargs, allow_private_hosts=private_hosts, operator_instance=operator_instance
        )
    except Exception as exc:
        # A record answered from memory may hold an address that has since expired.
        fresh = await _fresh_output(record, provider, kwargs, jobs) if record.completed_at is not None else None
        if fresh is None:
            logger.error("Video download failed for %s (%s)", provider_name, type(exc).__name__)
            raise provider_call_failure(exc) from exc
        output = fresh
        try:
            content = await jobs.download_output(
                output, provider, kwargs, allow_private_hosts=private_hosts, operator_instance=operator_instance
            )
        except Exception as retry_exc:
            logger.error("Video download failed for %s (%s)", provider_name, type(retry_exc).__name__)
            raise provider_call_failure(retry_exc) from retry_exc
    return Response(content=content, media_type=output.mime_type)


async def _unrecorded_on_tenant_credential(config: GatewayConfig, record: VideoJobRecord, db: PortSessionDep) -> bool:
    """Whether a job that recorded no credential ran on an organization's, judged from what can still tell.

    A record written before the decision was kept holds an output URL its endpoint
    reported, which is what has to stay public. Only a provider the deployment
    names as a ``providers:`` instance, or a hosted provider's name that no key of
    the organization ever answered to, is the deployment's alone, so a key
    archived since still marks the job as the organization's.
    """
    if record.provider in config.providers:
        return False
    if hosted_implementation(record.provider) is None:
        return True
    if record.workspace_id is None:
        return True
    workspaces = await WorkspaceRepository(db).get_by_ids([record.workspace_id])
    if not workspaces:
        return True
    named = OrgProviderKeyRepository(db).any_under_prefix(workspaces[0].organization_id, record.provider)
    return bool(await named)


async def _fresh_output(
    record: VideoJobRecord, provider: LLMProvider, kwargs: dict[str, Any], jobs: VideoJobService
) -> VideoOutput | None:
    """The video's address as the provider reports it now, or None when it gives no new one."""
    try:
        job = await aretrieve_video(provider, record.id, **kwargs)
    except Exception as exc:
        logger.warning("Video retrieve for a fresh address failed for %s (%s)", provider, type(exc).__name__)
        return None
    if job.status != "completed":
        return None
    return await jobs.remember_output(record, job)


@router.get("", response_model=VideoJobList, openapi_extra=key_scope(KeyScope.INFERENCE_RUN))
async def list_videos(
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    jobs: VideoJobServiceDep,
    limit: Annotated[int, Query(ge=1, le=100, description="How many of the newest jobs to list")] = 20,
) -> VideoJobList:
    """The caller's video jobs, newest first, from the gateway's own records.

    A key sees the jobs its user started in its workspace, and a service key
    also those it started for its owner's end users; the master key sees every
    job. The records say what the gateway knows without asking a provider; a
    job's status is ``GET /api/v1/videos/{video_id}``'s.
    """
    api_key, is_master_key = auth_result
    if not is_master_key and api_key is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    owner = None if is_master_key else api_key
    records = await jobs.page(
        user_id=None if owner is None else str(owner.user_id),
        end_user_of=str(owner.user_id) if owner is not None and owner.is_service_key else None,
        workspace_id=None if owner is None else owner.workspace_id,
        limit=limit,
    )
    return VideoJobList(
        data=[
            VideoJobSummary(
                id=record.id,
                model=record.model,
                provider=record.provider,
                created_at=record.created_at,
                seconds=record.seconds,
                billed=record.accounted_at is not None,
            )
            for record in records
        ]
    )
