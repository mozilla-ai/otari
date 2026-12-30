"""The provider charges for a video whether or not it is read; GIVE_UP_AFTER outlasts the hold,
which the billing port releases once it lapses.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from any_llm import LLMProvider, aretrieve_video
from any_llm.exceptions import InvalidRequestError, UnsupportedProviderError

from gateway.api.deps import build_video_job_service
from gateway.api.routes._passthrough import resolve_provider_by_name
from gateway.api.routes._settlement_sweep import settle_each
from gateway.api.routes.videos import settle_job
from gateway.core.database import release_session
from gateway.core.unit_of_work import create_unit_of_work_with_session
from gateway.log_config import logger
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.providers import hosted_implementation
from gateway.services.workspace_scope import organization_for_workspace_id

if TYPE_CHECKING:
    from gateway.container import Container
    from gateway.core.config import GatewayConfig
    from gateway.models.inference import VideoJobRecord

SETTLE_AFTER = timedelta(minutes=2)
GIVE_UP_AFTER = timedelta(days=7)
SWEEP_BATCH = 50


async def sweep_unsettled_videos(
    config: GatewayConfig, container: Container, *, now: datetime, limit: int = SWEEP_BATCH
) -> int:
    async with create_unit_of_work_with_session() as (session, uow):
        jobs = build_video_job_service(container, uow, session)
        records = await jobs.due_for_settlement(started_before=now - SETTLE_AFTER, limit=limit, now=now)
    return await settle_each(
        records,
        noun="video job",
        settle=lambda record: _settle_one(config, container, record),
        end_uncharged=lambda record: _end_uncharged(container, record),
        now=now,
        give_up_after=GIVE_UP_AFTER,
    )


async def _end_uncharged(container: Container, record: VideoJobRecord) -> bool:
    async with create_unit_of_work_with_session() as (session, uow):
        return await build_video_job_service(container, uow, session).end_uncharged(record.id, release_hold=None)


async def _settle_one(config: GatewayConfig, container: Container, record: VideoJobRecord) -> bool:
    async with create_unit_of_work_with_session() as (session, uow):
        jobs = build_video_job_service(container, uow, session)
        if record.workspace_id is None:
            ended = await jobs.end_uncharged(record.id, release_hold=None)
            if ended:
                logger.error(
                    "Video job %s ends uncharged: its workspace was deleted. Reconcile it upstream.", record.id
                )
            return ended
        organization_id = await organization_for_workspace_id(session, record.workspace_id)
        job = jobs.remembered(record)
        recorded = _recorded_implementation(record) if job is not None else None
        if recorded is not None:
            provider, deployment_paid = recorded, True
        else:
            provider, kwargs, deployment_paid = await resolve_provider_by_name(
                config,
                record.provider,
                port=container.resolve(ModelProviderPort, session, uow=uow),
                organization_id=organization_id,
                country_gate=None,
                workspace_id=record.workspace_id,
                accepted_work=True,
            )
        await release_session(session)
        if job is None:
            try:
                job = await aretrieve_video(provider, record.id, **kwargs)
            except InvalidRequestError:
                job = jobs.as_recorded(record)
                if job is None:
                    raise
            if job.status == "completed":
                await jobs.remember_completed(record, job)
        return await settle_job(
            record,
            job,
            jobs=jobs,
            billing=container.resolve(BillingPort, session),
            provider=provider,
            workspace_id=record.workspace_id,
            organization_id=organization_id,
            deployment_paid=deployment_paid,
        )


def _recorded_implementation(record: VideoJobRecord) -> LLMProvider | None:
    if not record.deployment_paid:
        return None
    try:
        return LLMProvider.from_string(hosted_implementation(record.provider) or record.provider)
    except UnsupportedProviderError:
        return None
