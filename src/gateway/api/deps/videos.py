import uuid
from functools import partial
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import PortSessionDep, UnitOfWorkDep, get_container
from gateway.container import Container
from gateway.core.unit_of_work import UnitOfWork
from gateway.ports.usage_signal_port import UsageSignalPort
from gateway.repositories.inference import InferenceRepositories
from gateway.services.budgets import record_external_spend
from gateway.services.inference import VideoJobService, VideoRateLookup
from gateway.services.pricing_service import ResolvedPricing, resolve_model_pricing
from gateway.services.usage_and_telemetry import VideoUsageWriter


def _video_rate_lookup(db: AsyncSession) -> VideoRateLookup:

    async def rate(
        provider: str, model: str, *, organization_id: uuid.UUID | None, deployment_paid: bool
    ) -> ResolvedPricing | None:
        return await resolve_model_pricing(
            db, provider, model, organization_id=organization_id, deployment_paid=deployment_paid
        )

    return rate


def build_video_job_service(container: Container, uow: UnitOfWork, db: AsyncSession) -> VideoJobService:
    return VideoJobService(
        uow,
        InferenceRepositories.on(uow).video_jobs,
        usage=VideoUsageWriter(uow, container.resolve(UsageSignalPort, db)),
        fold_spend=partial(record_external_spend, db),
        rate=_video_rate_lookup(db),
    )


def get_video_job_service(request: Request, uow: UnitOfWorkDep, db: PortSessionDep) -> VideoJobService:
    return build_video_job_service(get_container(request), uow, db)


VideoJobServiceDep = Annotated[VideoJobService, Depends(get_video_job_service)]
