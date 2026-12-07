"""The batch results service, for a request and for the worker that settles batches nobody reads back."""

from functools import partial
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import PortSessionDep, UnitOfWorkDep
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.inference import InferenceRepositories
from gateway.repositories.usage_and_telemetry import UsageLogRepository
from gateway.services.budgets import record_external_spend
from gateway.services.inference import BatchResultsService


def build_batch_results_service(uow: UnitOfWork, db: AsyncSession) -> BatchResultsService:
    """Build the batch-results accounting service on ``uow``, whose session ``db`` is, for a request or a worker."""
    return BatchResultsService(
        uow,
        InferenceRepositories.on(uow).batches,
        UsageLogRepository(uow),
        fold_spend=partial(record_external_spend, db),
    )


def get_batch_results_service(db: PortSessionDep, uow: UnitOfWorkDep) -> BatchResultsService:
    """Build the batch-results accounting service on the request's Unit of Work.

    The claim, the usage rows and the spend fold land on the request's session,
    in one commit, as a video job's settlement does.
    """
    return build_batch_results_service(uow, db)


BatchResultsServiceDep = Annotated[BatchResultsService, Depends(get_batch_results_service)]
