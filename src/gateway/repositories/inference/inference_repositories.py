from dataclasses import dataclass
from typing import Self

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.inference.batch_repository import BatchRepository
from gateway.repositories.inference.country_database_repository import CountryDatabaseRepository
from gateway.repositories.inference.idempotency_repository import IdempotencyRepository
from gateway.repositories.inference.video_job_repository import VideoJobRepository


@dataclass(frozen=True)
class InferenceRepositories:
    idempotency: IdempotencyRepository
    country_database: CountryDatabaseRepository
    video_jobs: VideoJobRepository
    batches: BatchRepository

    @classmethod
    def on(cls, uow: UnitOfWork) -> Self:
        return cls(
            idempotency=IdempotencyRepository(uow),
            country_database=CountryDatabaseRepository(uow),
            video_jobs=VideoJobRepository(uow),
            batches=BatchRepository(uow),
        )
