"""Data access for the ingestion jobs a worker will claim. This module only queues them; nothing claims one yet."""

from collections.abc import Sequence
from typing import Never

from sqlalchemy import select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob, VectorStoreJobKind
from gateway.repositories.base_repository import BaseRepository


class VectorStoreJobRepository(BaseRepository[VectorStoreJob, Never, Never]):
    """Repository for ``vector_store_jobs`` rows."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreJob)

    async def enqueue(self, *, vector_store_id: str, file_id: str, kind: VectorStoreJobKind) -> VectorStoreJob:
        """Stage a queued job, which a worker may claim from now on."""
        row = VectorStoreJob(vector_store_id=vector_store_id, file_id=file_id, kind=kind)
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def for_file(self, vector_store_id: str, file_id: str) -> Sequence[VectorStoreJob]:
        """A file's jobs, oldest first."""
        result = await self.db.execute(
            select(VectorStoreJob)
            .where(VectorStoreJob.vector_store_id == vector_store_id, VectorStoreJob.file_id == file_id)
            .order_by(VectorStoreJob.created_at, VectorStoreJob.id)
        )
        return result.scalars().all()
