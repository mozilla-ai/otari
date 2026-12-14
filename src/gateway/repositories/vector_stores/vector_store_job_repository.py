"""Data access for the ingestion jobs: queuing one, and claiming, fencing and settling it for a worker."""

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Never

from sqlalchemy import select, update

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob, VectorStoreJobKind, VectorStoreJobStatus
from gateway.repositories.base_repository import BaseRepository


class VectorStoreJobRepository(BaseRepository[VectorStoreJob, Never, Never]):
    """Repository for ``vector_store_jobs`` rows."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreJob)

    async def enqueue(
        self, *, vector_store_id: str, file_id: str, kind: VectorStoreJobKind, api_key_id: str | None
    ) -> VectorStoreJob:
        """Stage a queued job, which a worker may claim from now on."""
        row = VectorStoreJob(vector_store_id=vector_store_id, file_id=file_id, kind=kind, api_key_id=api_key_id)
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

    async def claim_next(self, *, worker: str, now: datetime, lease_expired_before: datetime) -> VectorStoreJob | None:
        """Stage the claim of one ``ingest_file`` job, or None when none is waiting.

        A queued job whose ``run_after`` has passed comes first; otherwise a
        running job whose worker stopped reporting before ``lease_expired_before``
        is taken over. The row is locked with SKIP LOCKED, so two workers in two
        processes never take the same one, and the claim adds an attempt, which
        fences off the worker that held it before.
        """
        queued = (
            select(VectorStoreJob)
            .where(
                VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
                VectorStoreJob.status == VectorStoreJobStatus.QUEUED,
                VectorStoreJob.run_after <= now,
            )
            .order_by(VectorStoreJob.run_after, VectorStoreJob.id)
        )
        stale = (
            select(VectorStoreJob)
            .where(
                VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
                VectorStoreJob.status == VectorStoreJobStatus.RUNNING,
                VectorStoreJob.heartbeat_at < lease_expired_before,
            )
            .order_by(VectorStoreJob.heartbeat_at, VectorStoreJob.id)
        )
        for candidates in (queued, stale):
            result = await self.db.execute(
                candidates.limit(1).with_for_update(skip_locked=True).execution_options(populate_existing=True)
            )
            row = result.scalar_one_or_none()
            if row is None:
                continue
            # Conditional on what was read, for a database that ignores the row lock (SQLite).
            claimed = await self.db.execute(
                update(VectorStoreJob)
                .where(
                    VectorStoreJob.id == row.id,
                    VectorStoreJob.status == row.status,
                    VectorStoreJob.attempts == row.attempts,
                )
                .values(
                    status=VectorStoreJobStatus.RUNNING,
                    claimed_by=worker[:255],
                    claimed_at=now,
                    heartbeat_at=now,
                    attempts=row.attempts + 1,
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            if getattr(claimed, "rowcount", 0) != 1:
                continue
            await self.db.refresh(row)
            return row
        return None

    async def heartbeat(self, job_id: uuid.UUID, attempt: int, now: datetime) -> bool:
        """Stage a report that the claim of ``attempt`` is alive. False when it is no longer this worker's.

        A job that is gone (its file removed, its store deleted) or claimed again is not this worker's.
        """
        result = await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.id == job_id,
                VectorStoreJob.status == VectorStoreJobStatus.RUNNING,
                VectorStoreJob.attempts == attempt,
            )
            .values(heartbeat_at=now)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def held(self, job_id: uuid.UUID, attempt: int) -> VectorStoreJob | None:
        """The job, locked until the transaction ends, only while the claim of ``attempt`` still holds it."""
        result = await self.db.execute(
            select(VectorStoreJob)
            .where(
                VectorStoreJob.id == job_id,
                VectorStoreJob.status == VectorStoreJobStatus.RUNNING,
                VectorStoreJob.attempts == attempt,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def change(self, row: VectorStoreJob, values: dict[str, Any]) -> VectorStoreJob:
        """Stage new values on a job."""
        await self.update(row, values)
        return row
