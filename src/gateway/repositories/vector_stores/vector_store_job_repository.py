"""Data access for the ingestion jobs: queuing one, and claiming, fencing and settling it for a worker."""

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Never

from sqlalchemy import case, delete, false, or_, select, update

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob, VectorStoreJobKind, VectorStoreJobStatus
from gateway.repositories.base_repository import BaseRepository


class VectorStoreJobRepository(BaseRepository[VectorStoreJob, Never, Never]):
    """Repository for ``vector_store_jobs`` rows.

    SQLite has no row locks, so each locking read there first runs a write that matches no row: the
    transaction then holds the engine's one write lock until it ends, and a second caller waits for the first
    to commit and reads what it wrote.
    """

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreJob)

    async def enqueue(
        self,
        *,
        vector_store_id: str,
        file_id: str,
        kind: VectorStoreJobKind,
        api_key_id: str | None,
        client_country: str | None = None,
    ) -> VectorStoreJob:
        """Stage a queued job, which a worker may claim from now on."""
        row = VectorStoreJob(
            vector_store_id=vector_store_id,
            file_id=file_id,
            kind=kind,
            api_key_id=api_key_id,
            client_country=client_country,
        )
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

        Two kinds are waiting: a queued job whose ``run_after`` has passed, and a
        running job whose worker stopped reporting before ``lease_expired_before``,
        which is taken over. Both are taken in the order they became ready, a
        stale job counting from its last report (a lease early, which only moves
        it forward), so neither kind can starve the other. The row is locked with
        SKIP LOCKED, so two workers in two processes never take the same one, and
        the claim adds an attempt, which fences off the worker that held it before.
        """
        queued = (VectorStoreJob.status == VectorStoreJobStatus.QUEUED) & (VectorStoreJob.run_after <= now)
        stale = (VectorStoreJob.status == VectorStoreJobStatus.RUNNING) & (
            VectorStoreJob.heartbeat_at < lease_expired_before
        )
        ready_since = case(
            (VectorStoreJob.status == VectorStoreJobStatus.QUEUED, VectorStoreJob.run_after),
            else_=VectorStoreJob.heartbeat_at,
        )
        candidates = (
            select(VectorStoreJob)
            .where(VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE, or_(queued, stale))
            .order_by(ready_since, VectorStoreJob.id)
            .limit(1)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreJob).where(false()))
        # A lost race moves on to the next candidate.
        for _ in range(3):
            row = (await self.db.execute(candidates)).scalar_one_or_none()
            if row is None:
                return None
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
            if getattr(claimed, "rowcount", 0) == 1:
                await self.db.refresh(row)
                return row
        return None

    async def release(self, job_id: uuid.UUID, attempt: int, now: datetime) -> bool:
        """Stage handing a claimed job back to the queue without spending its attempt, as at shutdown.

        The attempt is counted as uncounted rather than taken back, so the next claim holds a number of its
        own and a late step of this one cannot pass for it. Conditional on the claim of ``attempt`` still
        holding it. False when it does not.
        """
        result = await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.id == job_id,
                VectorStoreJob.status == VectorStoreJobStatus.RUNNING,
                VectorStoreJob.attempts == attempt,
            )
            .values(
                status=VectorStoreJobStatus.QUEUED,
                uncounted_attempts=VectorStoreJob.uncounted_attempts + 1,
                claimed_by=None,
                heartbeat_at=None,
                run_after=now,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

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
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreJob).where(false()))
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

    async def next_kept_due(self, now: datetime) -> VectorStoreJob | None:
        """A failed job whose kept chunks are due to go, locked, skipping one another worker is sweeping."""
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreJob).where(false()))
        result = await self.db.execute(
            select(VectorStoreJob)
            .where(
                VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                VectorStoreJob.kept_until.is_not(None),
                VectorStoreJob.kept_until <= now,
            )
            .order_by(VectorStoreJob.kept_until, VectorStoreJob.id)
            .limit(1)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def settle(self, job_id: uuid.UUID, attempt: int, values: dict[str, Any]) -> bool:
        """Stage ``values`` on the job only while the claim of ``attempt`` still holds it. False when it does not.

        A worker whose lease was taken over can therefore never overwrite the new claim's job.
        """
        result = await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.id == job_id,
                VectorStoreJob.status == VectorStoreJobStatus.RUNNING,
                VectorStoreJob.attempts == attempt,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def locked(self, job_id: uuid.UUID) -> VectorStoreJob | None:
        """The job read fresh, locked until the transaction ends."""
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreJob).where(false()))
        result = await self.db.execute(
            select(VectorStoreJob)
            .where(VectorStoreJob.id == job_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def latest_for_file(self, vector_store_id: str, file_id: str) -> VectorStoreJob | None:
        """A file's newest job, or None."""
        jobs = await self.for_file(vector_store_id, file_id)
        return jobs[-1] if jobs else None

    async def requeue_kept(
        self, job_id: uuid.UUID, *, attempts: int, kept_until: datetime | None, values: dict[str, Any]
    ) -> bool:
        """Stage ``values`` on a failed job only while it stands as it was read: failed, after ``attempts``
        claims, its kept chunks due at ``kept_until``. False when it moved, as when the retention sweep took it.
        """
        result = await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.id == job_id,
                VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                VectorStoreJob.attempts == attempts,
                VectorStoreJob.kept_until.is_(None) if kept_until is None else VectorStoreJob.kept_until == kept_until,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def change(self, row: VectorStoreJob, values: dict[str, Any]) -> VectorStoreJob:
        """Stage new values on a job."""
        await self.update(row, values)
        return row
