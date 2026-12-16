"""Data access for the ingestion jobs: queuing one, and claiming, fencing and settling it for a worker."""

import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Never

from sqlalchemy import Select, delete, false, func, literal_column, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased

from gateway.core.database import database_refusal
from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob, VectorStoreJobKind, VectorStoreJobStatus
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import FOREIGN_KEY_VIOLATION, CallerGone

# Since when a job of each claimable status has been ready. A stale one counts from its last report.
_READY_SINCE = {
    VectorStoreJobStatus.QUEUED: VectorStoreJob.run_after,
    VectorStoreJobStatus.RUNNING: VectorStoreJob.heartbeat_at,
}


_CALLER_FKS = ("fk_vector_store_jobs_api_key", "fk_vector_store_jobs_user")


@asynccontextmanager
async def _naming_the_caller() -> AsyncIterator[None]:
    """Around a write of a job: says so when the key or user it names is gone."""
    try:
        yield
    except IntegrityError as exc:
        code, constraint = database_refusal(exc)
        # SQLite names no constraint. The caller holds the job's store and file, so only these two can be missing.
        if code in FOREIGN_KEY_VIOLATION and constraint in (*_CALLER_FKS, None):
            raise CallerGone from exc
        raise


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
        workspace_id: uuid.UUID,
        file_id: str,
        kind: VectorStoreJobKind,
        api_key_id: str | None,
        user_id: str | None,
        client_country: str | None = None,
    ) -> VectorStoreJob:
        """Stage a queued job, which a worker may claim from now on.

        Its first generation is its own id, as every job's was before generations had a column of their own; a
        new one is drawn only on a takeover or after an unconfirmed write.

        Raises:
            CallerGone: the key or its user was deleted meanwhile. The caller holds the store and the file.
        """
        job_id = uuid.uuid4()
        row = VectorStoreJob(
            id=job_id,
            generation=job_id,
            vector_store_id=vector_store_id,
            workspace_id=workspace_id,
            file_id=file_id,
            kind=kind,
            api_key_id=api_key_id,
            user_id=user_id,
            client_country=client_country,
        )
        self.db.add(row)
        async with _naming_the_caller():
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

    @staticmethod
    def claim_probe(
        status: VectorStoreJobStatus,
        *,
        now: datetime,
        lease_expired_before: datetime,
        below_cap: int = 0,
    ) -> Select[Any]:
        """The job of ``status`` that has been ready longest: a queued one, or a running one whose lease ran out.

        Read off that status's partial index and stopped at the first row, however many wait. With ``below_cap``,
        only a job of a workspace with fewer than that many running under a live lease.
        """
        # Written into the statement: a partial index is used only where the planner can see its condition holds.
        is_status = VectorStoreJob.status == literal_column(f"'{status.value}'")
        since = _READY_SINCE[status]
        ready = since <= now if status == VectorStoreJobStatus.QUEUED else since < lease_expired_before
        query = select(VectorStoreJob).where(is_status, ready, VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE)
        if below_cap > 0:
            running = aliased(VectorStoreJob)
            full = (
                select(running.workspace_id)
                .where(
                    running.status == literal_column(f"'{VectorStoreJobStatus.RUNNING.value}'"),
                    running.heartbeat_at >= lease_expired_before,
                    running.workspace_id.is_not(None),
                )
                .group_by(running.workspace_id)
                .having(func.count() >= below_cap)
            )
            query = query.where(or_(VectorStoreJob.workspace_id.is_(None), VectorStoreJob.workspace_id.not_in(full)))
        return query.order_by(since, VectorStoreJob.id).limit(1)

    async def any_ready(self, *, now: datetime, lease_expired_before: datetime) -> bool:
        """Whether any job is waiting for a worker, read without a lock."""
        waiting = (
            self.claim_probe(status, now=now, lease_expired_before=lease_expired_before).exists()
            for status in _READY_SINCE
        )
        result = await self.db.execute(select(or_(*waiting)))
        return bool(result.scalar_one())

    async def _longest_ready(
        self, *, now: datetime, lease_expired_before: datetime, below_cap: int
    ) -> VectorStoreJob | None:
        """The longest-ready job of either status, locked, skipping those another claim holds."""
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreJob).where(false()))
        probes = {
            status: self.claim_probe(status, now=now, lease_expired_before=lease_expired_before, below_cap=below_cap)
            for status in _READY_SINCE
        }
        # Read first without a lock: locking both heads would hide the one not taken from other workers.
        heads: list[tuple[datetime, VectorStoreJobStatus]] = []
        for status, probe in probes.items():
            since = (await self.db.execute(probe.with_only_columns(_READY_SINCE[status]))).scalar_one_or_none()
            if since is not None:
                heads.append((since, status))
        for _since, status in sorted(heads):
            locked = probes[status].with_for_update(skip_locked=True).execution_options(populate_existing=True)
            row = (await self.db.execute(locked)).scalar_one_or_none()
            if row is not None:
                job: VectorStoreJob = row
                return job
        return None

    async def claim_next(
        self, *, worker: str, now: datetime, lease_expired_before: datetime, workspace_cap: int = 0
    ) -> VectorStoreJob | None:
        """Stage the claim of one ``ingest_file`` job, or None when none is waiting.

        Two kinds are waiting: a queued job whose ``run_after`` has passed, and a
        running job whose worker stopped reporting before ``lease_expired_before``,
        which is taken over. Both are taken in the order they became ready, a
        stale job counting from its last report (a lease early, which only moves
        it forward), so neither kind can starve the other. The row is locked with
        SKIP LOCKED, so two workers in two processes never take the same one, and
        the claim adds an attempt, which fences off the worker that held it before.
        A job taken over gets a new generation and loses its checkpoint: the worker
        that held it may still have a write in flight, which then lands under a
        generation nothing publishes, never over this attempt's chunks.

        With a ``workspace_cap``, the jobs of a workspace that already has that
        many running under a live lease (a dead worker's stop counting once their
        lease runs out) come after every other waiting job, each group by age. So
        a workspace at its cap is passed over only while another has a job
        waiting, and a lone workspace still gets every free worker. Counted from
        committed rows, without a lock: on SQLite claims take turns on the one
        write lock, so the order is exact; on PostgreSQL claims that run at the
        same moment do not see one another, so N of them can each take a
        workspace's last place under its cap, going over by up to N - 1.

        Each look reads the first row of an index rather than sorting every waiting
        job, which on SQLite would hold the one write lock meanwhile. Only a look
        below the cap may read further, past the waiting jobs of workspaces at it.
        """
        # A lost race moves on to the next candidate.
        for _ in range(3):
            row = None
            # A preference, not a limit: with nothing waiting below the cap, any waiting job will do.
            for below_cap in (workspace_cap, 0) if workspace_cap > 0 else (0,):
                row = await self._longest_ready(now=now, lease_expired_before=lease_expired_before, below_cap=below_cap)
                if row is not None:
                    break
            if row is None:
                return None
            takeover = (
                {"generation": uuid.uuid4(), "checkpoint": None} if row.status == VectorStoreJobStatus.RUNNING else {}
            )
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
                    **takeover,
                )
                .execution_options(synchronize_session=False)
            )
            if getattr(claimed, "rowcount", 0) == 1:
                await self.db.refresh(row)
                return row
        return None

    async def cancel_for_removal(self, store_id: str, file_id: str | None, now: datetime) -> None:
        """Stage cancelling the store's waiting and running jobs (or the file's, given one), which fences off the
        worker running one at its next step and keeps any from being claimed again."""
        query = update(VectorStoreJob).where(
            VectorStoreJob.vector_store_id == store_id,
            VectorStoreJob.status.in_((VectorStoreJobStatus.QUEUED, VectorStoreJobStatus.RUNNING)),
        )
        if file_id is not None:
            query = query.where(VectorStoreJob.file_id == file_id)
        await self.db.execute(query.values(status=VectorStoreJobStatus.CANCELLED, updated_at=now))

    async def ids_for_file(self, vector_store_id: str, file_id: str) -> set[uuid.UUID]:
        """The ids of the file's jobs, which no other attachment of it ever shares: its jobs go with each one."""
        result = await self.db.execute(
            select(VectorStoreJob.id).where(
                VectorStoreJob.vector_store_id == vector_store_id, VectorStoreJob.file_id == file_id
            )
        )
        return set(result.scalars().all())

    async def generations_for_file(self, vector_store_id: str, file_id: str) -> list[uuid.UUID]:
        """Every generation the file's jobs hold, so of its current attachment: an earlier one's went with it."""
        result = await self.db.execute(
            select(VectorStoreJob.generation)
            .where(VectorStoreJob.vector_store_id == vector_store_id, VectorStoreJob.file_id == file_id)
            .distinct()
        )
        return list(result.scalars().all())

    async def was_claimed(self, vector_store_id: str, file_id: str) -> bool:
        """Whether a worker ever claimed a job of the file, without which nothing was sent for it."""
        result = await self.db.execute(
            select(VectorStoreJob.id)
            .where(
                VectorStoreJob.vector_store_id == vector_store_id,
                VectorStoreJob.file_id == file_id,
                VectorStoreJob.attempts > 0,
            )
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def release(self, job_id: uuid.UUID, attempt: int, now: datetime, *, new_generation: bool = False) -> bool:
        """Stage handing a claimed job back to the queue without spending its attempt, as at shutdown.

        The attempt is counted as uncounted rather than taken back, so the next claim holds a number of its
        own and a late step of this one cannot pass for it. With ``new_generation`` (a write of this attempt
        may still be in flight) the next claim writes under a new generation, from the first chunk. Conditional
        on the claim of ``attempt`` still holding it. False when it does not.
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
                **({"generation": uuid.uuid4(), "checkpoint": None} if new_generation else {}),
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

    async def next_kept_due(self, now: datetime) -> tuple[uuid.UUID, str, str | None] | None:
        """The id, store and file of a failed job whose kept chunks are due to go, read without a lock.

        Its file's row is locked before the job's, so the sweep locks both itself and looks again.
        """
        result = await self.db.execute(
            select(VectorStoreJob.id, VectorStoreJob.vector_store_id, VectorStoreJob.file_id)
            .where(
                VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                VectorStoreJob.kept_until.is_not(None),
                VectorStoreJob.kept_until <= now,
            )
            .order_by(VectorStoreJob.kept_until, VectorStoreJob.id)
            .limit(1)
        )
        due = result.one_or_none()
        return None if due is None else (due[0], due[1], due[2])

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

        Raises:
            CallerGone: the key or the user ``values`` names was deleted meanwhile.
        """
        as_read = VectorStoreJob.kept_until.is_(None) if kept_until is None else VectorStoreJob.kept_until == kept_until
        async with _naming_the_caller():
            result = await self.db.execute(
                update(VectorStoreJob)
                .where(
                    VectorStoreJob.id == job_id,
                    VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                    VectorStoreJob.attempts == attempts,
                    as_read,
                )
                .values(**values)
                .execution_options(synchronize_session=False)
            )
        return getattr(result, "rowcount", 0) == 1

    async def change(self, row: VectorStoreJob, values: dict[str, Any]) -> VectorStoreJob:
        """Stage new values on a job."""
        await self.update(row, values)
        return row
