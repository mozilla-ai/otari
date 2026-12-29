import uuid
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Never

from sqlalchemy import ColumnElement, Select, Subquery, delete, false, func, literal_column, or_, select, true, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased

from gateway.core.database import database_refusal
from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob, VectorStoreJobKind, VectorStoreJobStatus
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import FOREIGN_KEY_VIOLATION, CallerGone, stores_on

# Since when a job of each claimable status has been ready. A stale one counts from its last report.
_READY_SINCE = {
    VectorStoreJobStatus.QUEUED: VectorStoreJob.run_after,
    VectorStoreJobStatus.RUNNING: VectorStoreJob.heartbeat_at,
}


@dataclass(frozen=True)
class JobBacklog:
    waiting: int
    running: int
    ready_since: datetime | None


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
    """SQLite has no row locks, so each locking read first runs a write that matches no row, holding
    the engine's one write lock until commit.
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
        """Its first generation is its own id; a new one is drawn only when what was written under
        it is abandoned.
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
        waiting = (
            self.claim_probe(status, now=now, lease_expired_before=lease_expired_before).exists()
            for status in _READY_SINCE
        )
        result = await self.db.execute(select(or_(*waiting)))
        return bool(result.scalar_one())

    async def any_unfinished(self) -> bool:
        """Whether any job is queued, waiting for its next try, or running in some process."""
        # Written into the statement, as in ``claim_probe``, so the partial indexes serve it.
        waiting = (
            select(VectorStoreJob.id)
            .where(
                VectorStoreJob.status == literal_column(f"'{status.value}'"),
                VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
            )
            .exists()
            for status in _READY_SINCE
        )
        result = await self.db.execute(select(or_(*waiting)))
        return bool(result.scalar_one())

    async def backlog(self, *, now: datetime, lease: timedelta) -> JobBacklog:
        """Waiting is what ``claim_next`` could take: a running job past its lease counts there, not as running,
        and one waiting out a retry counts nowhere.
        """
        stale = now - lease

        def counted(status: VectorStoreJobStatus, *where: ColumnElement[bool]) -> Subquery:
            # Written into the statement, as in ``claim_probe``, so the partial indexes serve it.
            return (
                select(func.count().label("jobs"), func.min(_READY_SINCE[status]).label("since"))
                .where(
                    VectorStoreJob.status == literal_column(f"'{status.value}'"),
                    VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
                    *where,
                )
                .subquery()
            )

        heartbeat = VectorStoreJob.heartbeat_at
        queued = counted(VectorStoreJobStatus.QUEUED, VectorStoreJob.run_after <= now)
        abandoned = counted(VectorStoreJobStatus.RUNNING, heartbeat < stale)
        running = counted(VectorStoreJobStatus.RUNNING, heartbeat >= stale)
        # One statement reads one snapshot, so a file claimed meanwhile is not counted twice.
        result = await self.db.execute(
            select(queued.c.jobs, queued.c.since, abandoned.c.jobs, abandoned.c.since, running.c.jobs)
            .select_from(queued)
            .join(abandoned, true())
            .join(running, true())
        )
        waiting, run_after, dead, last_beat, alive = result.one()
        ready = [run_after, None if last_beat is None else last_beat + lease]
        return JobBacklog(waiting + dead, alive, min((since for since in ready if since), default=None))

    async def _longest_ready(
        self, *, now: datetime, lease_expired_before: datetime, below_cap: int
    ) -> VectorStoreJob | None:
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
        """The checkpoint's ``claim`` is the last attempt this version made. A running job whose last attempt
        was another's died under an older version, whose delete may still land, so it starts over in a new
        generation.
        """
        for _ in range(3):
            row = None
            # A preference, not a limit: with nothing waiting below the cap, any waiting job will do.
            for below_cap in (workspace_cap, 0) if workspace_cap > 0 else (0,):
                row = await self._longest_ready(now=now, lease_expired_before=lease_expired_before, below_cap=below_cap)
                if row is not None:
                    break
            if row is None:
                return None
            checkpoint = row.checkpoint or {}
            generation = row.generation
            if row.status == VectorStoreJobStatus.RUNNING and checkpoint.get("claim") != row.attempts:
                checkpoint, generation = {}, uuid.uuid4()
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
                    generation=generation,
                    checkpoint={**checkpoint, "claim": row.attempts + 1},
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            if getattr(claimed, "rowcount", 0) == 1:
                await self.db.refresh(row)
                return row
        return None

    async def cancel_for_removal(self, store_id: str, file_id: str | None, now: datetime) -> None:
        query = update(VectorStoreJob).where(
            VectorStoreJob.vector_store_id == store_id,
            VectorStoreJob.status.in_((VectorStoreJobStatus.QUEUED, VectorStoreJobStatus.RUNNING)),
        )
        if file_id is not None:
            query = query.where(VectorStoreJob.file_id == file_id)
        await self.db.execute(query.values(status=VectorStoreJobStatus.CANCELLED, updated_at=now))

    async def ids_for_file(self, vector_store_id: str, file_id: str) -> set[uuid.UUID]:
        result = await self.db.execute(
            select(VectorStoreJob.id).where(
                VectorStoreJob.vector_store_id == vector_store_id, VectorStoreJob.file_id == file_id
            )
        )
        return set(result.scalars().all())

    async def generations_for_file(self, vector_store_id: str, file_id: str) -> list[uuid.UUID]:
        result = await self.db.execute(
            select(VectorStoreJob.generation)
            .where(VectorStoreJob.vector_store_id == vector_store_id, VectorStoreJob.file_id == file_id)
            .distinct()
        )
        return list(result.scalars().all())

    async def was_claimed(self, vector_store_id: str, file_id: str) -> bool:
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

    async def release(self, job_id: uuid.UUID, attempt: int, now: datetime) -> bool:
        """The attempt is counted as uncounted rather than taken back, so a late step of the
        released attempt cannot pass for the next claim's.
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

    async def next_kept_due(
        self, now: datetime, *, passing_over: Collection[uuid.UUID | None] = ()
    ) -> tuple[uuid.UUID, str, str | None] | None:
        """None in ``passing_over`` stands for the deployment's database, any other for a connection's."""
        elsewhere = [VectorStoreJob.vector_store_id.not_in(stores_on(connection_id)) for connection_id in passing_over]
        result = await self.db.execute(
            select(VectorStoreJob.id, VectorStoreJob.vector_store_id, VectorStoreJob.file_id)
            .where(
                VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                VectorStoreJob.kept_until.is_not(None),
                VectorStoreJob.kept_until <= now,
                *elsewhere,
            )
            .order_by(VectorStoreJob.kept_until, VectorStoreJob.id)
            .limit(1)
        )
        due = result.one_or_none()
        return None if due is None else (due[0], due[1], due[2])

    async def settle(self, job_id: uuid.UUID, attempt: int, values: dict[str, Any]) -> bool:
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
        jobs = await self.for_file(vector_store_id, file_id)
        return jobs[-1] if jobs else None

    async def requeue_kept(
        self, job_id: uuid.UUID, *, attempts: int, kept_until: datetime | None, values: dict[str, Any]
    ) -> bool:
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
        await self.update(row, values)
        return row
