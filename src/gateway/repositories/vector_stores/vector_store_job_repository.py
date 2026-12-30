import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from typing import Any, Never

from sqlalchemy import (
    ColumnElement,
    Select,
    SQLColumnExpression,
    Subquery,
    and_,
    case,
    delete,
    exists,
    false,
    func,
    literal,
    literal_column,
    or_,
    select,
    true,
    update,
)
from sqlalchemy.orm import aliased

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreJob, VectorStoreJobKind, VectorStoreJobStatus
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_reindex_repository import (
    claimable_reindexes,
    open_reindexes,
    stores_closing,
)
from gateway.repositories.vector_stores.vector_store_repository import naming_the_caller, stores_on

# Since when a job of each claimable status has been ready. A stale one counts from its last report.
_READY_SINCE = {
    VectorStoreJobStatus.QUEUED: VectorStoreJob.run_after,
    VectorStoreJobStatus.RUNNING: VectorStoreJob.heartbeat_at,
}


def _jobs(status: VectorStoreJobStatus, kind: VectorStoreJobKind) -> tuple[ColumnElement[bool], ColumnElement[bool]]:
    # Written into the statement: a partial index is used only where the planner can see its condition holds.
    return (
        VectorStoreJob.status == literal_column(f"'{status.value}'"),
        VectorStoreJob.kind == kind,
    )


@dataclass(frozen=True)
class JobBacklog:
    waiting: int
    running: int
    ready_since: datetime | None


_IDS_PER_QUERY = 10_000
_naming_the_caller = partial(naming_the_caller, "fk_vector_store_jobs_api_key", "fk_vector_store_jobs_user")


def in_a_run(
    reindex_id: str, store_id: SQLColumnExpression[str], file_id: SQLColumnExpression[str]
) -> ColumnElement[bool]:
    """Whether the run has a job for this file, one that ended well aside: such a file, if it is missing again, is
    to be brought over again.
    """
    return exists().where(
        VectorStoreJob.vector_store_id == store_id,
        VectorStoreJob.file_id == file_id,
        VectorStoreJob.reindex_id == reindex_id,
        VectorStoreJob.status != VectorStoreJobStatus.SUCCEEDED,
    )


def failed_in_run(
    reindex_id: str | SQLColumnExpression[str],
    store_id: SQLColumnExpression[str],
    file_id: SQLColumnExpression[str],
    *,
    waived: bool | None = None,
    before_pause: int | SQLColumnExpression[int] | None = None,
) -> ColumnElement[bool]:
    """Whether the run failed on this file, and with ``waived`` whether that was agreed to or not."""
    failed = exists().where(
        VectorStoreJob.vector_store_id == store_id,
        VectorStoreJob.file_id == file_id,
        VectorStoreJob.reindex_id == reindex_id,
        VectorStoreJob.status == VectorStoreJobStatus.FAILED,
    )
    if waived is not None:
        failed = failed.where(VectorStoreJob.waived.is_(waived))
    return failed if before_pause is None else failed.where(VectorStoreJob.failed_after_pauses < before_pause)


@dataclass(frozen=True)
class LeftOut:
    """The files of a run that a resume would go on without: those ``skipped`` before, and those that failed before
    the pause of this number. One that failed after that pause is tried again whatever the resume says. With
    ``every``, all that failed: a run that completed left them out.
    """

    reindex_id: str | SQLColumnExpression[str]
    skipped: bool = False
    failed_before_pause: int | SQLColumnExpression[int] | None = None
    every: bool = False


def left_out_of_run(
    left_out: LeftOut, store_id: SQLColumnExpression[str], file_id: SQLColumnExpression[str]
) -> ColumnElement[bool]:
    failed = partial(failed_in_run, left_out.reindex_id, store_id, file_id)
    if left_out.every:
        return failed()
    which: list[ColumnElement[bool]] = [false()]
    if left_out.skipped:
        which.append(failed(waived=True))
    if left_out.failed_before_pause is not None:
        which.append(failed(waived=False, before_pause=left_out.failed_before_pause))
    return or_(*which)


def files_of_run(reindex_id: str) -> Subquery:
    """The job of each file the run took up."""
    return (
        select(
            VectorStoreJob.vector_store_id,
            VectorStoreJob.file_id,
            VectorStoreJob.status,
            VectorStoreJob.waived,
            VectorStoreJob.last_error_code,
            VectorStoreJob.last_error,
        )
        .where(VectorStoreJob.reindex_id == reindex_id, VectorStoreJob.kind == VectorStoreJobKind.REINDEX_FILE)
        .subquery()
    )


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
        file_id: str | None,
        kind: VectorStoreJobKind,
        api_key_id: str | None,
        user_id: str | None,
        client_country: str | None = None,
        reindex_id: str | None = None,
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
            reindex_id=reindex_id,
        )
        self.db.add(row)
        async with _naming_the_caller():
            await self.db.flush()
        await self.db.refresh(row)
        return row

    async def for_file(self, vector_store_id: str, file_id: str) -> Sequence[VectorStoreJob]:
        """The jobs ingesting the file, not those bringing it to another index."""
        result = await self.db.execute(
            select(VectorStoreJob)
            .where(
                VectorStoreJob.vector_store_id == vector_store_id,
                VectorStoreJob.file_id == file_id,
                VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
            )
            .order_by(VectorStoreJob.created_at, VectorStoreJob.id)
        )
        return result.scalars().all()

    @staticmethod
    def _startable(kind: VectorStoreJobKind, now: datetime) -> list[ColumnElement[bool]]:
        """What the store's re-index asks of a job before a worker may take it."""
        if kind == VectorStoreJobKind.INGEST_FILE:
            return [VectorStoreJob.vector_store_id.not_in(stores_closing(now))]
        if kind == VectorStoreJobKind.REINDEX_FILE:
            return [VectorStoreJob.reindex_id.in_(claimable_reindexes(now))]
        return []

    @staticmethod
    def claim_probe(
        status: VectorStoreJobStatus,
        *,
        now: datetime,
        lease_expired_before: datetime,
        below_cap: int = 0,
        kind: VectorStoreJobKind = VectorStoreJobKind.INGEST_FILE,
    ) -> Select[Any]:
        since = _READY_SINCE[status]
        ready = since <= now if status == VectorStoreJobStatus.QUEUED else since < lease_expired_before
        startable = VectorStoreJobRepository._startable(kind, now)
        query = select(VectorStoreJob).where(*_jobs(status, kind), ready, *startable)
        if below_cap > 0:
            running = aliased(VectorStoreJob)
            full = (
                select(running.workspace_id)
                .where(
                    running.status == literal_column(f"'{VectorStoreJobStatus.RUNNING.value}'"),
                    running.heartbeat_at >= lease_expired_before,
                    running.workspace_id.is_not(None),
                    running.kind == VectorStoreJobKind.INGEST_FILE,
                )
                .group_by(running.workspace_id)
                .having(func.count() >= below_cap)
            )
            query = query.where(or_(VectorStoreJob.workspace_id.is_(None), VectorStoreJob.workspace_id.not_in(full)))
        return query.order_by(since, VectorStoreJob.id).limit(1)

    async def any_ready(
        self,
        *,
        now: datetime,
        lease_expired_before: datetime,
        kind: VectorStoreJobKind = VectorStoreJobKind.INGEST_FILE,
    ) -> bool:
        waiting = (
            self.claim_probe(status, now=now, lease_expired_before=lease_expired_before, kind=kind).exists()
            for status in _READY_SINCE
        )
        result = await self.db.execute(select(or_(*waiting)))
        return bool(result.scalar_one())

    async def any_unfinished(self) -> bool:
        """Whether any job is queued, waiting for its next try, or running in some process. One steering a re-index
        does not count, since it waits by its own clock, nor does a file of a paused one.
        """
        copying = VectorStoreJob.reindex_id.in_(open_reindexes())
        waiting = (
            select(VectorStoreJob.id).where(*where).exists()
            for status in _READY_SINCE
            for where in (
                _jobs(status, VectorStoreJobKind.INGEST_FILE),
                (*_jobs(status, VectorStoreJobKind.REINDEX_FILE), copying),
            )
        )
        result = await self.db.execute(select(or_(*waiting)))
        return bool(result.scalar_one())

    async def backlog(
        self, *, now: datetime, lease: timedelta, kind: VectorStoreJobKind = VectorStoreJobKind.INGEST_FILE
    ) -> JobBacklog:
        """Waiting is what ``claim_next`` could take: a running job past its lease counts there, not as running,
        and one waiting out a retry counts nowhere.
        """
        stale = now - lease

        def counted(status: VectorStoreJobStatus, *where: ColumnElement[bool]) -> Subquery:
            return (
                select(func.count().label("jobs"), func.min(_READY_SINCE[status]).label("since"))
                .where(*_jobs(status, kind), *where)
                .subquery()
            )

        heartbeat = VectorStoreJob.heartbeat_at
        startable = self._startable(kind, now)
        queued = counted(VectorStoreJobStatus.QUEUED, VectorStoreJob.run_after <= now, *startable)
        abandoned = counted(VectorStoreJobStatus.RUNNING, heartbeat < stale, *startable)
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
        self, *, now: datetime, lease_expired_before: datetime, below_cap: int, kind: VectorStoreJobKind
    ) -> VectorStoreJob | None:
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreJob).where(false()))
        probes = {
            status: self.claim_probe(
                status, now=now, lease_expired_before=lease_expired_before, below_cap=below_cap, kind=kind
            )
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
        self,
        *,
        worker: str,
        now: datetime,
        lease_expired_before: datetime,
        workspace_cap: int = 0,
        kind: VectorStoreJobKind = VectorStoreJobKind.INGEST_FILE,
    ) -> VectorStoreJob | None:
        """The checkpoint's ``claim`` is the last attempt this version made. A running job whose last attempt
        was another's died under an older version, whose delete may still land, so it starts over in a new
        generation.
        """
        for _ in range(3):
            row = None
            # A preference, not a limit: with nothing waiting below the cap, any waiting job will do.
            for below_cap in (workspace_cap, 0) if workspace_cap > 0 else (0,):
                row = await self._longest_ready(
                    now=now, lease_expired_before=lease_expired_before, below_cap=below_cap, kind=kind
                )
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

    async def ready_since(self, *, now: datetime, lease: timedelta, kind: VectorStoreJobKind) -> datetime | None:
        """Since when the job of this kind that waited longest has been ready: a running one, since its lease ended."""
        ready = []
        for status, column in _READY_SINCE.items():
            probe = self.claim_probe(status, now=now, lease_expired_before=now - lease, kind=kind)
            since = (await self.db.execute(probe.with_only_columns(column))).scalar_one_or_none()
            if since is not None:
                ready.append(since + lease if status == VectorStoreJobStatus.RUNNING else since)
        return min(ready, default=None)

    async def reindex_tally(self, reindex_id: str) -> dict[str, int]:
        """How many of the run's files are in each state."""
        result = await self.db.execute(
            select(VectorStoreJob.status, func.count())
            .where(VectorStoreJob.reindex_id == reindex_id, VectorStoreJob.kind == VectorStoreJobKind.REINDEX_FILE)
            .group_by(VectorStoreJob.status)
        )
        return {status: int(count) for status, count in result.all()}

    async def reindex_tallies(self, reindex_ids: Collection[str]) -> dict[str, dict[str, int]]:
        """As ``reindex_tally``, for several runs."""
        tallies: dict[str, dict[str, int]] = {reindex_id: {} for reindex_id in reindex_ids}
        if tallies:
            result = await self.db.execute(
                select(VectorStoreJob.reindex_id, VectorStoreJob.status, func.count())
                .where(
                    VectorStoreJob.reindex_id.in_(list(tallies)), VectorStoreJob.kind == VectorStoreJobKind.REINDEX_FILE
                )
                .group_by(VectorStoreJob.reindex_id, VectorStoreJob.status)
            )
            for reindex_id, status, count in result.all():
                assert reindex_id is not None
                tallies[reindex_id][status] = int(count)
        return tallies

    async def cancel_reindex(self, reindex_id: str, now: datetime) -> None:
        await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.reindex_id == reindex_id,
                VectorStoreJob.status.in_((VectorStoreJobStatus.QUEUED, VectorStoreJobStatus.RUNNING)),
            )
            .values(status=VectorStoreJobStatus.CANCELLED, updated_at=now)
            .execution_options(synchronize_session=False)
        )

    async def requeue_reindex(self, reindex_id: str, now: datetime, *, waived: bool) -> None:
        """The run's files that wait are due now, with all their tries. So are those that failed and were agreed to
        be left out, or were not, as ``waived`` says. One tried before comes after the others, or the file that paused
        the run would do it again at once.
        """
        due = VectorStoreJob.run_after.type
        again = and_(VectorStoreJob.status == VectorStoreJobStatus.FAILED, VectorStoreJob.waived.is_(waived))
        await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.reindex_id == reindex_id,
                VectorStoreJob.kind == VectorStoreJobKind.REINDEX_FILE,
                or_(VectorStoreJob.status == VectorStoreJobStatus.QUEUED, again),
            )
            .values(
                status=VectorStoreJobStatus.QUEUED,
                uncounted_attempts=VectorStoreJob.attempts,
                run_after=case(
                    (VectorStoreJob.attempts > 0, literal(now + timedelta(milliseconds=1), due)),
                    else_=literal(now, due),
                ),
                claimed_by=None,
                heartbeat_at=None,
                last_error_code=None,
                last_error=None,
                waived=False,
                failed_after_pauses=None,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )

    async def waive_failures(self, reindex_id: str, *, before_pause: int) -> None:
        """The run may end without the files that had failed before its pause of this number."""
        await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.reindex_id == reindex_id,
                VectorStoreJob.kind == VectorStoreJobKind.REINDEX_FILE,
                VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                VectorStoreJob.failed_after_pauses < before_pause,
            )
            .values(waived=True)
            .execution_options(synchronize_session=False)
        )

    async def carry_left_out(
        self, from_reindex_id: str, to_reindex_id: str, file_ids: Sequence[str], now: datetime
    ) -> None:
        """What one run left out of these files, another leaves out too, for the same reason. The caller locks the
        files.
        """
        for start in range(0, len(file_ids), _IDS_PER_QUERY):
            result = await self.db.execute(
                select(VectorStoreJob).where(
                    VectorStoreJob.reindex_id == from_reindex_id,
                    VectorStoreJob.kind == VectorStoreJobKind.REINDEX_FILE,
                    VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                    VectorStoreJob.file_id.in_(file_ids[start : start + _IDS_PER_QUERY]),
                )
            )
            for job in result.scalars().all():
                job_id = uuid.uuid4()
                self.db.add(
                    VectorStoreJob(
                        id=job_id,
                        generation=job_id,
                        vector_store_id=job.vector_store_id,
                        workspace_id=job.workspace_id,
                        file_id=job.file_id,
                        kind=VectorStoreJobKind.REINDEX_FILE,
                        reindex_id=to_reindex_id,
                        status=VectorStoreJobStatus.FAILED,
                        waived=True,
                        failed_after_pauses=0,
                        last_error_code=job.last_error_code,
                        last_error=job.last_error,
                        run_after=now,
                        created_at=now,
                    )
                )
        await self.db.flush()

    async def wake_reindex(self, reindex_id: str, now: datetime) -> None:
        """The job steering the run is due now."""
        await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.reindex_id == reindex_id,
                VectorStoreJob.kind == VectorStoreJobKind.REINDEX_STORE,
                VectorStoreJob.status == VectorStoreJobStatus.QUEUED,
            )
            .values(run_after=now)
            .execution_options(synchronize_session=False)
        )

    async def reindex_failures(self, reindex_id: str, *, unfinished_too: bool = False) -> dict[str, str | None]:
        """The run's failed files, by file id, each with what went wrong; with ``unfinished_too``, those it still
        tries as well.
        """
        statuses = [VectorStoreJobStatus.FAILED]
        if unfinished_too:
            statuses += [VectorStoreJobStatus.QUEUED, VectorStoreJobStatus.RUNNING]
        result = await self.db.execute(
            select(VectorStoreJob.file_id, VectorStoreJob.last_error)
            .where(
                VectorStoreJob.reindex_id == reindex_id,
                VectorStoreJob.kind == VectorStoreJobKind.REINDEX_FILE,
                VectorStoreJob.status.in_(statuses),
            )
            .order_by(VectorStoreJob.file_id)
        )
        return {file_id: error for file_id, error in result.all() if file_id is not None}

    async def make_resumable(self, vector_store_id: str, file_ids: Sequence[str], error: str) -> None:
        """Attaching one of these files again ingests it from the start, in a generation of its own: the one it had
        may still be served by another index. The caller locks the files.
        """
        for start in range(0, len(file_ids), _IDS_PER_QUERY):
            result = await self.db.execute(
                select(VectorStoreJob.id).where(
                    VectorStoreJob.vector_store_id == vector_store_id,
                    VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
                    VectorStoreJob.file_id.in_(file_ids[start : start + _IDS_PER_QUERY]),
                )
            )
            if job_ids := list(result.scalars()):
                await self.db.execute(
                    update(VectorStoreJob),
                    [
                        {
                            "id": job_id,
                            "status": VectorStoreJobStatus.FAILED,
                            "generation": uuid.uuid4(),
                            "checkpoint": {"resumable": True},
                            "kept_until": None,
                            "last_error": error[:1024],
                        }
                        for job_id in job_ids
                    ],
                )

    async def restore_ingestion(self, vector_store_id: str, generations: dict[str, uuid.UUID]) -> None:
        """The uploads of these files ended well, each in this generation: there is nothing left to try. A worker
        still on one finds it is no longer its own. The caller locks the files.
        """
        file_ids = list(generations)
        for start in range(0, len(file_ids), _IDS_PER_QUERY):
            result = await self.db.execute(
                select(VectorStoreJob.id, VectorStoreJob.file_id).where(
                    VectorStoreJob.vector_store_id == vector_store_id,
                    VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
                    VectorStoreJob.status.in_(
                        (VectorStoreJobStatus.FAILED, VectorStoreJobStatus.QUEUED, VectorStoreJobStatus.RUNNING)
                    ),
                    VectorStoreJob.file_id.in_(file_ids[start : start + _IDS_PER_QUERY]),
                )
            )
            if jobs := result.all():
                await self.db.execute(
                    update(VectorStoreJob),
                    [
                        {
                            "id": job_id,
                            "status": VectorStoreJobStatus.SUCCEEDED,
                            "generation": generations[file_id],
                            "checkpoint": None,
                            "kept_until": None,
                            "last_error_code": None,
                            "last_error": None,
                        }
                        for job_id, file_id in jobs
                        if file_id is not None
                    ],
                )

    async def any_done_since(self, reindex_id: str, since: datetime) -> bool:
        """Whether a file of the run was brought over since then."""
        result = await self.db.execute(
            select(VectorStoreJob.id)
            .where(
                VectorStoreJob.reindex_id == reindex_id,
                VectorStoreJob.status == VectorStoreJobStatus.SUCCEEDED,
                VectorStoreJob.updated_at >= since,
            )
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def kept_on(self, vector_store_id: str) -> Sequence[VectorStoreJob]:
        """The store's failed files whose chunks are kept for another try."""
        result = await self.db.execute(
            select(VectorStoreJob).where(
                VectorStoreJob.vector_store_id == vector_store_id,
                VectorStoreJob.status == VectorStoreJobStatus.FAILED,
                VectorStoreJob.kept_until.is_not(None),
            )
        )
        return result.scalars().all()

    async def queue_files(
        self, reindex_id: str, vector_store_id: str, workspace_id: uuid.UUID, file_ids: Collection[str], now: datetime
    ) -> None:
        """Queue these files of the run, which the caller holds. The run says whose key pays, so a resumed one can
        change it for all of them.
        """
        for file_id in file_ids:
            job_id = uuid.uuid4()
            self.db.add(
                VectorStoreJob(
                    id=job_id,
                    generation=job_id,
                    vector_store_id=vector_store_id,
                    workspace_id=workspace_id,
                    file_id=file_id,
                    kind=VectorStoreJobKind.REINDEX_FILE,
                    reindex_id=reindex_id,
                    run_after=now,
                    created_at=now,
                )
            )
        await self.db.flush()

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

    async def forgive_ingestion(self, store_id: str) -> None:
        """The store's unfinished uploads get all their tries again, those running or left by a dead worker too."""
        await self.db.execute(
            update(VectorStoreJob)
            .where(
                VectorStoreJob.vector_store_id == store_id,
                VectorStoreJob.kind == VectorStoreJobKind.INGEST_FILE,
                VectorStoreJob.status.in_((VectorStoreJobStatus.QUEUED, VectorStoreJobStatus.RUNNING)),
            )
            .values(uncounted_attempts=VectorStoreJob.attempts)
            .execution_options(synchronize_session=False)
        )

    async def release(self, job_id: uuid.UUID, attempt: int, now: datetime, *, error: str | None = None) -> bool:
        """The attempt is counted as uncounted rather than taken back, so a late step of the
        released attempt cannot pass for the next claim's. One forgiven while it ran is not counted twice.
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
                uncounted_attempts=case(
                    (
                        VectorStoreJob.uncounted_attempts < VectorStoreJob.attempts,
                        VectorStoreJob.uncounted_attempts + 1,
                    ),
                    else_=VectorStoreJob.attempts,
                ),
                claimed_by=None,
                heartbeat_at=None,
                run_after=now,
                updated_at=now,
                **({} if error is None else {"last_error": error[:1024]}),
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
