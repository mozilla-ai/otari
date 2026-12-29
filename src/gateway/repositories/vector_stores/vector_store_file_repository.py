import json
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Never

from sqlalchemy import (
    ColumnElement,
    Select,
    String,
    Subquery,
    and_,
    case,
    cast,
    delete,
    exists,
    false,
    func,
    insert,
    or_,
    select,
    true,
    update,
)
from sqlalchemy.exc import IntegrityError

from gateway.core.database import database_refusal
from gateway.core.sql import dialect_name, json_member_in, readable_json
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    VectorStoreFile,
    VectorStoreFilePublication,
    VectorStoreFileStatus,
    VectorStoreJobStatus,
    VectorStoreReindex,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_job_repository import (
    LeftOut,
    failed_in_run,
    files_of_run,
    in_a_run,
    left_out_of_run,
)
from gateway.repositories.vector_stores.vector_store_reindex_repository import active_among, paused_runs, runs_among
from gateway.repositories.vector_stores.vector_store_repository import (
    FOREIGN_KEY_VIOLATION,
    UNIQUE_VIOLATION,
    CallerGone,
    PageCut,
    StoreAudience,
    ordering,
    past,
)
from gateway.schemas.vector_stores import CompoundFilter, SearchFilter

_ATTACHER_FK = "fk_vector_store_files_attached_by"
_IDS_PER_QUERY = 10_000


class FileAlreadyAttached(Exception): ...


class StoreGone(Exception): ...


@dataclass
class FileTally:
    by_status: dict[str, int] = field(default_factory=dict)
    usage_bytes: int = 0


@dataclass(frozen=True)
class PublishedFile:
    file_id: str
    published_generation: uuid.UUID
    matches: bool


@dataclass(frozen=True)
class ServedFile:
    published_generation: uuid.UUID
    attributes: dict[str, Any] | None


@dataclass(frozen=True)
class MissingFiles:
    count: int
    chunks: int
    text_bytes: int
    """Of their passages, overlap included."""


@dataclass(frozen=True)
class IndexProgress:
    """Of a store's searchable files: how many there are, an index does not serve, and a run failed on."""

    total: int
    missing: int
    failed: int


@dataclass(frozen=True)
class ReindexedFile:
    file_id: str
    created_at: datetime
    status: str
    waived: bool
    last_error_code: str | None
    last_error: str | None


def attributes_match(dialect: str, attributes: Any, search_filter: SearchFilter) -> ColumnElement[bool]:
    """Whether ``attributes``, read by ``readable_json``, satisfy a filter ``check_filter`` has let through."""
    if isinstance(search_filter, CompoundFilter):
        clauses = [attributes_match(dialect, attributes, clause) for clause in search_filter.filters]
        return and_(*clauses) if search_filter.type == "and" else or_(*clauses)
    value = search_filter.value
    return json_member_in(dialect, attributes, search_filter.key, value if isinstance(value, list) else [value])


def _generation_in(index_version: int | ColumnElement[int]) -> ColumnElement[uuid.UUID | None]:
    """A file's generation in one index of its store, None where it has none.

    The file's row counts first: an instance of the version before publications writes only that. The lookup is
    a subquery because PostgreSQL answers a join by reading far more than the page asked for.
    """
    publication = (
        select(VectorStoreFilePublication.generation)
        .where(
            VectorStoreFilePublication.vector_store_id == VectorStoreFile.vector_store_id,
            VectorStoreFilePublication.file_id == VectorStoreFile.file_id,
            VectorStoreFilePublication.index_version == index_version,
        )
        .correlate_except(VectorStoreFilePublication)
        .scalar_subquery()
    )
    return case(
        (VectorStoreFile.index_version == index_version, VectorStoreFile.published_generation), else_=publication
    )


def _published(vector_store_id: str, index_version: int) -> tuple[ColumnElement[bool], ...]:
    return (
        VectorStoreFile.vector_store_id == vector_store_id,
        VectorStoreFile.status == VectorStoreFileStatus.COMPLETED,
        _generation_in(index_version).is_not(None),
        VectorStoreFile.removing_at.is_(None),
    )


def _missing(vector_store_id: str, index_version: int) -> tuple[ColumnElement[bool], ...]:
    return (
        VectorStoreFile.vector_store_id == vector_store_id,
        VectorStoreFile.status == VectorStoreFileStatus.COMPLETED,
        _generation_in(index_version).is_(None),
        VectorStoreFile.removing_at.is_(None),
    )


def _size() -> tuple[ColumnElement[int], ColumnElement[int], ColumnElement[int]]:
    return (
        func.count(),
        func.coalesce(func.sum(VectorStoreFile.chunk_count), 0),
        func.coalesce(func.sum(VectorStoreFile.usage_bytes), 0),
    )


def _searchable() -> tuple[ColumnElement[bool], ColumnElement[bool]]:
    return VectorStoreFile.status == VectorStoreFileStatus.COMPLETED, VectorStoreFile.removing_at.is_(None)


class VectorStoreFileRepository(BaseRepository[VectorStoreFile, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreFile)

    async def add(self, *, vector_store_id: str, file_id: str, **values: Any) -> VectorStoreFile:
        row = VectorStoreFile(vector_store_id=vector_store_id, file_id=file_id, **values)
        self.db.add(row)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            code, constraint = database_refusal(exc)
            if code in UNIQUE_VIOLATION:
                raise FileAlreadyAttached from exc
            if code in FOREIGN_KEY_VIOLATION:
                # SQLite names no constraint. Its one writer already holds the store, so only the user can be missing.
                raise (CallerGone if constraint in (_ATTACHER_FK, None) else StoreGone) from exc
            raise
        await self.db.refresh(row)
        return row

    async def in_store(self, vector_store_id: str, file_id: str) -> VectorStoreFile | None:
        result = await self.db.execute(
            select(VectorStoreFile).where(
                VectorStoreFile.vector_store_id == vector_store_id, VectorStoreFile.file_id == file_id
            )
        )
        return result.scalar_one_or_none()

    async def in_store_locked(self, vector_store_id: str, file_id: str) -> VectorStoreFile | None:
        """A removal and a new attachment of the same file share its key, so the hold keeps a write
        from landing on a replacement.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreFile).where(false()))
        result = await self.db.execute(
            select(VectorStoreFile)
            .where(VectorStoreFile.vector_store_id == vector_store_id, VectorStoreFile.file_id == file_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def cursor_of(self, vector_store_id: str, file_id: str) -> tuple[datetime, str] | None:
        result = await self.db.execute(
            select(VectorStoreFile.created_at, VectorStoreFile.file_id).where(
                VectorStoreFile.vector_store_id == vector_store_id, VectorStoreFile.file_id == file_id
            )
        )
        row = result.one_or_none()
        return None if row is None else (row[0], row[1])

    async def page(self, vector_store_id: str, cut: PageCut, *, status: str | None) -> Sequence[VectorStoreFile]:
        query = select(VectorStoreFile).where(VectorStoreFile.vector_store_id == vector_store_id)
        if status is not None:
            query = query.where(VectorStoreFile.status == status)
        if cut.after is not None:
            query = query.where(
                past(VectorStoreFile.created_at, VectorStoreFile.file_id, cut.after, ascending=cut.ascending)
            )
        if cut.before is not None:
            query = query.where(
                past(VectorStoreFile.created_at, VectorStoreFile.file_id, cut.before, ascending=not cut.ascending)
            )
        query = query.order_by(
            *ordering(VectorStoreFile.created_at, VectorStoreFile.file_id, ascending=cut.fetch_ascending)
        )
        result = await self.db.execute(query.limit(cut.limit + 1))
        return result.scalars().all()

    async def attached_by_others(self, vector_store_id: str, user_id: str, *, limit: int) -> tuple[list[str], int]:
        """Up to ``limit`` ids of the store's files ``user_id`` did not attach, oldest first, and how many there are.

        One whose attaching user is not recorded counts: nothing shows it was ``user_id``.
        """
        others = (
            VectorStoreFile.vector_store_id == vector_store_id,
            or_(VectorStoreFile.attached_by.is_(None), VectorStoreFile.attached_by != user_id),
        )
        total = (await self.db.execute(select(func.count()).select_from(VectorStoreFile).where(*others))).scalar_one()
        if not total:
            return [], 0
        oldest = ordering(VectorStoreFile.created_at, VectorStoreFile.file_id, ascending=True)
        result = await self.db.execute(select(VectorStoreFile.file_id).where(*others).order_by(*oldest).limit(limit))
        return list(result.scalars()), total

    async def attachments_of(self, file_ids: Collection[str]) -> list[tuple[str, str]]:
        """Every (store, file) attaching one of these files, whatever the store; any number of them."""
        ids = list(file_ids)
        found: list[tuple[str, str]] = []
        # asyncpg sends at most 32,767 parameters in one statement.
        for start in range(0, len(ids), _IDS_PER_QUERY):
            result = await self.db.execute(
                select(VectorStoreFile.vector_store_id, VectorStoreFile.file_id).where(
                    VectorStoreFile.file_id.in_(ids[start : start + _IDS_PER_QUERY])
                )
            )
            found.extend((store_id, file_id) for store_id, file_id in result.all())
        return found

    async def stores_with_files_of(self, user_ids: Collection[str]) -> list[str]:
        """The stores holding a file one of these users attached."""
        result = await self.db.execute(
            select(VectorStoreFile.vector_store_id).where(VectorStoreFile.attached_by.in_(list(user_ids))).distinct()
        )
        return list(result.scalars())

    async def clear_attached_by(self, vector_store_ids: Collection[str], user_ids: Collection[str]) -> None:
        """Stage clearing these users from the files they attached to these stores, which the caller holds."""
        await self.db.execute(
            update(VectorStoreFile)
            .where(
                VectorStoreFile.vector_store_id.in_(list(vector_store_ids)),
                VectorStoreFile.attached_by.in_(list(user_ids)),
            )
            .values(attached_by=None)
            .execution_options(synchronize_session=False)
        )

    async def tallies(self, vector_store_ids: Collection[str]) -> dict[str, FileTally]:
        tallies: dict[str, FileTally] = {store_id: FileTally() for store_id in vector_store_ids}
        if not vector_store_ids:
            return tallies
        result = await self.db.execute(
            select(
                VectorStoreFile.vector_store_id,
                VectorStoreFile.status,
                func.count(),
                func.coalesce(func.sum(VectorStoreFile.usage_bytes), 0),
            )
            .where(VectorStoreFile.vector_store_id.in_(list(vector_store_ids)))
            .group_by(VectorStoreFile.vector_store_id, VectorStoreFile.status)
        )
        for store_id, status, count, usage in result.all():
            tally = tallies[store_id]
            tally.by_status[status] = int(count)
            tally.usage_bytes += int(usage)
        return tallies

    async def change(self, row: VectorStoreFile, values: dict[str, Any]) -> VectorStoreFile:
        return await self.update(row, values)

    async def publish(
        self,
        row: VectorStoreFile,
        *,
        index_version: int,
        generation: uuid.UUID,
        chunk_count: int,
        usage_bytes: int,
    ) -> None:
        """Record what one index serves of the file. The caller locks the file."""
        await self.db.execute(
            delete(VectorStoreFilePublication)
            .where(
                VectorStoreFilePublication.vector_store_id == row.vector_store_id,
                VectorStoreFilePublication.file_id == row.file_id,
                VectorStoreFilePublication.index_version == index_version,
            )
            .execution_options(synchronize_session=False)
        )
        self.db.add(
            VectorStoreFilePublication(
                vector_store_id=row.vector_store_id,
                file_id=row.file_id,
                index_version=index_version,
                generation=generation,
                chunk_count=chunk_count,
                usage_bytes=usage_bytes,
            )
        )
        await self.db.flush()

    async def served_generations(self, vector_store_id: str, file_id: str) -> list[uuid.UUID]:
        """The generations of the file that an index of its store serves, which no cleanup may delete. An older
        instance records its own on the file's row alone.
        """
        result = await self.db.execute(
            select(VectorStoreFilePublication.generation)
            .where(
                VectorStoreFilePublication.vector_store_id == vector_store_id,
                VectorStoreFilePublication.file_id == file_id,
            )
            .union(
                select(VectorStoreFile.published_generation).where(
                    VectorStoreFile.vector_store_id == vector_store_id,
                    VectorStoreFile.file_id == file_id,
                    VectorStoreFile.published_generation.is_not(None),
                )
            )
        )
        return list(result.scalars())

    async def served_by_index(self, row: VectorStoreFile) -> dict[int, uuid.UUID]:
        """The version of every index serving the file, with its generation there."""
        result = await self.db.execute(
            select(VectorStoreFilePublication.index_version, VectorStoreFilePublication.generation).where(
                VectorStoreFilePublication.vector_store_id == row.vector_store_id,
                VectorStoreFilePublication.file_id == row.file_id,
            )
        )
        served = {version: generation for version, generation in result.all()}
        if row.published_generation is not None:
            served[row.index_version] = row.published_generation
        return served

    async def largest_served(
        self, vector_store_id: str, index_version: int, *, besides: str, limit: int
    ) -> list[tuple[str, uuid.UUID]]:
        """Other files this index serves, those of most chunks first, with their generation in it."""
        generation = _generation_in(index_version)
        result = await self.db.execute(
            select(VectorStoreFile.file_id, generation)
            .where(*_published(vector_store_id, index_version), VectorStoreFile.file_id != besides)
            .order_by(VectorStoreFile.chunk_count.desc(), VectorStoreFile.file_id)
            .limit(limit)
        )
        return [(file_id, served) for file_id, served in result.all() if served is not None]

    async def serves(self, vector_store_id: str, index_version: int, file_id: str, generation: uuid.UUID) -> bool:
        """Whether this index still serves this generation of the file."""
        result = await self.db.execute(
            select(VectorStoreFile.file_id).where(
                *_published(vector_store_id, index_version),
                VectorStoreFile.file_id == file_id,
                _generation_in(index_version) == generation,
            )
        )
        return result.first() is not None

    async def record_publications(self, vector_store_id: str, index_version: int) -> None:
        """Record what the files' own rows say this index serves, where an older instance wrote only those. Each
        insert locks its file, so they go in the order a purge locks files.
        """
        await self.db.execute(
            insert(VectorStoreFilePublication)
            .from_select(
                ["vector_store_id", "file_id", "index_version", "generation", "chunk_count", "usage_bytes"],
                select(
                    VectorStoreFile.vector_store_id,
                    VectorStoreFile.file_id,
                    VectorStoreFile.index_version,
                    VectorStoreFile.published_generation,
                    VectorStoreFile.chunk_count,
                    VectorStoreFile.usage_bytes,
                )
                .where(
                    *_published(vector_store_id, index_version),
                    VectorStoreFile.index_version == index_version,
                    ~exists().where(
                        VectorStoreFilePublication.vector_store_id == VectorStoreFile.vector_store_id,
                        VectorStoreFilePublication.file_id == VectorStoreFile.file_id,
                        VectorStoreFilePublication.index_version == index_version,
                    ),
                )
                .order_by(VectorStoreFile.file_id),
            )
            .execution_options(synchronize_session=False)
        )

    async def withdraw_index(self, vector_store_id: str, index_version: int) -> None:
        """Forget what this index served, once it is being dropped."""
        await self.db.execute(
            delete(VectorStoreFilePublication)
            .where(
                VectorStoreFilePublication.vector_store_id == vector_store_id,
                VectorStoreFilePublication.index_version == index_version,
            )
            .execution_options(synchronize_session=False)
        )

    async def count_completed(self, vector_store_id: str) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(VectorStoreFile)
            .where(
                VectorStoreFile.vector_store_id == vector_store_id,
                VectorStoreFile.status == VectorStoreFileStatus.COMPLETED,
                VectorStoreFile.removing_at.is_(None),
            )
        )
        return int(result.scalar_one())

    async def count_missing(self, vector_store_id: str, index_version: int) -> int:
        """How many searchable files this index does not serve."""
        result = await self.db.execute(
            select(func.count()).select_from(VectorStoreFile).where(*_missing(vector_store_id, index_version))
        )
        return int(result.scalar_one())

    async def missing_size(
        self, vector_store_id: str, index_version: int, *, besides: LeftOut | None = None
    ) -> MissingFiles:
        """The searchable files this index does not serve."""
        query = select(*_size()).where(*_missing(vector_store_id, index_version))
        if besides is not None:
            query = query.where(~left_out_of_run(besides, VectorStoreFile.vector_store_id, VectorStoreFile.file_id))
        files, chunks, size = (await self.db.execute(query)).one()
        return MissingFiles(int(files), int(chunks), int(size))

    async def left_of_paused(
        self, audience: StoreAudience, *, skip_failed: bool, retry_skipped: bool
    ) -> dict[str, int]:
        """The bytes of text that resuming every paused run ``audience`` reaches would embed, by run id; no
        entry for a run with nothing left.
        """
        runs = paused_runs(audience)
        left_out = LeftOut(
            runs.c.id, skipped=not retry_skipped, failed_before_pause=runs.c.pauses if skip_failed else None
        )
        return await self._left_of(runs, left_out)

    async def left_of_active(self, reindex_ids: Collection[str]) -> dict[str, int]:
        """The bytes of text those of these runs that have not ended still embed, by run id; no entry for a run with
        nothing left.
        """
        if not reindex_ids:
            return {}
        runs = active_among(reindex_ids)
        return await self._left_of(runs, LeftOut(runs.c.id, skipped=True))

    async def _left_of(self, runs: Subquery, left_out: LeftOut) -> dict[str, int]:
        result = await self.db.execute(
            select(runs.c.id, func.coalesce(func.sum(VectorStoreFile.usage_bytes), 0))
            .select_from(runs)
            .join(VectorStoreFile, VectorStoreFile.vector_store_id == runs.c.vector_store_id)
            .where(
                *_searchable(),
                _generation_in(runs.c.to_index_version).is_(None),
                ~left_out_of_run(left_out, VectorStoreFile.vector_store_id, VectorStoreFile.file_id),
            )
            .group_by(runs.c.id)
        )
        return {run_id: int(size) for run_id, size in result.all()}

    async def searchable_sizes(self, vector_store_ids: Collection[str] | Select[str]) -> dict[str, MissingFiles]:
        """What every searchable file of each store holds; no entry for a store without any."""
        if not isinstance(vector_store_ids, Select):
            if not vector_store_ids:
                return {}
            vector_store_ids = list(vector_store_ids)
        store_id = VectorStoreFile.vector_store_id
        result = await self.db.execute(
            select(store_id, *_size()).where(store_id.in_(vector_store_ids), *_searchable()).group_by(store_id)
        )
        return {found: MissingFiles(int(n), int(chunks), int(size)) for found, n, chunks, size in result.all()}

    async def searchable_size_of_all(self, vector_store_ids: Select[str]) -> MissingFiles:
        """As ``searchable_sizes``, added up in the database."""
        query = select(*_size()).where(VectorStoreFile.vector_store_id.in_(vector_store_ids), *_searchable())
        files, chunks, size = (await self.db.execute(query)).one()
        return MissingFiles(int(files), int(chunks), int(size))

    async def page_of_run(self, run: VectorStoreReindex, cut: PageCut, *, status: str | None) -> list[ReindexedFile]:
        """The files an active run has to bring over, brought over or not, or those one that ended took up."""
        job = files_of_run(run.id)
        created, file_id = VectorStoreFile.created_at, VectorStoreFile.file_id
        active = run.status in ACTIVE_REINDEX
        ended = [
            (job.c.status == VectorStoreJobStatus.SUCCEEDED, VectorStoreFileStatus.COMPLETED),
            (job.c.status == VectorStoreJobStatus.CANCELLED, VectorStoreFileStatus.CANCELLED),
        ]
        served = [(_generation_in(run.to_index_version).is_not(None), VectorStoreFileStatus.COMPLETED)]
        shown = case(
            *(served if active else ended),
            (job.c.status == VectorStoreJobStatus.FAILED, VectorStoreFileStatus.FAILED),
            else_=VectorStoreFileStatus.IN_PROGRESS,
        )
        query = (
            select(file_id, created, shown, job.c.waived, job.c.last_error_code, job.c.last_error)
            .select_from(VectorStoreFile)
            .join(
                job,
                and_(job.c.vector_store_id == VectorStoreFile.vector_store_id, job.c.file_id == file_id),
                isouter=active,
            )
            .where(VectorStoreFile.vector_store_id == run.vector_store_id)
        )
        if active:
            query = query.where(
                VectorStoreFile.status == VectorStoreFileStatus.COMPLETED, VectorStoreFile.removing_at.is_(None)
            )
        if status is not None:
            query = query.where(shown == status)
        if cut.after is not None:
            query = query.where(past(created, file_id, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(created, file_id, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(created, file_id, ascending=cut.fetch_ascending)).limit(cut.limit + 1)
        return [
            ReindexedFile(name, at, state, bool(waived), code, error)
            for name, at, state, waived, code, error in (await self.db.execute(query)).all()
        ]

    async def count_failed(self, vector_store_id: str, index_version: int, reindex_id: str) -> tuple[int, int]:
        """How many of the files this index misses the run failed on, and how many of those nobody agreed to leave
        out.
        """
        owner, file_id = VectorStoreFile.vector_store_id, VectorStoreFile.file_id
        result = await self.db.execute(
            select(
                func.count(), func.count(case((failed_in_run(reindex_id, owner, file_id, waived=False), file_id)))
            ).where(*_missing(vector_store_id, index_version), failed_in_run(reindex_id, owner, file_id))
        )
        failed, unwaived = result.one()
        return int(failed), int(unwaived)

    async def progress(self, reindex_ids: Collection[str]) -> dict[str, IndexProgress]:
        """Of the searchable files of each run's store; no entry for a store without any. Read in one statement: an
        upload that ends between two would be missing without being counted.
        """
        if not reindex_ids:
            return {}
        runs = runs_among(reindex_ids)
        missing = _generation_in(runs.c.to_index_version).is_(None)
        failed = and_(missing, failed_in_run(runs.c.id, VectorStoreFile.vector_store_id, VectorStoreFile.file_id))
        result = await self.db.execute(
            select(runs.c.id, func.count(), func.count(case((missing, 1))), func.count(case((failed, 1))))
            .select_from(runs)
            .join(VectorStoreFile, VectorStoreFile.vector_store_id == runs.c.vector_store_id)
            .where(*_searchable())
            .group_by(runs.c.id)
        )
        return {
            reindex_id: IndexProgress(int(total), int(left), int(refused))
            for reindex_id, total, left, refused in result.all()
        }

    async def missing(self, vector_store_id: str, index_version: int, *, reindex_id: str, limit: int) -> list[str]:
        """Searchable files this index does not serve and the run has not queued, by file id, held against removal.
        One being removed is passed over.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreFile).where(false()))
        result = await self.db.execute(
            select(VectorStoreFile.file_id)
            .where(
                *_missing(vector_store_id, index_version),
                ~in_a_run(reindex_id, VectorStoreFile.vector_store_id, VectorStoreFile.file_id),
            )
            .order_by(VectorStoreFile.file_id)
            .limit(limit)
            .with_for_update(read=True, key_share=True, skip_locked=True, of=VectorStoreFile)
        )
        return list(result.scalars())

    async def missing_among(
        self, vector_store_id: str, index_version: int, file_ids: Sequence[str] | None
    ) -> list[str]:
        """Which of these files, or of all with None, are searchable and not served by this index, locked, by file
        id.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreFile).where(false()))
        query = (
            select(VectorStoreFile.file_id)
            .where(*_missing(vector_store_id, index_version))
            .order_by(VectorStoreFile.file_id)
            .with_for_update()
        )
        if file_ids is None:
            return list((await self.db.execute(query)).scalars())
        found: list[str] = []
        for start in range(0, len(file_ids), _IDS_PER_QUERY):
            some = VectorStoreFile.file_id.in_(file_ids[start : start + _IDS_PER_QUERY])
            found.extend((await self.db.execute(query.where(some))).scalars())
        return found

    async def fail(self, vector_store_id: str, messages: dict[str, str]) -> None:
        """These files are not searchable any more. The caller locks them."""
        if messages:
            await self.db.execute(
                update(VectorStoreFile),
                [
                    {
                        "vector_store_id": vector_store_id,
                        "file_id": file_id,
                        "status": VectorStoreFileStatus.FAILED,
                        "last_error_code": "server_error",
                        "last_error_message": message[:1024],
                        "chunk_count": 0,
                        "usage_bytes": 0,
                    }
                    for file_id, message in messages.items()
                ],
            )

    async def restore(self, vector_store_id: str, index_version: int) -> dict[str, uuid.UUID]:
        """The files this index has whole are searchable again as it recorded them, whether they failed since or are
        being ingested again. Their generation in it, by file id, each file locked.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreFile).where(false()))
        publication = VectorStoreFilePublication
        result = await self.db.execute(
            select(VectorStoreFile.file_id, publication.generation, publication.chunk_count, publication.usage_bytes)
            .join(
                publication,
                and_(
                    publication.vector_store_id == VectorStoreFile.vector_store_id,
                    publication.file_id == VectorStoreFile.file_id,
                    publication.index_version == index_version,
                ),
            )
            .where(
                VectorStoreFile.vector_store_id == vector_store_id,
                VectorStoreFile.status.in_((VectorStoreFileStatus.FAILED, VectorStoreFileStatus.IN_PROGRESS)),
                VectorStoreFile.removing_at.is_(None),
            )
            .order_by(VectorStoreFile.file_id)
            .with_for_update(of=VectorStoreFile)
        )
        served = result.all()
        if served:
            await self.db.execute(
                update(VectorStoreFile),
                [
                    {
                        "vector_store_id": vector_store_id,
                        "file_id": file_id,
                        "status": VectorStoreFileStatus.COMPLETED,
                        "last_error_code": None,
                        "last_error_message": None,
                        "chunk_count": chunk_count,
                        "usage_bytes": usage_bytes,
                    }
                    for file_id, _generation, chunk_count, usage_bytes in served
                ],
            )
        return {file_id: generation for file_id, generation, _chunks, _bytes in served}

    async def chunking_strategies(self, vector_store_id: str) -> list[dict[str, Any]]:
        """Every way the store's files were cut."""
        written = cast(VectorStoreFile.chunking_strategy, String)
        result = await self.db.execute(
            select(func.min(written)).where(VectorStoreFile.vector_store_id == vector_store_id).group_by(written)
        )
        return [json.loads(strategy) for strategy in result.scalars()]

    async def remove(self, row: VectorStoreFile) -> None:
        await self.delete(row)

    async def published_among(
        self, vector_store_id: str, file_ids: Collection[str], index_version: int, *, matching: SearchFilter | None
    ) -> dict[str, ServedFile]:
        """These files where a search of this index may serve them and ``matching`` selects them, by file id."""
        if not file_ids:
            return {}
        named = list(file_ids)
        query = select(VectorStoreFile.file_id, _generation_in(index_version), VectorStoreFile.attributes).where(
            *_published(vector_store_id, index_version), VectorStoreFile.file_id.in_(named)
        )
        if matching is not None:
            dialect = dialect_name(self.db)
            # The LIMIT keeps PostgreSQL from folding the subquery into the outer one, so each file's attributes
            # are read once rather than once per comparison.
            read = (
                select(VectorStoreFile.file_id, readable_json(dialect, VectorStoreFile.attributes).label("attributes"))
                .where(VectorStoreFile.vector_store_id == vector_store_id, VectorStoreFile.file_id.in_(named))
                .limit(len(named))
                .subquery()
            )
            query = query.where(
                VectorStoreFile.file_id.in_(
                    select(read.c.file_id).where(attributes_match(dialect, read.c.attributes, matching))
                )
            )
        result = await self.db.execute(query)
        return {file_id: ServedFile(generation, attributes) for file_id, generation, attributes in result}

    async def published(
        self,
        vector_store_id: str,
        index_version: int,
        *,
        matching: SearchFilter | None,
        after: str | None,
        limit: int,
    ) -> Sequence[PublishedFile]:
        """The files a search of this index may serve, with their generation in it, by file id from past ``after``.

        Each says whether its attributes, as they are now, satisfy ``matching``. One
        that does not is returned too, so a caller can bound the files it reads.
        """
        dialect = dialect_name(self.db)
        page = select(
            VectorStoreFile.file_id,
            _generation_in(index_version).label("generation"),
            readable_json(dialect, VectorStoreFile.attributes).label("attributes"),
        ).where(*_published(vector_store_id, index_version))
        if after is not None:
            page = page.where(VectorStoreFile.file_id > after)
        rows = page.order_by(VectorStoreFile.file_id).limit(limit).subquery()
        matches = true() if matching is None else attributes_match(dialect, rows.c.attributes, matching)
        result = await self.db.execute(
            select(rows.c.file_id, rows.c.generation, matches.label("matches")).order_by(rows.c.file_id)
        )
        return [PublishedFile(file_id, generation, bool(matched)) for file_id, generation, matched in result]
