"""Data access for the file rows the Files API serves and reclaims."""

from __future__ import annotations

import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Never, cast

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.attributes import set_committed_value
from sqlalchemy.sql.elements import ColumnElement

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import FilePathTakenError
from gateway.models.files import FileObject
from gateway.repositories.base_repository import BaseRepository


def could_name_a_file(value: str) -> bool:
    """Whether ``value`` could be a file ID at all.

    Every file ID is printable ASCII, and PostgreSQL refuses a NUL in a text
    parameter, so a value that fails this must not reach a query.
    """
    return value.isascii() and value.isprintable()


def _ordering(*, ascending: bool) -> tuple[Any, Any]:
    """The ``(created_at, id)`` sort key a page is cut along."""
    if ascending:
        return FileObject.created_at.asc(), FileObject.id.asc()
    return FileObject.created_at.desc(), FileObject.id.desc()


def _past(key: tuple[datetime, str], *, ascending: bool) -> ColumnElement[bool]:
    """Everything strictly past ``key`` in the page's order.

    Spelled as two clauses rather than a row-value comparison, which SQLite only partly supports.
    """
    created_at, file_id = key
    if ascending:
        return or_(
            FileObject.created_at > created_at,
            and_(FileObject.created_at == created_at, FileObject.id > file_id),
        )
    return or_(
        FileObject.created_at < created_at,
        and_(FileObject.created_at == created_at, FileObject.id < file_id),
    )


@dataclass(frozen=True)
class FilePageQuery:
    """Which of one user's served files a page selects, and in what order."""

    user_id: str
    # None widens the page to every workspace, which is what a master-key listing asks for.
    workspace_id: uuid.UUID | None = None
    purpose: str | None = None
    file_ids: Sequence[str] | None = None
    # The previous page's last ``(created_at, id)``, which the page starts strictly past.
    after: tuple[datetime, str] | None = None
    ascending: bool = False
    limit: int = 100


def _expired(record: FileObject, now: datetime) -> bool:
    """Whether the file has stopped being served, reading a naive stored value as UTC."""
    if record.expires_at is None:
        return False
    expires_at = record.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return expires_at < now


def _served_paths(owner: str | None, workspace_id: uuid.UUID) -> tuple[ColumnElement[bool], ...]:
    """The predicates of a served, path-addressed file in one tree.

    ``owner`` is the user whose tree it is, or None for the workspace's shared tree.
    """
    return (
        FileObject.user_id.is_(None) if owner is None else FileObject.user_id == owner,
        FileObject.workspace_id == workspace_id,
        FileObject.path.is_not(None),
        FileObject.pending_since.is_(None),
        FileObject.deleted_at.is_(None),
    )


class FileRepository(BaseRepository[FileObject, Never, Never]):
    """Query and stage file rows in the open block of a Unit of Work."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, FileObject)

    async def add(self, record: FileObject) -> None:
        """Stage a new file row.

        The database generates nothing on this table, so the caller's instance
        already carries every value the row will have.
        """
        self.db.add(record)
        await self.db.flush()

    async def live(self, file_id: str, user_id: str, *, workspace_id: uuid.UUID | None = None) -> FileObject | None:
        """Return the file this caller is still served, or None.

        None covers four facts on purpose: no such row, another user's row, a
        soft-deleted row and an expired one. They are one answer so that reaching
        for another tenant's file cannot be told apart from naming nothing.
        ``workspace_id`` narrows that to one workspace, and is omitted for the
        master key, which acts deployment-wide.
        """
        record = await self.any_owned(file_id, user_id, workspace_id=workspace_id)
        if record is None or record.deleted_at is not None or _expired(record, datetime.now(UTC)):
            return None
        return record

    async def any_owned(
        self, file_id: str, user_id: str, *, workspace_id: uuid.UUID | None = None
    ) -> FileObject | None:
        """Return the row this caller owns under ``file_id``, served or not.

        A paging cursor names a position rather than a file, so a row deleted or
        expired between two pages still says where the next page starts. A row
        whose bytes never landed names nothing, because it was never served.
        A value that could not name a file names no row rather than reaching
        the query.
        """
        if not could_name_a_file(file_id):
            return None
        conditions = [FileObject.id == file_id, FileObject.user_id == user_id, FileObject.pending_since.is_(None)]
        if workspace_id is not None:
            conditions.append(FileObject.workspace_id == workspace_id)
        return (await self.db.execute(select(FileObject).where(*conditions))).scalar_one_or_none()

    async def page(self, query: FilePageQuery) -> list[FileObject]:
        """Return one page of a user's served files, in ``(created_at, id)`` order.

        Expired rows are left out for the same reason :meth:`live` leaves them
        out: the sweep reclaims them on a timer, so between expiry and the next
        tick a page would otherwise offer files that every other verb refuses.
        The boundary matches :func:`_expired`, so one verb cannot drop a file
        another still serves.
        """
        stmt = select(FileObject).where(
            FileObject.user_id == query.user_id,
            FileObject.pending_since.is_(None),
            FileObject.deleted_at.is_(None),
            or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
        )
        if query.workspace_id is not None:
            stmt = stmt.where(FileObject.workspace_id == query.workspace_id)
        if query.purpose is not None:
            stmt = stmt.where(FileObject.purpose == query.purpose)
        if query.file_ids is not None:
            stmt = stmt.where(FileObject.id.in_([f for f in query.file_ids if could_name_a_file(f)]))
        if query.after is not None:
            stmt = stmt.where(_past(query.after, ascending=query.ascending))
        stmt = stmt.order_by(*_ordering(ascending=query.ascending)).limit(query.limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def workspace_usage(self, workspace_id: uuid.UUID, *, excluding_purpose: str) -> tuple[int, int]:
        """Return how many files a workspace holds and their total bytes, leaving out one purpose.

        Counts every row not deleted and not expired, pending ones included, so
        uploads in flight count against the allowance they are about to use.
        """
        stmt = select(func.count(FileObject.id), func.coalesce(func.sum(FileObject.bytes), 0)).where(
            FileObject.workspace_id == workspace_id,
            FileObject.purpose != excluding_purpose,
            FileObject.deleted_at.is_(None),
            or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
        )
        count, total = (await self.db.execute(stmt)).one()
        return int(count), int(total)

    async def mark_stored(self, record: FileObject, size: int, *, metadata: dict[str, Any] | None = None) -> bool:
        """Stage the file as served, and report whether a reservation was still there to serve.

        False says the reservation is gone or claimed, so the bytes in the store
        are named by nothing. An ORM attribute write cannot report that: it
        updates no row and raises nothing. ``metadata``, when given, replaces
        what the row records about its file.

        Raises:
            FilePathTakenError: another file was served at ``record``'s path
                after it was retired, so the transaction must be rolled back.
        """
        values: dict[str, Any] = {"bytes": size, "pending_since": None}
        if metadata is not None:
            values["metadata_"] = metadata
        try:
            result = cast(
                "CursorResult[Any]",
                await self.db.execute(
                    update(FileObject)
                    .where(
                        FileObject.id == record.id,
                        FileObject.pending_since.is_not(None),
                        FileObject.deleted_at.is_(None),
                    )
                    .values(**values)
                    .execution_options(synchronize_session=False)
                ),
            )
        except IntegrityError as exc:
            # The one constraint serving a row can break is a tree's unique path.
            raise FilePathTakenError from exc
        if result.rowcount != 1:
            return False
        # The statement bypasses the identity map, so the caller's instance
        # would otherwise keep saying the file is still pending.
        set_committed_value(record, "bytes", size)
        set_committed_value(record, "pending_since", None)
        if metadata is not None:
            set_committed_value(record, "metadata_", metadata)
        return True

    async def reload(self, record: FileObject) -> None:
        """Read ``record`` again, after a rollback expired what the session held of it."""
        await self.db.refresh(record)

    async def soft_delete(self, record: FileObject, at: datetime) -> None:
        """Stage the file's removal from every read, leaving the row for the sweep."""
        record.deleted_at = at
        await self.db.flush()

    async def release_owned(self, user_ids: Collection[str], to_user_id: str, at: datetime) -> None:
        """Stage moving these users' rows onto ``to_user_id``, deleted and unnamed, for the sweep to reclaim."""
        if not user_ids:
            return
        await self.db.execute(
            update(FileObject)
            .where(FileObject.user_id.in_(list(user_ids)))
            .values(
                user_id=to_user_id,
                filename="deleted",
                metadata_={},
                deleted_at=func.coalesce(FileObject.deleted_at, at),
            )
            .execution_options(synchronize_session=False)
        )

    async def live_at_path(self, path: str, owner: str | None, workspace_id: uuid.UUID) -> FileObject | None:
        """Return the file served at ``path`` in the tree, or None. A None ``owner`` is the shared tree."""
        stmt = select(FileObject).where(*_served_paths(owner, workspace_id), FileObject.path == path)
        record = (await self.db.execute(stmt)).scalar_one_or_none()
        if record is None or _expired(record, datetime.now(UTC)):
            return None
        return record

    async def tree(
        self, owner: str | None, workspace_id: uuid.UUID, *, prefix: str, limit: int, after: str | None = None
    ) -> list[FileObject]:
        """Return the served files whose path starts with ``prefix``, in path order, strictly past ``after``."""
        stmt = select(FileObject).where(
            *_served_paths(owner, workspace_id),
            or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
        )
        if prefix:
            stmt = stmt.where(FileObject.path.startswith(prefix, autoescape=True))
        if after is not None:
            stmt = stmt.where(FileObject.path > after)
        stmt = stmt.order_by(FileObject.path.asc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def files_named(
        self, owner: str | None, workspace_id: uuid.UUID, *, prefix: str, name: str, limit: int
    ) -> list[FileObject]:
        """Return the served files under ``prefix`` whose last segment is ``name``, in path order.

        Narrowed in the query, so the other files beside them do not count against ``limit``.
        """
        stmt = select(FileObject).where(
            *_served_paths(owner, workspace_id),
            or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
            FileObject.path.startswith(prefix, autoescape=True),
            FileObject.path.endswith(f"/{name}", autoescape=True),
        )
        stmt = stmt.order_by(FileObject.path.asc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def retire_path(self, record: FileObject, at: datetime) -> list[str]:
        """Stage the removal of every other served file at ``record``'s path, so ``record`` can replace it.

        ``record`` inherits when the path was first written from the version it
        replaces. Returns the storage references of the versions retired.
        """
        if record.path is None:
            return []
        first_written = (
            await self.db.execute(
                select(func.coalesce(FileObject.path_created_at, FileObject.created_at)).where(
                    *_served_paths(record.user_id, record.workspace_id),
                    FileObject.path == record.path,
                    FileObject.id != record.id,
                )
            )
        ).scalar_one_or_none()
        if first_written is not None:
            await self.db.execute(
                update(FileObject)
                .where(FileObject.id == record.id)
                .values(path_created_at=first_written)
                .execution_options(synchronize_session=False)
            )
            set_committed_value(record, "path_created_at", first_written)
        return await self._retire_at(record, record.path, at)

    async def retire_tree(
        self, owner: str | None, workspace_id: uuid.UUID, *, prefix: str, at: datetime
    ) -> list[str | None]:
        """Stage the removal of every served file whose path starts with ``prefix``.

        Returns each removed file's storage reference, one entry per file.
        """
        result = await self.db.execute(
            update(FileObject)
            .where(
                *_served_paths(owner, workspace_id),
                FileObject.path.startswith(prefix, autoescape=True),
            )
            .values(deleted_at=at)
            .returning(FileObject.storage_ref)
            .execution_options(synchronize_session=False)
        )
        return list(result.scalars())

    async def move_path(self, record: FileObject, path: str, filename: str, at: datetime) -> list[str]:
        """Stage ``record`` to be served at ``path``, retiring whatever is served there now.

        Returns the storage references of the files retired.

        Raises:
            FilePathTakenError: another file was served at ``path`` after it was
                retired, so the transaction must be rolled back.
        """
        retired = await self._retire_at(record, path, at)
        try:
            await self.db.execute(
                update(FileObject)
                .where(FileObject.id == record.id)
                .values(path=path, filename=filename)
                .execution_options(synchronize_session=False)
            )
        except IntegrityError as exc:
            raise FilePathTakenError from exc
        set_committed_value(record, "path", path)
        set_committed_value(record, "filename", filename)
        return retired

    async def _retire_at(self, record: FileObject, path: str, at: datetime) -> list[str]:
        """Stage the removal of every other served file at ``path`` in ``record``'s tree, returning their refs."""
        result = await self.db.execute(
            update(FileObject)
            .where(
                *_served_paths(record.user_id, record.workspace_id),
                FileObject.path == path,
                FileObject.id != record.id,
            )
            .values(deleted_at=at)
            .returning(FileObject.storage_ref)
            .execution_options(synchronize_session=False)
        )
        return [ref for ref in result.scalars() if ref is not None]

    async def existing_ids(self, file_ids: Collection[str]) -> set[str]:
        """Which of ``file_ids`` already have a row, recorded or uploaded.

        A reserved row counts: it has claimed the ID whether or not its bytes
        landed, so a second write under that ID would collide with it.
        An ID that could not name a file has no row and is left out of the
        query, so one unusable ID in a batch costs only itself rather than
        failing the lookup the whole batch depends on.
        """
        usable = [file_id for file_id in file_ids if could_name_a_file(file_id)]
        if not usable:
            return set()
        result = await self.db.execute(select(FileObject.id).where(FileObject.id.in_(usable)))
        return set(result.scalars())

    async def available_ids(self, file_ids: Collection[str], *, user_id: str, workspace_id: uuid.UUID) -> set[str]:
        """Which IDs currently name stored, live files in this user's workspace."""
        usable = [file_id for file_id in file_ids if could_name_a_file(file_id)]
        if not usable:
            return set()
        result = await self.db.execute(
            select(FileObject.id).where(
                FileObject.id.in_(usable),
                FileObject.user_id == user_id,
                FileObject.workspace_id == workspace_id,
                FileObject.pending_since.is_(None),
                FileObject.deleted_at.is_(None),
                or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
                FileObject.storage_ref.is_not(None),
            )
        )
        return set(result.scalars())

    async def reclaimable(
        self,
        *,
        batch_size: int,
        pending_before: datetime,
        after: tuple[datetime, str] | None = None,
        now: datetime | None = None,
    ) -> Sequence[FileObject]:
        """One batch of rows whose bytes can be given back, in ``(created_at, id)`` order.

        Three kinds qualify: soft-deleted, served and expired, and pending since
        before ``pending_before``. A pending row is reclaimed only through its own
        grace and never through expiry or deletion, because it may still be
        receiving its bytes; :meth:`claim` holds a deleted one back until then.
        ``pending_before`` has no default for the same reason.
        ``after`` is the previous batch's last key: paging by key rather than from
        the top is what keeps a row whose blob keeps failing to delete from parking
        at the head and hiding everything behind it.
        What a row is selected as, its ``pending_since`` in particular, is what
        :meth:`claim` matches it on, so a caller keeps the rows it selected
        rather than their IDs.
        """
        stmt = select(FileObject).where(
            or_(
                FileObject.deleted_at.is_not(None),
                and_(FileObject.pending_since.is_(None), FileObject.expires_at < (now or datetime.now(UTC))),
                FileObject.pending_since < pending_before,
            )
        )
        if after is not None:
            stmt = stmt.where(_past(after, ascending=True))
        stmt = stmt.order_by(*_ordering(ascending=True)).limit(batch_size)
        return (await self.db.execute(stmt)).scalars().all()

    async def claim(
        self,
        selected: Sequence[tuple[str, datetime | None, datetime | None]],
        at: datetime,
        *,
        pending_before: datetime,
    ) -> set[str]:
        """Stage the sweep's claim on these rows, returning the ones whose bytes may go.

        Each row is named by the ``(id, pending_since, deleted_at)`` the sweep
        selected it in. The claim is what the sweep leans on to stay ahead of a
        write: it moves a row to the state every write refuses, so nothing can
        serve bytes about to go. A row is claimed only while it is still one the
        sweep selected: deleted, served and expired, or pending before
        ``pending_before``. A row still pending is claimed only past that grace,
        deleted or not, since its upload may still land bytes; a later sweep
        takes it. An upload whose bytes land in the gap clears
        ``pending_since`` and takes its row out of the claim, rather than being
        deleted under a write that already succeeded.
        A claimed row is out of every read, which is what ``deleted_at`` already
        means, and it stays reclaimable if its bytes will not go on this pass.
        """
        if not selected:
            return set()
        unchanged = or_(
            *(
                and_(
                    FileObject.id == file_id,
                    FileObject.deleted_at.is_(None) if deleted_at is None else FileObject.deleted_at == deleted_at,
                    FileObject.pending_since.is_(None)
                    if pending_since is None
                    else FileObject.pending_since < pending_before,
                )
                for file_id, pending_since, deleted_at in selected
            )
        )
        result = await self.db.execute(
            update(FileObject)
            .where(unchanged)
            .values(deleted_at=at)
            .returning(FileObject.id)
            .execution_options(synchronize_session=False)
        )
        return set(result.scalars())

    async def remove_all(self, file_ids: Collection[str]) -> None:
        """Stage the deletion of the rows whose blobs are gone."""
        if not file_ids:
            return
        await self.db.execute(delete(FileObject).where(FileObject.id.in_(list(file_ids))))
