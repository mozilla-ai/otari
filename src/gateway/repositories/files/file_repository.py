from __future__ import annotations

import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Never, cast

from sqlalchemy import and_, delete, false, func, or_, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm.attributes import set_committed_value
from sqlalchemy.sql.elements import ColumnElement

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.files import FileObject
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.users_repository import UserAccessRepository


def could_name_a_file(value: str) -> bool:
    """Every file ID is printable ASCII, and PostgreSQL refuses a NUL in a text parameter."""
    return value.isascii() and value.isprintable()


def _ordering(*, ascending: bool) -> tuple[Any, Any]:
    if ascending:
        return FileObject.created_at.asc(), FileObject.id.asc()
    return FileObject.created_at.desc(), FileObject.id.desc()


def _past(key: tuple[datetime, str], *, ascending: bool) -> ColumnElement[bool]:
    """Two clauses rather than a row-value comparison, which SQLite only partly supports."""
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
    if record.expires_at is None:
        return False
    expires_at = record.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return expires_at < now


class FileRepository(BaseRepository[FileObject, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, FileObject)
        self._users = UserAccessRepository(uow)

    async def owner_exists(self, user_id: str) -> bool:
        return await self._users.is_live(user_id)

    async def add(self, record: FileObject) -> None:
        self.db.add(record)
        await self.db.flush()

    async def live(self, file_id: str, user_id: str, *, workspace_id: uuid.UUID | None = None) -> FileObject | None:
        """None covers no row, another user's, soft-deleted and expired alike, so probing another
        tenant's file looks like naming nothing.
        """
        record = await self.any_owned(file_id, user_id, workspace_id=workspace_id)
        if record is None or record.deleted_at is not None or _expired(record, datetime.now(UTC)):
            return None
        return record

    async def any_owned(
        self, file_id: str, user_id: str, *, workspace_id: uuid.UUID | None = None
    ) -> FileObject | None:
        if not could_name_a_file(file_id):
            return None
        conditions = [FileObject.id == file_id, FileObject.user_id == user_id, FileObject.pending_since.is_(None)]
        if workspace_id is not None:
            conditions.append(FileObject.workspace_id == workspace_id)
        return (await self.db.execute(select(FileObject).where(*conditions))).scalar_one_or_none()

    async def page(self, query: FilePageQuery) -> list[FileObject]:
        """Expired rows are left out like live does, since the sweep reclaims them only on a timer."""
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
        stmt = select(func.count(FileObject.id), func.coalesce(func.sum(FileObject.bytes), 0)).where(
            FileObject.workspace_id == workspace_id,
            FileObject.owner_allowance.is_(False),
            FileObject.purpose != excluding_purpose,
            FileObject.deleted_at.is_(None),
            or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
        )
        count, total = (await self.db.execute(stmt)).one()
        return int(count), int(total)

    async def owner_usage(
        self, user_id: str, workspace_ids: Collection[uuid.UUID], *, excluding_purpose: str
    ) -> tuple[int, int]:
        """Return one user's file count and bytes across ``workspace_ids``, counted as ``workspace_usage`` does."""
        stmt = select(func.count(FileObject.id), func.coalesce(func.sum(FileObject.bytes), 0)).where(
            FileObject.user_id == user_id,
            FileObject.workspace_id.in_(list(workspace_ids)),
            FileObject.purpose != excluding_purpose,
            FileObject.deleted_at.is_(None),
            or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
        )
        count, total = (await self.db.execute(stmt)).one()
        return int(count), int(total)

    async def mark_stored(self, record: FileObject, size: int) -> bool:
        """An ORM attribute write cannot report a lost reservation: it updates no row and raises
        nothing.
        """
        result = cast(
            "CursorResult[Any]",
            await self.db.execute(
                update(FileObject)
                .where(
                    FileObject.id == record.id,
                    FileObject.pending_since.is_not(None),
                    FileObject.deleted_at.is_(None),
                )
                .values(bytes=size, pending_since=None)
                .execution_options(synchronize_session=False)
            ),
        )
        if result.rowcount != 1:
            return False
        # The statement bypasses the identity map, so the caller's instance
        # would otherwise keep saying the file is still pending.
        set_committed_value(record, "bytes", size)
        set_committed_value(record, "pending_since", None)
        return True

    async def soft_delete(self, record: FileObject, at: datetime) -> None:
        record.deleted_at = at
        await self.db.flush()

    async def lock_owned(self, user_ids: Collection[str]) -> list[str]:
        """Lock the files these users own, deleted ones included, in id order; their ids.

        SQLite has no row locks, so there a write that matches no row takes the engine's one write lock first.
        """
        if not user_ids:
            return []
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(FileObject).where(false()))
        result = await self.db.execute(
            select(FileObject.id)
            .where(FileObject.user_id.in_(list(user_ids)))
            .order_by(FileObject.id)
            .with_for_update()
        )
        return list(result.scalars())

    async def release_owned(self, user_ids: Collection[str], to_user_id: str, at: datetime) -> list[str]:
        """The ids of the files released."""
        if not user_ids:
            return []
        result = await self.db.execute(
            update(FileObject)
            .where(FileObject.user_id.in_(list(user_ids)))
            .values(
                user_id=to_user_id,
                filename="deleted",
                metadata_={},
                deleted_at=func.coalesce(FileObject.deleted_at, at),
            )
            .returning(FileObject.id)
            .execution_options(synchronize_session=False)
        )
        return list(result.scalars())

    async def existing_ids(self, file_ids: Collection[str]) -> set[str]:
        usable = [file_id for file_id in file_ids if could_name_a_file(file_id)]
        if not usable:
            return set()
        result = await self.db.execute(select(FileObject.id).where(FileObject.id.in_(usable)))
        return set(result.scalars())

    async def live_ids(self, file_ids: Collection[str], *, workspace_id: uuid.UUID) -> set[str]:
        """Which IDs name stored files of the workspace that are neither deleted nor expired, whoever owns them."""
        usable = [file_id for file_id in file_ids if could_name_a_file(file_id)]
        if not usable:
            return set()
        result = await self.db.execute(
            select(FileObject.id).where(
                FileObject.id.in_(usable),
                FileObject.workspace_id == workspace_id,
                FileObject.pending_since.is_(None),
                FileObject.deleted_at.is_(None),
                or_(FileObject.expires_at.is_(None), FileObject.expires_at >= datetime.now(UTC)),
            )
        )
        return set(result.scalars())

    async def available_ids(self, file_ids: Collection[str], *, user_id: str, workspace_id: uuid.UUID) -> set[str]:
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
        """A pending row is reclaimed only through its own grace, because it may still be receiving
        its bytes.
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
        """A claim moves a row to the state every write refuses; a pending row is claimed only past
        its grace, since its upload may still land bytes.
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
        if not file_ids:
            return
        await self.db.execute(delete(FileObject).where(FileObject.id.in_(list(file_ids))))
