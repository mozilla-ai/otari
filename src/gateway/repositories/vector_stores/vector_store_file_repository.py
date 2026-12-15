"""Data access for the files attached to vector stores. Every read takes the store, which the caller has scoped."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Never

from sqlalchemy import delete, false, func, select
from sqlalchemy.exc import IntegrityError

from gateway.core.database import database_refusal
from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreFile
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import PageCut, ordering, past

UNIQUE_VIOLATION = frozenset({"23505", "SQLITE_CONSTRAINT_UNIQUE", "SQLITE_CONSTRAINT_PRIMARYKEY"})
FOREIGN_KEY_VIOLATION = frozenset({"23503", "SQLITE_CONSTRAINT_FOREIGNKEY"})


class FileAlreadyAttached(Exception):
    """The file is attached to the store already; raised so the service needs no database import."""


class StoreGone(Exception):
    """The store was deleted between its read and this write."""


@dataclass
class FileTally:
    """How many of a store's files stand at each status, and the bytes they take."""

    by_status: dict[str, int] = field(default_factory=dict)
    usage_bytes: int = 0


class VectorStoreFileRepository(BaseRepository[VectorStoreFile, Never, Never]):
    """Repository for ``vector_store_files`` rows."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreFile)

    async def add(self, *, vector_store_id: str, file_id: str, **values: Any) -> VectorStoreFile:
        """Stage a file's attachment.

        Raises:
            FileAlreadyAttached: the store holds this file already.
            StoreGone: the store was deleted meanwhile.
        """
        row = VectorStoreFile(vector_store_id=vector_store_id, file_id=file_id, **values)
        self.db.add(row)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            code, _ = database_refusal(exc)
            if code in UNIQUE_VIOLATION:
                raise FileAlreadyAttached from exc
            if code in FOREIGN_KEY_VIOLATION:
                raise StoreGone from exc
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
        """The attachment read fresh, and a hold on it until the transaction ends.

        So a write to it cannot land on a replacement: a removal and a new
        attachment of the same file share its key. On PostgreSQL it is the
        row's own lock; SQLite has no row locks, so a write that matches no row
        takes the engine's one write lock first.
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
        """One page of the store's files, ``limit + 1`` at most so the caller can tell whether more follow."""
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

    async def attached_ids(self, vector_store_id: str, *, after: str | None, limit: int) -> list[str]:
        """Up to ``limit`` ids of the files attached to the store, in id order, past ``after``."""
        query = select(VectorStoreFile.file_id).where(VectorStoreFile.vector_store_id == vector_store_id)
        if after is not None:
            query = query.where(VectorStoreFile.file_id > after)
        result = await self.db.execute(query.order_by(VectorStoreFile.file_id).limit(limit))
        return list(result.scalars())

    async def tallies(self, vector_store_ids: Collection[str]) -> dict[str, FileTally]:
        """Each store's file counts by status and its bytes, in one grouped query for a whole page of stores."""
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

    async def remove_attached_at(self, vector_store_id: str, file_id: str, attached_at: datetime) -> None:
        """Remove the attachment made at ``attached_at``, and only that one; its chunk ids and jobs go with it.

        One statement, so an attachment made again since is never the one removed.
        """
        await self.db.execute(
            delete(VectorStoreFile).where(
                VectorStoreFile.vector_store_id == vector_store_id,
                VectorStoreFile.file_id == file_id,
                VectorStoreFile.created_at == attached_at,
            )
        )
