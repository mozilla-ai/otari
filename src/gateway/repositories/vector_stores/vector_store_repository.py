import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, and_, delete, false, func, or_, select, update

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStore
from gateway.repositories.base_repository import BaseRepository


@dataclass(frozen=True)
class PageCut:
    limit: int
    ascending: bool = False
    after: tuple[datetime, str | uuid.UUID] | None = None
    before: tuple[datetime, str | uuid.UUID] | None = None

    @property
    def reads_forward(self) -> bool:
        return self.before is None or self.after is not None

    @property
    def fetch_ascending(self) -> bool:
        return self.ascending if self.reads_forward else not self.ascending


def ordering(created: Any, key: Any, *, ascending: bool) -> tuple[Any, Any]:
    if ascending:
        return created.asc(), key.asc()
    return created.desc(), key.desc()


def past(created: Any, key: Any, cursor: tuple[datetime, str | uuid.UUID], *, ascending: bool) -> ColumnElement[bool]:
    """Two clauses rather than a row-value comparison, which SQLite only partly supports."""
    at, value = cursor
    if ascending:
        return or_(created > at, and_(created == at, key > value))
    return or_(created < at, and_(created == at, key < value))


class VectorStoreRepository(BaseRepository[VectorStore, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStore)

    async def add(self, **values: Any) -> VectorStore:
        row = VectorStore(**values)
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def any_in_workspaces(self, workspace_ids: Collection[uuid.UUID]) -> bool:
        if not workspace_ids:
            return False
        result = await self.db.execute(
            select(VectorStore.id).where(VectorStore.workspace_id.in_(list(workspace_ids))).limit(1)
        )
        return result.first() is not None

    async def in_workspace(self, store_id: str, workspace_id: uuid.UUID) -> VectorStore | None:
        result = await self.db.execute(
            select(VectorStore).where(VectorStore.id == store_id, VectorStore.workspace_id == workspace_id)
        )
        return result.scalar_one_or_none()

    async def in_workspace_locked(self, store_id: str, workspace_id: uuid.UUID) -> VectorStore | None:
        """The hold lets one of two forgets find the store gone; on SQLite a no-match write takes
        the one write lock.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        result = await self.db.execute(
            select(VectorStore)
            .where(VectorStore.id == store_id, VectorStore.workspace_id == workspace_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def by_id(self, store_id: str) -> VectorStore | None:
        result = await self.db.execute(
            select(VectorStore).where(VectorStore.id == store_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def by_id_held(self, store_id: str) -> VectorStore | None:
        """FOR KEY SHARE on PostgreSQL: deleting the store waits for it, updating its other columns
        does not.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        result = await self.db.execute(
            select(VectorStore)
            .where(VectorStore.id == store_id)
            .with_for_update(read=True, key_share=True)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def record_collection(self, store_id: str, dimension: int) -> bool:
        """Conditional on no collection being recorded, so of two files that both created it, one
        records it and the other reads the store again.
        """
        result = await self.db.execute(
            update(VectorStore)
            .where(VectorStore.id == store_id, VectorStore.collection_created.is_(False))
            .values(collection_created=True, embedding_dimension=dimension)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def pin_embedding_target(self, store_id: str, target: str) -> None:
        await self.db.execute(
            update(VectorStore)
            .where(VectorStore.id == store_id, VectorStore.embedding_target.is_(None))
            .values(embedding_target=target)
            .execution_options(synchronize_session=False)
        )

    async def cursor_of(self, store_id: str, workspace_id: uuid.UUID) -> tuple[datetime, str] | None:
        result = await self.db.execute(
            select(VectorStore.created_at, VectorStore.id).where(
                VectorStore.id == store_id, VectorStore.workspace_id == workspace_id
            )
        )
        row = result.one_or_none()
        return None if row is None else (row[0], row[1])

    async def page(self, workspace_id: uuid.UUID, cut: PageCut) -> Sequence[VectorStore]:
        query = select(VectorStore).where(VectorStore.workspace_id == workspace_id)
        forward = cut.fetch_ascending
        if cut.after is not None:
            query = query.where(past(VectorStore.created_at, VectorStore.id, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(VectorStore.created_at, VectorStore.id, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(VectorStore.created_at, VectorStore.id, ascending=forward))
        result = await self.db.execute(query.limit(cut.limit + 1))
        return result.scalars().all()

    async def change(self, row: VectorStore, values: dict[str, Any]) -> VectorStore:
        return await self.update(row, values)

    async def count_on_connection(self, connection_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(func.count()).select_from(VectorStore).where(VectorStore.connection_id == connection_id)
        )
        return int(result.scalar_one())

    async def rename_operator_database(self, old: str, new: str) -> int:
        result = await self.db.execute(
            update(VectorStore)
            .where(VectorStore.connection_id.is_(None), VectorStore.operator_database == old)
            .values(operator_database=new)
        )
        return int(getattr(result, "rowcount", 0) or 0)

    async def remove(self, row: VectorStore) -> None:
        """Files, chunk ids and jobs go with it (ON DELETE CASCADE)."""
        await self.delete(row)
