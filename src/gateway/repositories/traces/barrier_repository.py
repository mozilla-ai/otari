import uuid
from collections.abc import Collection
from datetime import datetime
from typing import Never

from sqlalchemy import delete, or_, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.traces import TraceContentBarrier, TraceUserBarrier
from gateway.repositories.base_repository import BaseRepository


class ContentBarrierRepository(BaseRepository[TraceContentBarrier, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, TraceContentBarrier)

    async def generation(self, workspace_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(TraceContentBarrier.generation).where(TraceContentBarrier.workspace_id == workspace_id)
        )
        return int(result.scalar_one_or_none() or 0)

    async def lock(self, workspace_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, int]:
        """Rows are created first so there is always a row to lock, and locked in id order so
        transactions cannot deadlock.
        """
        if not workspace_ids:
            return {}
        ordered = sorted(workspace_ids, key=str)
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        await self.db.execute(
            insert(TraceContentBarrier)
            .values([{"workspace_id": workspace_id, "generation": 0} for workspace_id in ordered])
            .on_conflict_do_nothing(index_elements=[TraceContentBarrier.workspace_id])
        )
        result = await self.db.execute(
            select(TraceContentBarrier.workspace_id, TraceContentBarrier.generation)
            .where(TraceContentBarrier.workspace_id.in_(ordered))
            .order_by(TraceContentBarrier.workspace_id)
            .with_for_update()
        )
        return {workspace_id: int(generation) for workspace_id, generation in result.tuples().all()}

    async def advance(self, workspace_id: uuid.UUID) -> None:
        await self.lock([workspace_id])
        await self.db.execute(
            update(TraceContentBarrier)
            .where(TraceContentBarrier.workspace_id == workspace_id)
            .values(generation=TraceContentBarrier.generation + 1)
        )


class UserBarrierRepository(BaseRepository[TraceUserBarrier, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, TraceUserBarrier)

    async def lock(self, user_ids: Collection[str]) -> dict[str, datetime | None]:
        """The upsert both creates and locks a row, so retention deleting it between create and lock
        cannot leave the user unlocked.
        """
        if not user_ids:
            return {}
        ordered = sorted(user_ids)
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        statement = insert(TraceUserBarrier).values([{"user_id": user_id} for user_id in ordered])
        await self.db.execute(
            statement.on_conflict_do_update(
                index_elements=[TraceUserBarrier.user_id], set_={"user_id": statement.excluded.user_id}
            )
        )
        result = await self.db.execute(
            select(TraceUserBarrier.user_id, TraceUserBarrier.erased_at)
            .where(TraceUserBarrier.user_id.in_(ordered))
            .order_by(TraceUserBarrier.user_id)
            .with_for_update()
        )
        return dict(result.tuples().all())

    async def forget_erased_before(
        self, cutoff: datetime, *, limit: int, after: str | None = None
    ) -> tuple[int, str | None]:
        """limit bounds how long writers are held off: a write locks the row of every user it stores
        for, and would otherwise time out and drop spans.
        """
        expired = or_(TraceUserBarrier.erased_at.is_(None), TraceUserBarrier.erased_at < cutoff)
        candidates = select(TraceUserBarrier.user_id).where(expired)
        if after is not None:
            candidates = candidates.where(TraceUserBarrier.user_id > after)
        locked = await self.db.execute(
            candidates.order_by(TraceUserBarrier.user_id).limit(limit).with_for_update(skip_locked=True)
        )
        user_ids = list(locked.scalars().all())
        if not user_ids:
            return 0, None
        # The predicate repeats: SQLite has no FOR UPDATE, so a row erased since the select must not
        # be deleted.
        result = await self.db.execute(delete(TraceUserBarrier).where(TraceUserBarrier.user_id.in_(user_ids), expired))
        forgotten = int(getattr(result, "rowcount", 0) or 0)
        return forgotten, user_ids[-1] if len(user_ids) == limit else None

    async def erase(self, user_id: str, at: datetime) -> None:
        await self.lock([user_id])
        await self.db.execute(update(TraceUserBarrier).where(TraceUserBarrier.user_id == user_id).values(erased_at=at))
