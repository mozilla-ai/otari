import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Any, Never

from sqlalchemy import delete, select, update

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreLeftover
from gateway.repositories.base_repository import BaseRepository


class VectorStoreLeftoverRepository(BaseRepository[VectorStoreLeftover, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreLeftover)

    async def add(self, **values: Any) -> None:
        self.db.add(VectorStoreLeftover(**values))
        await self.db.flush()

    async def store_was_deleted(self, store_id: str) -> bool:
        result = await self.db.execute(
            select(VectorStoreLeftover.id)
            .where(VectorStoreLeftover.vector_store_id == store_id, VectorStoreLeftover.file_id.is_(None))
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def any_due(self, now: datetime) -> bool:
        result = await self.db.execute(
            select(VectorStoreLeftover.id).where(VectorStoreLeftover.run_after <= now).limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def claim_due(self, now: datetime, *, held_until: datetime) -> VectorStoreLeftover | None:
        """The one due longest, its ``attempts`` counted and its ``run_after`` pushed to ``held_until`` so no other
        worker takes it meanwhile; ``attempts`` then fences what this claim records.
        """
        for _ in range(3):
            result = await self.db.execute(
                select(VectorStoreLeftover)
                .where(VectorStoreLeftover.run_after <= now)
                .order_by(VectorStoreLeftover.run_after, VectorStoreLeftover.id)
                .limit(1)
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None
            claimed = await self.db.execute(
                update(VectorStoreLeftover)
                .where(
                    VectorStoreLeftover.id == row.id,
                    VectorStoreLeftover.attempts == row.attempts,
                    VectorStoreLeftover.run_after <= now,
                )
                .values(attempts=row.attempts + 1, run_after=held_until)
                .execution_options(synchronize_session=False)
            )
            if getattr(claimed, "rowcount", 0) == 1:
                await self.db.refresh(row)
                return row
        return None

    async def settle(self, leftover_id: uuid.UUID, attempt: int, values: dict[str, Any]) -> bool:
        result = await self.db.execute(
            update(VectorStoreLeftover)
            .where(VectorStoreLeftover.id == leftover_id, VectorStoreLeftover.attempts == attempt)
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def finish(self, leftover_id: uuid.UUID, attempt: int) -> bool:
        result = await self.db.execute(
            delete(VectorStoreLeftover).where(
                VectorStoreLeftover.id == leftover_id, VectorStoreLeftover.attempts == attempt
            )
        )
        return getattr(result, "rowcount", 0) == 1

    async def on_connection(self, connection_id: uuid.UUID) -> Sequence[VectorStoreLeftover]:
        result = await self.db.execute(
            select(VectorStoreLeftover).where(VectorStoreLeftover.connection_id == connection_id)
        )
        return result.scalars().all()

    async def clear_creators(self, user_ids: Collection[str]) -> None:
        await self.db.execute(
            update(VectorStoreLeftover)
            .where(VectorStoreLeftover.created_by.in_(list(user_ids)))
            .values(created_by=None)
            .execution_options(synchronize_session=False)
        )

    async def names_creator(self, user_ids: Collection[str]) -> bool:
        named = VectorStoreLeftover.created_by.in_(list(user_ids))
        return (await self.db.execute(select(VectorStoreLeftover.id).where(named).limit(1))).first() is not None

    async def remove(self, row: VectorStoreLeftover) -> None:
        await self.db.delete(row)
        await self.db.flush()
