import uuid
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, and_, case, delete, select, update

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStoreLeftover
from gateway.repositories.base_repository import BaseRepository


def _on(connection_id: uuid.UUID | None, operator_database: str | None) -> ColumnElement[bool]:
    if connection_id is not None:
        return VectorStoreLeftover.connection_id == connection_id
    return and_(VectorStoreLeftover.connection_id.is_(None), VectorStoreLeftover.operator_database == operator_database)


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

    async def claim_due(
        self, now: datetime, *, held_until: Callable[[int], datetime], batch: int = 1
    ) -> list[VectorStoreLeftover]:
        """The record due longest and, for a file's, up to ``batch`` due file records of its store in all, each with
        ``attempts`` and ``failures`` counted and ``run_after`` pushed to ``held_until(failures)`` so no other
        worker takes it meanwhile; ``attempts`` then fences what this claim records.
        """
        for _ in range(3):
            result = await self.db.execute(
                select(VectorStoreLeftover)
                .where(VectorStoreLeftover.run_after <= now)
                .order_by(VectorStoreLeftover.run_after, VectorStoreLeftover.id)
                .limit(1)
            )
            lead = result.scalar_one_or_none()
            if lead is None:
                return []
            if not await self._claim(lead, now, held_until):
                continue
            claimed = [lead]
            if lead.file_id is not None and batch > 1:
                siblings = await self.db.execute(
                    select(VectorStoreLeftover)
                    .where(
                        VectorStoreLeftover.run_after <= now,
                        VectorStoreLeftover.vector_store_id == lead.vector_store_id,
                        VectorStoreLeftover.file_id.is_not(None),
                        VectorStoreLeftover.id != lead.id,
                    )
                    .order_by(VectorStoreLeftover.run_after, VectorStoreLeftover.id)
                    .limit(batch - 1)
                )
                claimed.extend([row for row in siblings.scalars().all() if await self._claim(row, now, held_until)])
            return claimed
        return []

    async def _claim(self, row: VectorStoreLeftover, now: datetime, held_until: Callable[[int], datetime]) -> bool:
        claimed = await self.db.execute(
            update(VectorStoreLeftover)
            .where(
                VectorStoreLeftover.id == row.id,
                VectorStoreLeftover.attempts == row.attempts,
                VectorStoreLeftover.run_after <= now,
            )
            .values(attempts=row.attempts + 1, failures=row.failures + 1, run_after=held_until(row.failures + 1))
            .execution_options(synchronize_session=False)
        )
        if getattr(claimed, "rowcount", 0) != 1:
            return False
        await self.db.refresh(row)
        return True

    async def hold_back(
        self,
        *,
        connection_id: uuid.UUID | None,
        operator_database: str | None,
        excluding: Collection[uuid.UUID],
        until: datetime,
        failures: int,
    ) -> None:
        """Push every other record on that database to ``until`` at the earliest, sharing ``failures``."""
        await self.db.execute(
            update(VectorStoreLeftover)
            .where(
                _on(connection_id, operator_database),
                VectorStoreLeftover.id.not_in(list(excluding)),
                VectorStoreLeftover.run_after < until,
            )
            .values(
                run_after=until,
                failures=case((VectorStoreLeftover.failures < failures, failures), else_=VectorStoreLeftover.failures),
            )
            .execution_options(synchronize_session=False)
        )

    async def overdue_on(
        self,
        *,
        connection_id: uuid.UUID | None,
        operator_database: str | None,
        removed_before: datetime,
        excluding: Collection[uuid.UUID],
    ) -> Sequence[VectorStoreLeftover]:
        """The records on that database removed before ``removed_before`` that have failed or been held back."""
        result = await self.db.execute(
            select(VectorStoreLeftover).where(
                _on(connection_id, operator_database),
                VectorStoreLeftover.id.not_in(list(excluding)),
                VectorStoreLeftover.removed_at <= removed_before,
                VectorStoreLeftover.failures > 0,
            )
        )
        return result.scalars().all()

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
