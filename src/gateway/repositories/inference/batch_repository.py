from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Never, cast

from sqlalchemy import select, text, update
from sqlalchemy.engine import CursorResult

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.inference import SWEPT_BATCHES, BatchRecord
from gateway.repositories.base_repository import BaseRepository

if TYPE_CHECKING:
    from decimal import Decimal


class BatchRepository(BaseRepository[BatchRecord, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, BatchRecord)

    async def claim_accounting(self, batch_id: str) -> bool:
        """A batch already ended is not claimed: one stopped part way was charged its finished share
        at end, which results would charge again.
        """
        statement = (
            update(BatchRecord)
            .where(
                BatchRecord.id == batch_id,
                BatchRecord.results_accounted_at.is_(None),
                BatchRecord.ended_at.is_(None),
            )
            .values(results_accounted_at=datetime.now(UTC))
            .execution_options(synchronize_session=False)
        )
        result = cast("CursorResult[Any]", await self.db.execute(statement))
        return bool(result.rowcount)

    async def take_hold(self, batch_id: str) -> tuple[Decimal, str] | None:
        """The read locks the row, so a concurrent caller waits and then finds it cleared."""
        found = (
            await self.db.execute(
                select(BatchRecord.held, BatchRecord.hold_id)
                .where(BatchRecord.id == batch_id, BatchRecord.held.is_not(None))
                .with_for_update()
            )
        ).one_or_none()
        if found is None or found.held is None:
            return None
        await self.db.execute(
            update(BatchRecord)
            .where(BatchRecord.id == batch_id)
            .values(held=None, hold_id=None)
            .execution_options(synchronize_session=False)
        )
        return found.held, found.hold_id or ""

    async def end(self, batch_id: str) -> bool:
        statement = (
            update(BatchRecord)
            .where(
                BatchRecord.id == batch_id, BatchRecord.ended_at.is_(None), BatchRecord.results_accounted_at.is_(None)
            )
            .values(ended_at=datetime.now(UTC))
            .execution_options(synchronize_session=False)
        )
        result = cast("CursorResult[Any]", await self.db.execute(statement))
        return bool(result.rowcount)

    async def unsettled(self, *, created_before: datetime, limit: int) -> list[BatchRecord]:
        """Least recently tried first, so a batch that keeps failing leaves room for the rest."""
        statement = (
            select(BatchRecord)
            .where(text(SWEPT_BATCHES), BatchRecord.created_at < created_before)
            .order_by(BatchRecord.settle_attempted_at.asc().nulls_first(), BatchRecord.created_at, BatchRecord.id)
            .limit(limit)
        )
        return list((await self.db.execute(statement)).scalars().all())

    async def mark_attempted(self, batch_ids: list[str], *, at: datetime) -> None:
        if not batch_ids:
            return
        await self.db.execute(
            update(BatchRecord)
            .where(BatchRecord.id.in_(batch_ids))
            .values(settle_attempted_at=at)
            .execution_options(synchronize_session=False)
        )
