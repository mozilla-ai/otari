"""Data access for the settlement of the batches callers create here."""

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
    """Claim a batch's accounting, its hold and its end, and page the unsettled, in the open block of a Unit of Work."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, BatchRecord)

    async def claim_accounting(self, batch_id: str) -> bool:
        """Mark the batch accounted, returning True to the one caller that moves ``results_accounted_at`` off NULL.

        A batch already ended is not claimed: one stopped part way was charged
        its finished share when it ended, which results read later would charge
        again. The UPDATE takes the row lock, so a concurrent claim or end on
        the same batch waits and then sees it taken.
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
        """Clear the batch's hold, returning it and its name to the one caller that clears it; None when none is left.

        The read locks the row, so a concurrent caller waits and then finds it cleared.
        """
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
        """Mark a batch with no results to account as ended, returning True to the one caller that does."""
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
        """Up to ``limit`` deployment-paid batches created before ``created_before``, neither accounted nor ended.

        The least recently tried come first, a batch never tried before any, so
        a batch that keeps failing leaves room for the rest. ``SWEPT_BATCHES``
        is also the predicate of the index that serves this.
        """
        statement = (
            select(BatchRecord)
            .where(text(SWEPT_BATCHES), BatchRecord.created_at < created_before)
            .order_by(BatchRecord.settle_attempted_at.asc().nulls_first(), BatchRecord.created_at, BatchRecord.id)
            .limit(limit)
        )
        return list((await self.db.execute(statement)).scalars().all())

    async def mark_attempted(self, batch_ids: list[str], *, at: datetime) -> None:
        """Record that the settlement sweep picked these batches at ``at``."""
        if not batch_ids:
            return
        await self.db.execute(
            update(BatchRecord)
            .where(BatchRecord.id.in_(batch_ids))
            .values(settle_attempted_at=at)
            .execution_options(synchronize_session=False)
        )
