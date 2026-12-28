import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import insert_ignoring_duplicates
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.update_check import STATE_ROW_ID, UpdateCheckState
from gateway.repositories.base_repository import BaseRepository
from gateway.schemas.update_check import UpdateCheckAnswer


class UpdateCheckStateRepository(BaseRepository[UpdateCheckState, UpdateCheckAnswer, UpdateCheckAnswer]):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, UpdateCheckState)

    async def get_or_create(self) -> UpdateCheckState:
        """Concurrent first reads return the same row, so the deployment keeps one install ID."""
        row = await self.db.get(UpdateCheckState, STATE_ROW_ID, populate_existing=True)
        if row is None:
            await insert_ignoring_duplicates(
                self.db,
                [UpdateCheckState(id=STATE_ROW_ID)],
                conflict=[UpdateCheckState.id],
                returning=UpdateCheckState.id,
            )
            row = await self.db.get(UpdateCheckState, STATE_ROW_ID, populate_existing=True)
            if row is None:
                raise LookupError("the update check state row is missing after its insert")
        return row

    async def schedule_if_unset(self, next_check_at: datetime) -> None:
        await self.db.execute(
            update(UpdateCheckState)
            .where(UpdateCheckState.id == STATE_ROW_ID, UpdateCheckState.next_check_at.is_(None))
            .values(next_check_at=next_check_at)
            .execution_options(synchronize_session=False)
        )

    async def claim_due_check(self, now: datetime, held_until: datetime) -> uuid.UUID | None:
        """One statement so only one of two polling replicas matches the row; the hold outlives a
        replica that dies mid-check.
        """
        result = await self.db.execute(
            update(UpdateCheckState)
            .where(UpdateCheckState.id == STATE_ROW_ID, UpdateCheckState.next_check_at <= now)
            .values(next_check_at=held_until)
            .returning(UpdateCheckState.install_id)
            .execution_options(synchronize_session=False)
        )
        return result.scalar_one_or_none()

    async def record_answer(self, row: UpdateCheckState, *, enabled: bool, now: datetime) -> UpdateCheckState:
        row.enabled = enabled
        row.answered_at = now
        row.failures = 0
        row.next_check_at = now if enabled else None
        if not enabled:
            row.latest_version = row.release_url = row.checked_version = None
            row.advisories = []
        await self.db.flush()
        return row

    async def record_reply(
        self,
        row: UpdateCheckState,
        *,
        now: datetime,
        version: str,
        latest_version: str | None,
        release_url: str | None,
        advisories: list[dict[str, Any]],
        next_check_at: datetime,
    ) -> None:
        row.last_checked_at = now
        row.checked_version = version
        row.latest_version = latest_version
        row.release_url = release_url
        row.advisories = advisories
        row.failures = 0
        row.next_check_at = next_check_at
        await self.db.flush()

    async def record_failure(self, row: UpdateCheckState, *, next_check_at: datetime) -> None:
        row.failures += 1
        row.next_check_at = next_check_at
        await self.db.flush()
