"""Data access for the setup guide's per-member state (``workspace_member_activation_state``)."""

import uuid

from sqlalchemy import delete, false, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import dialect_name
from gateway.models.tenancy import WorkspaceMemberActivationState


class WorkspaceMemberActivationRepository:
    """One member's setup-guide row in one workspace."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> WorkspaceMemberActivationState | None:
        """The member's row, or None before the guide stored anything for them."""
        return await self.db.get(WorkspaceMemberActivationState, (workspace_id, user_id))

    async def get_for_update(
        self, workspace_id: uuid.UUID, user_id: uuid.UUID
    ) -> WorkspaceMemberActivationState | None:
        """The member's row, and a hold on it until the transaction ends.

        The hold is what lets a caller decide from the row and then write, with no second caller
        deciding from the same state in between.

        On PostgreSQL the hold is this row's own lock.
        SQLite has no row locks, so it is the engine's one write lock, which every other writer in
        the deployment waits on, and a caller that waits out the driver's busy timeout is refused
        rather than ordered behind the holder.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(WorkspaceMemberActivationState).where(false()))
        statement = (
            select(WorkspaceMemberActivationState)
            .where(
                WorkspaceMemberActivationState.workspace_id == workspace_id,
                WorkspaceMemberActivationState.user_id == user_id,
            )
            .with_for_update()
        )
        return (await self.db.execute(statement)).scalar_one_or_none()

    def stage(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> WorkspaceMemberActivationState:
        """Add a new row to the session; the caller flushes it, inside a savepoint where a race is possible."""
        state = WorkspaceMemberActivationState(workspace_id=workspace_id, user_id=user_id)
        self.db.add(state)
        return state
