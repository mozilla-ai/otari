import uuid

from sqlalchemy import delete, false, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import dialect_name
from gateway.models.tenancy import WorkspaceMemberActivationState


class WorkspaceMemberActivationRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> WorkspaceMemberActivationState | None:
        return await self.db.get(WorkspaceMemberActivationState, (workspace_id, user_id))

    async def get_for_update(
        self, workspace_id: uuid.UUID, user_id: uuid.UUID
    ) -> WorkspaceMemberActivationState | None:
        """On SQLite the hold is the engine's one write lock, and a caller that waits out the busy
        timeout is refused rather than ordered.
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
        state = WorkspaceMemberActivationState(workspace_id=workspace_id, user_id=user_id)
        self.db.add(state)
        return state
