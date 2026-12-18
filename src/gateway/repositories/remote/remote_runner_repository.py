import uuid
from datetime import datetime
from typing import Any, Never

from sqlalchemy import or_, select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.remote import RemoteRunner
from gateway.repositories.base_repository import BaseRepository


class RemoteRunnerRepository(BaseRepository[RemoteRunner, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, RemoteRunner)

    async def add(
        self,
        *,
        user_id: str,
        workspace_id: uuid.UUID,
        label: str,
        seen_at: datetime,
        agents: list[dict[str, Any]] | None = None,
        projects: list[str] | None = None,
    ) -> RemoteRunner:
        runner = RemoteRunner(
            user_id=user_id,
            workspace_id=workspace_id,
            label=label,
            last_seen_at=seen_at,
            agents=agents or [],
            projects=projects or [],
        )
        self.db.add(runner)
        await self.db.flush()
        return runner

    async def get_owned(self, runner_id: str, user_id: str) -> RemoteRunner | None:
        result = await self.db.execute(
            select(RemoteRunner).where(RemoteRunner.id == runner_id, RemoteRunner.user_id == user_id)
        )
        return result.scalar_one_or_none()

    async def list_owned(self, user_id: str) -> list[RemoteRunner]:
        result = await self.db.execute(
            select(RemoteRunner)
            .where(RemoteRunner.user_id == user_id)
            .order_by(RemoteRunner.created_at, RemoteRunner.id)
        )
        return list(result.scalars().all())

    async def silent_since(self, runner_ids: set[str], cutoff: datetime) -> set[str]:
        """Those of ``runner_ids`` that have sent nothing since ``cutoff``."""
        if not runner_ids:
            return set()
        result = await self.db.execute(
            select(RemoteRunner.id).where(
                RemoteRunner.id.in_(runner_ids),
                or_(RemoteRunner.last_seen_at.is_(None), RemoteRunner.last_seen_at < cutoff),
            )
        )
        return set(result.scalars().all())
