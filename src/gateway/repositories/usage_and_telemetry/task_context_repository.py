"""Data access for ``usage_task_contexts``. Flushes, never commits; a stored context is never changed."""

import uuid
from collections.abc import Collection
from datetime import datetime
from typing import Never

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import aliased

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageTaskContext
from gateway.repositories.base_repository import BaseRepository


class TaskContextRepository(BaseRepository[UsageTaskContext, Never, Never]):
    """Where each session was working, as its hook reported it."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, UsageTaskContext)

    async def latest_at(self, workspace_id: uuid.UUID, trace_id: str, at: datetime) -> UsageTaskContext | None:
        """The session's context in force at ``at``: the newest one observed no later."""
        result = await self.db.execute(
            select(UsageTaskContext)
            .where(
                UsageTaskContext.workspace_id == workspace_id,
                UsageTaskContext.trace_id == trace_id,
                UsageTaskContext.observed_at <= at,
            )
            .order_by(UsageTaskContext.observed_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def count_for_trace(self, workspace_id: uuid.UUID, trace_id: str) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(UsageTaskContext)
            .where(UsageTaskContext.workspace_id == workspace_id, UsageTaskContext.trace_id == trace_id)
        )
        return result.scalar_one()

    async def insert_absent(
        self,
        *,
        workspace_id: uuid.UUID,
        trace_id: str,
        observed_at: datetime,
        user_id: str | None,
        repo: str,
        branch: str,
    ) -> bool:
        """Stage this context unless the session already holds one observed at the same moment; True when staged."""
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        result = await self.db.execute(
            insert(UsageTaskContext)
            .values(
                workspace_id=workspace_id,
                trace_id=trace_id,
                observed_at=observed_at,
                user_id=user_id,
                repo=repo,
                branch=branch,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    UsageTaskContext.workspace_id,
                    UsageTaskContext.trace_id,
                    UsageTaskContext.observed_at,
                ]
            )
            .returning(UsageTaskContext.trace_id)
        )
        await self.db.flush()
        return result.first() is not None

    async def delete_expired_sessions(self, cutoff: datetime) -> int:
        """Delete every context of each session whose first one is older than ``cutoff``; returns how many.

        A session keeps its whole history or none of it, because a usage row older
        than every kept context is attributed to the session's first one. The age is
        the first context's, so a later branch change does not extend how long a
        session's names are kept.
        """
        other = aliased(UsageTaskContext)
        expired = (
            select(1)
            .where(
                other.workspace_id == UsageTaskContext.workspace_id,
                other.trace_id == UsageTaskContext.trace_id,
                other.observed_at < cutoff,
            )
            .exists()
        )
        result = await self.db.execute(delete(UsageTaskContext).where(expired))
        await self.db.flush()
        return int(getattr(result, "rowcount", 0) or 0)

    async def delete_for_users(self, user_ids: Collection[str]) -> None:
        if not user_ids:
            return
        await self.db.execute(delete(UsageTaskContext).where(UsageTaskContext.user_id.in_(list(user_ids))))
        await self.db.flush()
