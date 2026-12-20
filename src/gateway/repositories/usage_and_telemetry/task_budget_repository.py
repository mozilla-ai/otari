"""Data access for ``usage_task_budgets``. Flushes, never commits."""

import uuid
from collections.abc import Collection
from datetime import UTC, datetime
from decimal import Decimal
from typing import Never

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from gateway.core.sql import WorkspaceIds, dialect_name, in_workspaces
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageTaskBudget
from gateway.repositories.base_repository import BaseRepository


class TaskBudgetRepository(BaseRepository[UsageTaskBudget, Never, Never]):
    """What each user set as the budget of a branch."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, UsageTaskBudget)

    async def limit(self, workspace_id: uuid.UUID, user_id: str, repo: str, branch: str) -> Decimal | None:
        result = await self.db.execute(
            select(UsageTaskBudget.limit_usd).where(
                UsageTaskBudget.workspace_id == workspace_id,
                UsageTaskBudget.user_id == user_id,
                UsageTaskBudget.repo == repo,
                UsageTaskBudget.branch == branch,
            )
        )
        return result.scalar_one_or_none()

    async def limits_of(self, workspaces: WorkspaceIds | None, user_id: str) -> dict[tuple[str, str], Decimal]:
        """One user's budgets by ``(repo, branch)``; where two workspaces hold one, the one set last."""
        statement = (
            select(UsageTaskBudget.repo, UsageTaskBudget.branch, UsageTaskBudget.limit_usd)
            .where(UsageTaskBudget.user_id == user_id)
            .order_by(UsageTaskBudget.updated_at)
        )
        if workspaces is not None:
            statement = statement.where(in_workspaces(UsageTaskBudget.workspace_id, workspaces))
        result = await self.db.execute(statement)
        return {(row[0], row[1]): Decimal(row[2]) for row in result.all()}

    async def put(self, workspace_id: uuid.UUID, user_id: str, repo: str, branch: str, limit_usd: Decimal) -> None:
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        now = datetime.now(UTC)
        await self.db.execute(
            insert(UsageTaskBudget)
            .values(
                workspace_id=workspace_id,
                user_id=user_id,
                repo=repo,
                branch=branch,
                limit_usd=limit_usd,
                updated_at=now,
            )
            .on_conflict_do_update(
                index_elements=[
                    UsageTaskBudget.workspace_id,
                    UsageTaskBudget.user_id,
                    UsageTaskBudget.repo,
                    UsageTaskBudget.branch,
                ],
                set_={"limit_usd": limit_usd, "updated_at": now},
            )
        )
        await self.db.flush()

    async def remove(self, workspace_id: uuid.UUID, user_id: str, repo: str, branch: str) -> None:
        await self.db.execute(
            delete(UsageTaskBudget).where(
                UsageTaskBudget.workspace_id == workspace_id,
                UsageTaskBudget.user_id == user_id,
                UsageTaskBudget.repo == repo,
                UsageTaskBudget.branch == branch,
            )
        )
        await self.db.flush()

    async def remove_in(self, workspaces: WorkspaceIds | None, user_id: str, repo: str, branch: str) -> None:
        """Remove one user's budget for a branch from each of ``workspaces``, the ones ``limits_of`` reads."""
        statement = delete(UsageTaskBudget).where(
            UsageTaskBudget.user_id == user_id, UsageTaskBudget.repo == repo, UsageTaskBudget.branch == branch
        )
        if workspaces is not None:
            statement = statement.where(in_workspaces(UsageTaskBudget.workspace_id, workspaces))
        await self.db.execute(statement)
        await self.db.flush()

    async def delete_for_users(self, user_ids: Collection[str]) -> None:
        if not user_ids:
            return
        await self.db.execute(delete(UsageTaskBudget).where(UsageTaskBudget.user_id.in_(list(user_ids))))
        await self.db.flush()

    async def delete_set_before(self, cutoff: datetime) -> int:
        """Delete every budget last set before ``cutoff``; returns how many."""
        result = await self.db.execute(delete(UsageTaskBudget).where(UsageTaskBudget.updated_at < cutoff))
        await self.db.flush()
        return int(getattr(result, "rowcount", 0) or 0)
