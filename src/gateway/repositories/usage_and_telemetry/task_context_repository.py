import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import batched
from typing import Any, Never

from sqlalchemy import ColumnElement, and_, delete, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import aliased

from gateway.core.sql import WorkspaceIds, dialect_name, in_workspaces
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageTaskContext
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.usage_and_telemetry.usage_log_repository import UsageFilters, UsageScope, session_usage
from gateway.types.trace_activity import ActivityTask, SessionTask

# Well under the 32,766 values one statement can bind.
_TRACES_PER_READ = 10_000


@dataclass(frozen=True)
class ReceiptRow:
    repo: str
    branch: str
    cost: Decimal
    tokens: int
    requests: int
    sessions: int
    first_activity: datetime
    last_activity: datetime


@dataclass(frozen=True)
class ReceiptSessionRow:
    trace_id: str
    user_id: str | None
    cost: Decimal
    tokens: int
    requests: int
    first_activity: datetime
    last_activity: datetime


def _claims(usage: Any) -> ColumnElement[bool]:
    """A row older than every context takes the first, since a hook's report is sent after the
    requests that open a session.
    """
    other = aliased(UsageTaskContext)
    same_session = and_(other.workspace_id == usage.c.workspace_id, other.trace_id == usage.c.trace_id)
    in_force = (
        select(func.max(other.observed_at)).where(same_session, other.observed_at <= usage.c.at).scalar_subquery()
    )
    first = select(func.min(other.observed_at)).where(same_session).scalar_subquery()
    return and_(
        UsageTaskContext.workspace_id == usage.c.workspace_id,
        UsageTaskContext.trace_id == usage.c.trace_id,
        UsageTaskContext.observed_at == func.coalesce(in_force, first),
    )


class TaskContextRepository(BaseRepository[UsageTaskContext, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, UsageTaskContext)

    async def latest_at(self, workspace_id: uuid.UUID, trace_id: str, at: datetime) -> UsageTaskContext | None:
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

    async def for_sessions(self, workspace_ids: Collection[uuid.UUID], trace_ids: Collection[str]) -> list[SessionTask]:
        """Every context of those sessions, oldest first."""
        found: list[SessionTask] = []
        for some in batched(trace_ids, _TRACES_PER_READ):
            result = await self.db.execute(
                select(
                    UsageTaskContext.workspace_id,
                    UsageTaskContext.trace_id,
                    UsageTaskContext.observed_at,
                    UsageTaskContext.repo,
                    UsageTaskContext.branch,
                ).where(UsageTaskContext.workspace_id.in_(workspace_ids), UsageTaskContext.trace_id.in_(some))
            )
            found += [
                SessionTask(workspace_id, trace_id, observed_at, ActivityTask(repo, branch))
                for workspace_id, trace_id, observed_at, repo, branch in result.all()
            ]
        return sorted(found, key=lambda context: context.observed_at)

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
        """A session keeps its whole history or none of it, because a usage row older than every
        kept context is attributed to the session's first one.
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

    async def latest_workspace(
        self, workspaces: WorkspaceIds | None, user_id: str, repo: str, branch: str
    ) -> uuid.UUID | None:
        """The workspace this user last reported the branch in, among ``workspaces``."""
        statement = (
            select(UsageTaskContext.workspace_id)
            .where(
                UsageTaskContext.user_id == user_id, UsageTaskContext.repo == repo, UsageTaskContext.branch == branch
            )
            .order_by(UsageTaskContext.observed_at.desc())
            .limit(1)
        )
        if workspaces is not None:
            statement = statement.where(in_workspaces(UsageTaskContext.workspace_id, workspaces))
        result = await self.db.execute(statement)
        return result.scalar_one_or_none()

    async def receipts(
        self, filters: UsageFilters, scope: UsageScope, *, repo: str | None = None, skip: int = 0, limit: int
    ) -> list[ReceiptRow]:
        usage = session_usage(filters, scope, dialect_name(self.db))
        cost = func.coalesce(func.sum(usage.c.cost), 0)
        named = () if repo is None else (UsageTaskContext.repo == repo,)
        result = await self.db.execute(
            select(
                UsageTaskContext.repo,
                UsageTaskContext.branch,
                cost,
                func.coalesce(func.sum(usage.c.tokens), 0),
                func.coalesce(func.sum(usage.c.requests), 0),
                func.count(func.distinct(usage.c.trace_id)),
                func.min(usage.c.at),
                func.max(usage.c.at),
            )
            .select_from(usage)
            .join(UsageTaskContext, _claims(usage))
            .where(*named)
            .group_by(UsageTaskContext.repo, UsageTaskContext.branch)
            .order_by(cost.desc(), UsageTaskContext.repo, UsageTaskContext.branch)
            .offset(skip)
            .limit(limit)
        )
        return [
            ReceiptRow(
                repo=row[0],
                branch=row[1],
                cost=Decimal(row[2]),
                tokens=int(row[3]),
                requests=int(row[4]),
                sessions=int(row[5]),
                first_activity=row[6],
                last_activity=row[7],
            )
            for row in result.all()
        ]

    async def receipt_costs(
        self, filters: UsageFilters, scope: UsageScope, *, branches: Collection[tuple[str, str]]
    ) -> dict[tuple[str, str], Decimal]:
        """What each of those (repo, branch) pairs cost; a pair with no usage is absent."""
        usage = session_usage(filters, scope, dialect_name(self.db))
        result = await self.db.execute(
            select(UsageTaskContext.repo, UsageTaskContext.branch, func.coalesce(func.sum(usage.c.cost), 0))
            .select_from(usage)
            .join(UsageTaskContext, _claims(usage))
            .where(tuple_(UsageTaskContext.repo, UsageTaskContext.branch).in_(list(branches)))
            .group_by(UsageTaskContext.repo, UsageTaskContext.branch)
        )
        return {(repo, branch): Decimal(cost) for repo, branch, cost in result.all()}

    async def receipt_totals(
        self, filters: UsageFilters, scope: UsageScope, *, repo: str, branch: str
    ) -> tuple[Decimal, int, int] | None:
        """A row for an absorbed attempt counts toward cost and tokens but not requests, so a branch
        can exist with zero requests.
        """
        usage = session_usage(filters, scope, dialect_name(self.db))
        result = await self.db.execute(
            select(
                func.coalesce(func.sum(usage.c.cost), 0),
                func.coalesce(func.sum(usage.c.tokens), 0),
                func.coalesce(func.sum(usage.c.requests), 0),
                func.count(),
            )
            .select_from(usage)
            .join(UsageTaskContext, _claims(usage))
            .where(UsageTaskContext.repo == repo, UsageTaskContext.branch == branch)
        )
        row = result.one()
        if not row[3]:
            return None
        return Decimal(row[0]), int(row[1]), int(row[2])

    async def receipt_sessions(
        self, filters: UsageFilters, scope: UsageScope, *, repo: str, branch: str, limit: int
    ) -> list[ReceiptSessionRow]:
        usage = session_usage(filters, scope, dialect_name(self.db))
        last = func.max(usage.c.at)
        result = await self.db.execute(
            select(
                usage.c.trace_id,
                func.max(usage.c.user_id),
                func.coalesce(func.sum(usage.c.cost), 0),
                func.coalesce(func.sum(usage.c.tokens), 0),
                func.coalesce(func.sum(usage.c.requests), 0),
                func.min(usage.c.at),
                last,
            )
            .select_from(usage)
            .join(UsageTaskContext, _claims(usage))
            .where(UsageTaskContext.repo == repo, UsageTaskContext.branch == branch)
            .group_by(usage.c.trace_id)
            .order_by(last.desc(), usage.c.trace_id)
            .limit(limit)
        )
        return [
            ReceiptSessionRow(
                trace_id=row[0],
                user_id=row[1],
                cost=Decimal(row[2]),
                tokens=int(row[3]),
                requests=int(row[4]),
                first_activity=row[5],
                last_activity=row[6],
            )
            for row in result.all()
        ]

    async def receipt_models(
        self, filters: UsageFilters, scope: UsageScope, *, repo: str, branch: str, limit: int
    ) -> list[tuple[str, Decimal, int, int]]:
        usage = session_usage(filters, scope, dialect_name(self.db))
        cost = func.coalesce(func.sum(usage.c.cost), 0)
        result = await self.db.execute(
            select(
                usage.c.model,
                cost,
                func.coalesce(func.sum(usage.c.tokens), 0),
                func.coalesce(func.sum(usage.c.requests), 0),
            )
            .select_from(usage)
            .join(UsageTaskContext, _claims(usage))
            .where(UsageTaskContext.repo == repo, UsageTaskContext.branch == branch)
            .group_by(usage.c.model)
            .order_by(cost.desc(), usage.c.model)
            .limit(limit)
        )
        return [(row[0], Decimal(row[1]), int(row[2]), int(row[3])) for row in result.all()]
