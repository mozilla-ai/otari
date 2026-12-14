"""Data access for ``usage_task_contexts``. Flushes, never commits; a stored context is never changed."""

import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Never

from sqlalchemy import ColumnElement, and_, delete, func, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import aliased

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageTaskContext
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.usage_and_telemetry.usage_log_repository import UsageFilters, UsageScope, session_usage


@dataclass(frozen=True)
class ReceiptRow:
    """What one branch of one repository cost over the rows read."""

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
    """One session's share of a branch's cost."""

    trace_id: str
    user_id: str | None
    cost: Decimal
    tokens: int
    requests: int
    first_activity: datetime
    last_activity: datetime


def _claims(usage: Any) -> ColumnElement[bool]:
    """Join a usage row to the one context that claims it.

    That is the session's newest context observed no later than the row. A row
    older than every context takes the first: a hook's report is queued and sent
    after the fact, so the requests that open a session land before it.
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

    async def receipts(
        self, filters: UsageFilters, scope: UsageScope, *, skip: int = 0, limit: int
    ) -> list[ReceiptRow]:
        """The cost of each branch the matching usage was spent on, dearest first."""
        usage = session_usage(filters, scope, dialect_name(self.db))
        cost = func.coalesce(func.sum(usage.c.cost), 0)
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

    async def receipt_totals(
        self, filters: UsageFilters, scope: UsageScope, *, repo: str, branch: str
    ) -> tuple[Decimal, int, int] | None:
        """One branch's whole cost, as ``(cost, tokens, requests)``; None when no usage row matched it.

        A row for an absorbed attempt counts toward the cost and tokens but not the requests,
        so a branch can exist with zero requests.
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
        """Each session's share of one branch's cost, newest first."""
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
        """One branch's cost by model, as ``(model, cost, tokens, requests)``, dearest first."""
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
