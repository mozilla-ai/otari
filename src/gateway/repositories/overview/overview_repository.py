import uuid
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import ColumnElement, case, func, literal, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.models.api_keys import APIKey
from gateway.models.budgets import Budget, ScopedBudget
from gateway.models.tenancy import Workspace, WorkspaceMember
from gateway.models.users import User

_ZERO = Decimal(0)


@dataclass(frozen=True)
class Allocation:
    """scope_type and scope_id are None for a budget judged through its users, which caps no scope."""

    name: str | None
    budget_id: str
    spent: float
    allocated: float
    scope_type: str | None = None
    scope_id: str | None = None


@dataclass(frozen=True)
class CeilingRollup:
    capped_count: int
    over_count: int
    near_count: int
    worst: Allocation | None


def _owned_by(organization_id: uuid.UUID | None) -> ColumnElement[bool]:
    if organization_id is None:
        return Budget.organization_id.is_(None)
    return Budget.organization_id == organization_id


class OverviewRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def count_active_keys(self, *, workspace_id: uuid.UUID | None, organization_id: uuid.UUID) -> int:

        stmt = select(func.count()).select_from(APIKey).where(APIKey.is_active.is_(True))
        if workspace_id is not None:
            return int(await self.db.scalar(stmt.where(APIKey.workspace_id == workspace_id)) or 0)
        stmt = stmt.join(Workspace, APIKey.workspace_id == col(Workspace.id)).where(
            col(Workspace.organization_id) == organization_id
        )
        return int(await self.db.scalar(stmt) or 0)

    async def count_active_workspace_members(self, workspace_id: uuid.UUID) -> int:
        """One workspace, never the organization: a member of the organization need not be a member
        of every workspace.
        """

        stmt = (
            select(func.count())
            .select_from(WorkspaceMember)
            .where(col(WorkspaceMember.workspace_id) == workspace_id, col(WorkspaceMember.status) == "active")
        )
        return int(await self.db.scalar(stmt) or 0)

    async def budget_allocations(self, *, owner_organization_id: uuid.UUID | None) -> list[Allocation]:
        """max_budget is a per-user cap shared by a budget's users, so the allocation is the cap
        times the number of active users holding it.
        """

        rollup = (
            select(
                User.budget_id.label("budget_id"),
                func.count().label("user_count"),
                # Decimal defaults rather than 0.0: coalesce(numeric, double precision) rolls exact
                # counters up through a float in PostgreSQL.
                func.coalesce(func.sum(User.spend), _ZERO).label("spend"),
                func.coalesce(func.sum(User.reserved), _ZERO).label("reserved"),
            )
            .where(User.budget_id.is_not(None), User.deleted_at.is_(None))
            .group_by(User.budget_id)
            .subquery()
        )
        stmt = (
            select(Budget, rollup.c.user_count, rollup.c.spend, rollup.c.reserved)
            .join(rollup, Budget.budget_id == rollup.c.budget_id)
            .where(_owned_by(owner_organization_id), Budget.max_budget.is_not(None))
        )
        rows = (await self.db.execute(stmt)).all()
        return [
            Allocation(
                name=budget.name,
                budget_id=budget.budget_id,
                spent=float(spend) + float(reserved),
                allocated=float(budget.max_budget) * user_count,
            )
            for budget, user_count, spend, reserved in rows
            if user_count > 0
        ]

    async def ceiling_rollup(self, *, owner_organization_id: uuid.UUID | None, warn_at: float) -> CeilingRollup:
        spent = ScopedBudget.current_spend + ScopedBudget.reserved_spend
        # A zero cap admits nothing, so any spend against it reads as fully used.
        utilization = case(
            (Budget.max_budget > 0, spent / Budget.max_budget),
            (spent > 0, literal(1.0)),
            else_=literal(0.0),
        )
        capped = (
            select(ScopedBudget, Budget.max_budget, utilization.label("utilization"))
            .join(Budget, ScopedBudget.budget_id == Budget.budget_id)
            .where(_owned_by(owner_organization_id), Budget.max_budget.is_not(None))
        ).subquery()
        counts = (
            await self.db.execute(
                select(
                    func.count(),
                    func.count().filter(capped.c.utilization >= 1),
                    func.count().filter(capped.c.utilization >= warn_at, capped.c.utilization < 1),
                ).select_from(capped)
            )
        ).one()
        worst_row = (
            await self.db.execute(
                select(ScopedBudget, Budget.max_budget)
                .join(Budget, ScopedBudget.budget_id == Budget.budget_id)
                .where(_owned_by(owner_organization_id), Budget.max_budget.is_not(None))
                .order_by(utilization.desc(), ScopedBudget.id)
                .limit(1)
            )
        ).first()
        worst = None
        if worst_row is not None:
            ceiling, max_budget = worst_row
            assert max_budget is not None
            worst = Allocation(
                name=ceiling.name,
                budget_id=ceiling.budget_id,
                spent=float(ceiling.current_spend) + float(ceiling.reserved_spend),
                allocated=float(max_budget),
                scope_type=ceiling.scope_type,
                scope_id=ceiling.scope_id,
            )
        return CeilingRollup(capped_count=counts[0], over_count=counts[1], near_count=counts[2], worst=worst)

    async def count_ceilings(self, organization_id: uuid.UUID) -> int:

        stmt = (
            select(func.count())
            .select_from(ScopedBudget)
            .join(Budget, ScopedBudget.budget_id == Budget.budget_id)
            .where(Budget.organization_id == organization_id)
        )
        return int(await self.db.scalar(stmt) or 0)

    async def count_budgets(self, *, owner_organization_id: uuid.UUID | None) -> int:
        stmt = select(func.count()).select_from(Budget).where(_owned_by(owner_organization_id))
        return int(await self.db.scalar(stmt) or 0)

    async def workspace_organization(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        """The caller names the workspace, so without this check the counts would report another
        organization's rail to anyone who guessed an id.
        """

        owner: uuid.UUID | None = await self.db.scalar(
            select(col(Workspace.organization_id)).where(col(Workspace.id) == workspace_id)
        )
        return owner
