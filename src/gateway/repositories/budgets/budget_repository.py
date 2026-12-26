import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Never

from sqlalchemy import ColumnElement, delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.budget_exceptions import BudgetStillReferencedError
from gateway.models.budgets import BUDGET_ORIGIN_CONFIG, Budget, BudgetResetLog
from gateway.models.users import User
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.users_repository import retime_budget_users

_COPIED_CAPS = ("token_limit", "request_limit", "rpm_limit", "tpm_limit", "budget_duration_sec", "reset_alignment")


def _in_reach_of(organization_id: uuid.UUID) -> ColumnElement[bool]:
    return or_(Budget.organization_id.is_(None), Budget.organization_id == organization_id)


class BudgetRepository(BaseRepository[Budget, Never, Never]):
    def __init__(self, uow: AsyncSession | UnitOfWork) -> None:
        super().__init__(uow, Budget)

    async def add(self, budget: Budget) -> Budget:
        self.db.add(budget)
        await self.db.flush()
        await self.db.refresh(budget)
        return budget

    async def add_lifetime_cap(self, *, organization_id: uuid.UUID | None, name: str, max_budget: Decimal) -> str:
        budget = await self.add(Budget(organization_id=organization_id, name=name, max_budget=max_budget))
        return budget.budget_id

    async def add_copy(self, budget: Budget, *, max_budget: Decimal) -> Budget:
        return await self.add(
            Budget(
                organization_id=budget.organization_id,
                name=budget.name,
                max_budget=max_budget,
                **{field: getattr(budget, field) for field in _COPIED_CAPS},
            )
        )

    async def add_if_absent(self, budget_id: str) -> bool:
        """The insert runs in a SAVEPOINT, so losing the race rolls back this row alone."""
        try:
            async with self.db.begin_nested():
                self.db.add(Budget(budget_id=budget_id))
        except IntegrityError:
            return False
        return True

    async def usage(self, budget_id: str) -> tuple[int, float, float]:
        row = (
            await self.db.execute(
                select(
                    func.count(),
                    # Decimal defaults: ``coalesce(numeric, double precision)`` would sum exact counters as floats.
                    func.coalesce(func.sum(User.spend), Decimal(0)),
                    func.coalesce(func.sum(User.reserved), Decimal(0)),
                ).where(User.budget_id == budget_id, User.deleted_at.is_(None))
            )
        ).one()
        return int(row[0]), float(row[1]), float(row[2])

    async def count_by_organization(self, organization_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(func.count()).select_from(Budget).where(Budget.organization_id == organization_id)
        )
        return result.scalar_one()

    async def count_users_for_budget(self, budget_id: str) -> int:
        result = await self.db.execute(select(func.count()).select_from(User).where(User.budget_id == budget_id))
        return result.scalar_one()

    async def minute_limits_for_user(self, user_id: str) -> tuple[str, int | None, int | None] | None:
        """A budget that sets neither limit is still returned: a per: budget rate limit counts its
        users by it.
        """
        row = (
            await self.db.execute(
                select(Budget.budget_id, Budget.rpm_limit, Budget.tpm_limit)
                .join(User, User.budget_id == Budget.budget_id)
                .where(User.user_id == user_id, User.deleted_at.is_(None))
            )
        ).first()
        if row is None:
            return None
        return row.budget_id, row.rpm_limit, row.tpm_limit

    async def get_by_id_and_organization(self, budget_id: str, organization_id: uuid.UUID) -> Budget | None:
        result = await self.db.execute(
            select(Budget).where(Budget.budget_id == budget_id, Budget.organization_id == organization_id)
        )
        return result.scalar_one_or_none()

    async def get_in_reach_of(self, budget_id: str, organization_id: uuid.UUID) -> Budget | None:
        result = await self.db.execute(
            select(Budget).where(Budget.budget_id == budget_id, _in_reach_of(organization_id))
        )
        return result.scalar_one_or_none()

    async def list_in_reach_of(self, organization_id: uuid.UUID, *, skip: int, limit: int) -> list[Budget]:
        result = await self.db.execute(
            select(Budget)
            .where(_in_reach_of(organization_id))
            .order_by(Budget.created_at, Budget.budget_id)
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_many(self, budget_ids: Sequence[str]) -> dict[str, Budget]:
        result = await self.db.execute(select(Budget).where(Budget.budget_id.in_(budget_ids)))
        return {budget.budget_id: budget for budget in result.scalars().all()}

    async def list_by_organization(self, organization_id: uuid.UUID, *, skip: int, limit: int) -> list[Budget]:
        result = await self.db.execute(
            select(Budget)
            .where(Budget.organization_id == organization_id)
            .order_by(Budget.created_at, Budget.budget_id)
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def remove_reset_logs(self, budget_id: str) -> None:
        """budget_reset_logs.budget_id is NOT NULL with no ondelete, so a budget that has reset
        cannot be removed until its history is.
        """
        await self.db.execute(delete(BudgetResetLog).where(BudgetResetLog.budget_id == budget_id))

    async def remove(self, budget: Budget) -> None:
        # A failed flush expires the row, so the ID is read before it.
        budget_id = budget.budget_id
        await self.db.delete(budget)
        try:
            await self.db.flush()
        except IntegrityError:
            raise BudgetStillReferencedError(budget_id) from None

    async def set_declared_digest(self, budget_id: str, digest: str) -> None:
        await self.db.execute(
            update(Budget)
            .where(Budget.budget_id == budget_id)
            .values(declared_digest=digest)
            .execution_options(synchronize_session=False)
        )

    async def mark_declared(self, budget_ids: Collection[str]) -> None:
        """A budget losing the mark loses its digest too, so declaring it again rewrites the entry
        over any API change.
        """
        declared = list(budget_ids)
        if declared:
            await self.db.execute(
                update(Budget)
                .where(
                    Budget.budget_id.in_(declared),
                    or_(Budget.origin.is_(None), Budget.origin != BUDGET_ORIGIN_CONFIG),
                )
                .values(origin=BUDGET_ORIGIN_CONFIG)
                .execution_options(synchronize_session=False)
            )
        await self.db.execute(
            update(Budget)
            .where(Budget.origin == BUDGET_ORIGIN_CONFIG, Budget.budget_id.not_in(declared))
            .values(origin=None, declared_digest=None)
            .execution_options(synchronize_session=False)
        )

    async def retime_users_for_budget(
        self, budget_id: str, *, budget_started_at: datetime | None, next_budget_reset_at: datetime | None
    ) -> None:
        """Set the reset schedule on the budget's users, leaving counters untouched.

        A user whose period has already ended is skipped, so their due reset is kept.
        """
        await retime_budget_users(
            self.db, budget_id, budget_started_at=budget_started_at, next_budget_reset_at=next_budget_reset_at
        )
