from dataclasses import dataclass
from typing import Self

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.budgets.budget_repository import BudgetRepository
from gateway.repositories.budgets.end_user_repository import EndUserRepository
from gateway.repositories.budgets.reservation_repository import ReservationRepository
from gateway.repositories.budgets.scoped_budget_repository import ScopedBudgetRepository
from gateway.repositories.budgets.workspace_budget_default_repository import WorkspaceBudgetDefaultRepository


@dataclass(frozen=True)
class BudgetRepositories:
    """The budgets domain's repositories, all on one Unit of Work."""

    budgets: BudgetRepository
    ceilings: ScopedBudgetRepository
    member_policies: WorkspaceBudgetDefaultRepository
    end_users: EndUserRepository
    reservations: ReservationRepository

    @classmethod
    def on(cls, uow: AsyncSession | UnitOfWork) -> Self:
        """Build every repository on this Unit of Work, or on a session read outside any block."""
        return cls(
            budgets=BudgetRepository(uow),
            ceilings=ScopedBudgetRepository(uow),
            member_policies=WorkspaceBudgetDefaultRepository(uow),
            end_users=EndUserRepository(uow),
            reservations=ReservationRepository(uow),
        )
