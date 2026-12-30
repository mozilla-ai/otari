from collections.abc import Collection
from datetime import datetime
from typing import Never

from sqlalchemy import ColumnElement, delete, false, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import dialect_name, utc_bound
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.users import User
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.users_repository import live_end_user_conditions


class EndUserRepository(BaseRepository[User, Never, Never]):
    def __init__(self, uow: AsyncSession | UnitOfWork) -> None:
        super().__init__(uow, User)

    async def find(self, owner_user_id: str, external_id: str) -> User | None:
        """Read fresh even when the session holds the row, so a lookup after lock_owner sees what
        the awaited request wrote.
        """
        result = await self.db.execute(
            select(User)
            .where(User.parent_user_id == owner_user_id, User.external_id == external_id)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def page(
        self,
        owner_user_id: str,
        *,
        external_id: str | None,
        budget_id: str | None,
        blocked: bool | None,
        skip: int,
        limit: int,
        created_before: datetime | None = None,
    ) -> list[User]:
        result = await self.db.execute(
            select(User)
            .where(
                *_live_end_users(owner_user_id, external_id=external_id, budget_id=budget_id, blocked=blocked),
                *([User.created_at < utc_bound(created_before)] if created_before is not None else []),
            )
            .order_by(User.created_at, User.user_id)
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def count_matching(
        self, owner_user_id: str, *, external_id: str | None, budget_id: str | None, blocked: bool | None
    ) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(User)
            .where(*_live_end_users(owner_user_id, external_id=external_id, budget_id=budget_id, blocked=blocked))
        )
        return int(result.scalar_one())

    async def count_by_budget(self, owner_user_id: str, budget_ids: list[str]) -> dict[str, tuple[int, int]]:
        if not budget_ids:
            return {}
        result = await self.db.execute(
            select(User.budget_id, func.count(), func.count().filter(User.blocked.is_(True)))
            .where(
                *_live_end_users(owner_user_id, external_id=None, budget_id=None, blocked=None),
                User.budget_id.in_(budget_ids),
            )
            .group_by(User.budget_id)
        )
        return {str(budget_id): (int(total), int(blocked)) for budget_id, total, blocked in result.all()}

    async def lock_owner(self, owner_user_id: str) -> None:
        """SQLite has no row locks, so this takes the one write lock with a write that matches no
        row, serializing every owner.
        """
        if dialect_name(self.db) == "postgresql":
            await self.db.execute(select(User.user_id).where(User.user_id == owner_user_id).with_for_update())
        else:
            await self.db.execute(delete(User).where(false()))

    async def has_live(self, owner_user_id: str) -> bool:
        result = await self.db.execute(
            select(User.user_id)
            .where(*_live_end_users(owner_user_id, external_id=None, budget_id=None, blocked=None))
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def count_live_on_budgets(
        self, owner_user_id: str, budget_ids: list[str] | None, *, with_unbudgeted: bool = False
    ) -> int:
        conditions = _live_end_users(owner_user_id, external_id=None, budget_id=None, blocked=None)
        if budget_ids is not None:
            on_budgets = User.budget_id.in_(budget_ids)
            conditions.append(or_(on_budgets, User.budget_id.is_(None)) if with_unbudgeted else on_budgets)
        result = await self.db.execute(select(func.count()).select_from(User).where(*conditions))
        return int(result.scalar_one())

    async def soft_delete(self, owner_user_id: str, user_ids: Collection[str], deleted_at: datetime) -> int:
        if not user_ids:
            return 0
        result = await self.db.execute(
            update(User)
            .where(
                User.user_id.in_(list(user_ids)),
                *_live_end_users(owner_user_id, external_id=None, budget_id=None, blocked=None),
            )
            .values(deleted_at=deleted_at)
            .execution_options(synchronize_session=False)
        )
        return int(getattr(result, "rowcount", 0) or 0)

    async def owns(self, owner_user_id: str, user_id: str) -> bool:
        result = await self.db.execute(
            select(func.count())
            .select_from(User)
            .where(
                User.user_id == user_id,
                *_live_end_users(owner_user_id, external_id=None, budget_id=None, blocked=None),
            )
        )
        return int(result.scalar_one()) > 0

    async def add(self, user: User) -> bool:
        """The insert runs in a SAVEPOINT, so losing the race rolls back this row alone."""
        try:
            async with self.db.begin_nested():
                self.db.add(user)
        except IntegrityError:
            return False
        return True


def _live_end_users(
    owner_user_id: str, *, external_id: str | None, budget_id: str | None, blocked: bool | None
) -> list[ColumnElement[bool]]:
    conditions = live_end_user_conditions(owner_user_id)
    if external_id is not None:
        conditions.append(User.external_id == external_id)
    if budget_id is not None:
        conditions.append(User.budget_id == budget_id)
    if blocked is not None:
        conditions.append(User.blocked == blocked)
    return conditions
