import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import NamedTuple, Never

from sqlalchemy import String, and_, cast, delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork, session_for
from gateway.models.api_keys import SERVICE_KEY_OWNER_ID_PREFIX, APIKey
from gateway.models.tenancy import OrganizationMember, Workspace
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.repositories.base_repository import BaseRepository

# The owner a key falls back to without a user_id: one shared, budgetable user so the operator can
# cap all such keys with a single budget.
DEFAULT_USER_ID = "default"
_ALIASES_BATCH = 1000


async def get_active_user(db: AsyncSession, user_id: str, *, for_update: bool = False) -> User | None:

    stmt = select(User).where(User.user_id == user_id, User.deleted_at.is_(None))
    if for_update:
        stmt = stmt.with_for_update()
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _revive(user: User) -> User:
    if user.deleted_at is not None:
        user.deleted_at = None
    return user


async def get_or_create_default_user(db: AsyncSession) -> User:
    """The insert goes through a SAVEPOINT so losing a race rolls back only this row; user_id is the
    primary key, so the loser would otherwise 500.
    """
    existing = (await db.execute(select(User).where(User.user_id == DEFAULT_USER_ID))).scalar_one_or_none()
    if existing is not None:
        return await _revive(existing)

    user = User(user_id=DEFAULT_USER_ID, alias="Default")
    try:
        async with db.begin_nested():
            db.add(user)
        return user
    except IntegrityError:
        # Someone else inserted it between our select and our flush; adopt theirs.
        winner = (await db.execute(select(User).where(User.user_id == DEFAULT_USER_ID))).scalar_one_or_none()
        if winner is None:
            raise
        return await _revive(winner)


def add_service_key_owner(db: AsyncSession, *, alias: str, creator: User) -> User:
    """It starts with the creator's model and tool access, so the key grants nothing its creator
    lacks.
    """
    owner = User(
        user_id=f"{SERVICE_KEY_OWNER_ID_PREFIX}{uuid.uuid4().hex}",
        alias=alias,
        allowed_models=creator.allowed_models,
        allowed_tools=creator.allowed_tools,
    )
    db.add(owner)
    return owner


async def ensure_attribution_user(db: AsyncSession, *, user_id: str, alias: str | None) -> User:
    """Existing rows are left untouched; the returned row may be soft-deleted and must not be
    presented as a usable owner.
    """
    existing = (await db.execute(select(User).where(User.user_id == user_id))).scalar_one_or_none()
    if existing is not None:
        return existing

    user = User(user_id=user_id, alias=alias)
    try:
        async with db.begin_nested():
            db.add(user)
        return user
    except IntegrityError:
        winner = (await db.execute(select(User).where(User.user_id == user_id))).scalar_one_or_none()
        if winner is None:
            raise
        return winner


async def get_or_create_attribution_user(db: AsyncSession, *, user_id: str, alias: str | None) -> User:
    """Membership provisioning uses ensure_attribution_user instead, so it cannot undo an operator's
    revocation.
    """
    return await _revive(await ensure_attribution_user(db, user_id=user_id, alias=alias))


async def is_attribution_user_revoked(db: AsyncSession, user_id: str) -> bool:
    """Revocation is the soft-deleted owner row, which get_or_create_attribution_user would undo by
    reviving it.
    """
    deleted_at = (await db.execute(select(User.deleted_at).where(User.user_id == user_id))).scalar_one_or_none()
    return deleted_at is not None


async def live_attribution_user_ids(db: AsyncSession, user_ids: Sequence[str]) -> set[str]:
    if not user_ids:
        return set()
    rows = await db.execute(select(User.user_id).where(User.user_id.in_(list(user_ids)), User.deleted_at.is_(None)))
    return set(rows.scalars().all())


async def lock_live_users(db: AsyncSession | UnitOfWork, user_ids: Sequence[str]) -> set[str]:
    """Each caller takes this lock first, so whichever of a user's deletion and an access grant
    commits second sees the other's write.
    """
    if not user_ids:
        return set()
    session = session_for(db) if isinstance(db, UnitOfWork) else db
    rows = await session.execute(
        select(User.user_id, User.deleted_at)
        .where(User.user_id.in_(list(user_ids)))
        .order_by(User.user_id)
        .with_for_update()
    )
    return {user_id for user_id, deleted in rows.tuples().all() if deleted is None}


async def provision_attribution_users(db: AsyncSession, user_ids: Sequence[str]) -> set[str]:
    """Nothing here revives a row, because deleting a user is an operator's revocation; rows insert
    in id order, the order lock_live_users takes.
    """
    if not user_ids:
        return set()
    existing = set((await db.execute(select(User.user_id).where(User.user_id.in_(list(user_ids))))).scalars().all())
    for user_id in sorted(set(user_ids) - existing):
        try:
            async with db.begin_nested():
                db.add(User(user_id=user_id, alias=None))
                await db.flush()
        except IntegrityError:
            continue
    return await live_attribution_user_ids(db, user_ids)


async def retime_budget_users(
    db: AsyncSession | UnitOfWork,
    budget_id: str,
    *,
    budget_started_at: datetime | None,
    next_budget_reset_at: datetime | None,
) -> None:
    """Set the reset schedule on the budget's users, leaving counters untouched.

    A user whose period has already ended is skipped: their reset is still due, and the next request
    applies it and puts them on the new cadence.
    """
    values: dict[str, datetime | None] = {"next_budget_reset_at": next_budget_reset_at}
    if budget_started_at is not None:
        values["budget_started_at"] = budget_started_at
    session = session_for(db) if isinstance(db, UnitOfWork) else db
    await session.execute(
        update(User)
        .where(
            User.budget_id == budget_id,
            or_(User.next_budget_reset_at.is_(None), User.next_budget_reset_at > datetime.now(UTC)),
        )
        .values(**values)
        .execution_options(synchronize_session=False)
    )


async def attribution_spend(db: AsyncSession, user_ids: Sequence[str]) -> dict[str, User]:

    if not user_ids:
        return {}
    rows = (await db.execute(select(User).where(User.user_id.in_(list(user_ids)), User.deleted_at.is_(None)))).scalars()
    return {row.user_id: row for row in rows}


def _keyed_in(organization_id: uuid.UUID | None) -> ColumnElement[bool]:
    condition = select(APIKey.user_id).where(APIKey.user_id == User.user_id)
    if organization_id is not None:
        condition = condition.join(Workspace, col(Workspace.id) == APIKey.workspace_id).where(
            col(Workspace.organization_id) == organization_id
        )
    return condition.exists()


def _end_user_in(organization_id: uuid.UUID) -> ColumnElement[bool]:
    """Only a service key names end users, so only its owner's key is membership: the shared default
    owner holds a plain key in every organization.
    """
    return (
        select(APIKey.user_id)
        .join(Workspace, col(Workspace.id) == APIKey.workspace_id)
        .where(
            APIKey.user_id == User.parent_user_id,
            col(APIKey.is_service_key).is_(True),
            col(Workspace.organization_id) == organization_id,
        )
        .exists()
    )


def _spent_in(organization_id: uuid.UUID | None) -> ColumnElement[bool]:
    """Separate from _keyed_in because a key can be revoked, and an owner whose keys are gone still
    has spend the budgets page must show.
    """
    condition = select(UsageLog.user_id).where(UsageLog.user_id == User.user_id)
    if organization_id is not None:
        condition = condition.join(Workspace, col(Workspace.id) == UsageLog.workspace_id).where(
            col(Workspace.organization_id) == organization_id
        )
    return condition.exists()


def _on_roster_of(organization_id: uuid.UUID | None) -> ColumnElement[bool]:
    """organization_member keys on the UUID identity while users keys on a string, so the join is a
    cast rather than a foreign key.
    """
    # SQLite stores a UUID column as CHAR(32) hex while users.user_id holds the hyphenated form, so
    # hyphens are dropped from both sides.
    stored = func.replace(cast(col(OrganizationMember.user_id), String), "-", "")
    condition = select(col(OrganizationMember.id)).where(
        stored == func.replace(User.user_id, "-", ""),
    )
    if organization_id is not None:
        condition = condition.where(col(OrganizationMember.organization_id) == organization_id)
    return condition.exists()


def in_organization(organization_id: uuid.UUID) -> ColumnElement[bool]:
    """users is deployment-global with no organization column, so scope is derived from joins; a
    user reached by none is shared, never hidden.
    """
    return or_(
        _keyed_in(organization_id),
        _spent_in(organization_id),
        _on_roster_of(organization_id),
        _end_user_in(organization_id),
        and_(User.parent_user_id.is_(None), ~_keyed_in(None), ~_spent_in(None), ~_on_roster_of(None)),
    )


async def owned_by_organization(db: AsyncSession, user_id: str, organization_id: uuid.UUID) -> bool:
    """The write-side half of in_organization: scoping the read alone stops a picker offering
    another organization's people but not a client naming one.
    """
    found = await db.execute(select(User.user_id).where(User.user_id == user_id, in_organization(organization_id)))
    return found.scalar_one_or_none() is not None


@dataclass(frozen=True)
class UserFilter:
    parent_user_id: str | None = None
    external_id: str | None = None
    blocked: bool | None = None


def _listed(organization_id: uuid.UUID, filters: UserFilter) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = [User.deleted_at.is_(None), in_organization(organization_id)]
    if filters.parent_user_id is not None:
        conditions.append(User.parent_user_id == filters.parent_user_id)
    if filters.external_id is not None:
        conditions.append(User.external_id == filters.external_id)
    if filters.blocked is not None:
        conditions.append(User.blocked.is_(filters.blocked))
    return conditions


async def page_users(
    db: AsyncSession, organization_id: uuid.UUID, filters: UserFilter, *, skip: int, limit: int
) -> Sequence[User]:
    result = await db.execute(
        select(User).where(*_listed(organization_id, filters)).order_by(User.user_id).offset(skip).limit(limit)
    )
    return result.scalars().all()


async def count_users(db: AsyncSession, organization_id: uuid.UUID, filters: UserFilter) -> int:
    total = await db.scalar(select(func.count()).select_from(User).where(*_listed(organization_id, filters)))
    return int(total or 0)


@dataclass(frozen=True)
class BudgetUse:
    budget_id: str
    spend: Decimal
    reserved: Decimal
    current_tokens: int
    reserved_tokens: int
    current_requests: int
    reserved_requests: int
    next_budget_reset_at: datetime | None


class AccessLists(NamedTuple):
    models: list[str] | None
    tools: list[str] | None


class UserAccessRepository(BaseRepository[User, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, User)

    async def is_live(self, user_id: str) -> bool:
        stmt = select(User.user_id).where(User.user_id == user_id, User.deleted_at.is_(None))
        return (await self.db.execute(stmt)).first() is not None

    async def ensure_app_key_owner(self, user_id: str, alias: str) -> bool:
        """Deletion locks the same row before sweeping its keys; a competing creator may win the
        insert, so read and lock the current state after the savepoint.
        """
        statement = (
            select(User).where(User.user_id == user_id).with_for_update().execution_options(populate_existing=True)
        )
        owner = (await self.db.execute(statement)).scalar_one_or_none()
        if owner is None:
            try:
                async with self.db.begin_nested():
                    self.db.add(User(user_id=user_id, alias=alias))
            except IntegrityError:
                pass
            owner = (await self.db.execute(statement)).scalar_one()
        return owner.deleted_at is None and not owner.blocked

    async def lock_with_end_users(self, user_id: str) -> list[str]:
        statement = (
            select(User.user_id)
            .where(or_(User.user_id == user_id, User.parent_user_id == user_id))
            .order_by(User.user_id)
            .with_for_update()
        )
        return list((await self.db.execute(statement)).scalars().all())

    async def add_tombstone(self) -> str:
        tombstone = User(user_id=str(uuid.uuid4()), alias=None, deleted_at=datetime.now(UTC))
        self.db.add(tombstone)
        await self.db.flush()
        return tombstone.user_id

    async def remove_all(self, user_ids: Collection[str]) -> None:
        if not user_ids:
            return
        await self.db.execute(delete(User).where(User.user_id.in_(list(user_ids))))

    async def access_lists(self, user_id: str) -> AccessLists | None:
        row = (
            await self.db.execute(select(User.allowed_models, User.allowed_tools).where(User.user_id == user_id))
        ).one_or_none()
        return None if row is None else AccessLists(*row)

    async def live_access_lists(self) -> dict[str, AccessLists]:
        rows = (
            await self.db.execute(
                select(User.user_id, User.allowed_models, User.allowed_tools).where(User.deleted_at.is_(None))
            )
        ).all()
        return {user_id: AccessLists(models, tools) for user_id, models, tools in rows}

    async def usable_access_lists(self, user_ids: Collection[str]) -> dict[str, AccessLists]:
        ids = sorted(user_ids)
        lists: dict[str, AccessLists] = {}
        for start in range(0, len(ids), _ALIASES_BATCH):
            rows = await self.db.execute(
                select(User.user_id, User.allowed_models, User.allowed_tools).where(
                    User.user_id.in_(ids[start : start + _ALIASES_BATCH]),
                    User.deleted_at.is_(None),
                    User.blocked.is_(False),
                )
            )
            lists.update({user_id: AccessLists(models, tools) for user_id, models, tools in rows.all()})
        return lists

    async def budget_use(self, user_id: str) -> BudgetUse | None:
        row = (
            await self.db.execute(
                select(
                    User.budget_id,
                    User.spend,
                    User.reserved,
                    User.current_tokens,
                    User.reserved_tokens,
                    User.current_requests,
                    User.reserved_requests,
                    User.next_budget_reset_at,
                ).where(User.user_id == user_id, User.deleted_at.is_(None), User.budget_id.is_not(None))
            )
        ).first()
        return None if row is None else BudgetUse(**row._asdict())

    async def aliases(self, user_ids: Collection[str]) -> dict[str, str | None]:
        if not user_ids:
            return {}
        ids = sorted(user_ids)
        aliases: dict[str, str | None] = {}
        for start in range(0, len(ids), _ALIASES_BATCH):
            rows = (
                await self.db.execute(
                    select(User.user_id, User.alias).where(User.user_id.in_(ids[start : start + _ALIASES_BATCH]))
                )
            ).all()
            aliases.update({user_id: alias for user_id, alias in rows})
        return aliases


def live_end_user_conditions(owner_user_id: str) -> list[ColumnElement[bool]]:
    return [
        User.parent_user_id == owner_user_id,
        User.external_id.is_not(None),
        User.deleted_at.is_(None),
    ]


def live_end_user_ids_of(owner_user_id: str) -> Select[str]:
    return select(User.user_id).where(*live_end_user_conditions(owner_user_id))
