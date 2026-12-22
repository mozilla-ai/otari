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

# The owner a key falls back to when it is created without a user_id (the API's
# convenience path, and the first-run bootstrap key). One shared, visible,
# budgetable user rather than a throwaway per key, so nothing is untracked and the
# operator can cap all such keys with a single budget on this user.
DEFAULT_USER_ID = "default"


async def get_active_user(db: AsyncSession, user_id: str, *, for_update: bool = False) -> User | None:
    """Query for a non-deleted user by user_id."""

    stmt = select(User).where(User.user_id == user_id, User.deleted_at.is_(None))
    if for_update:
        stmt = stmt.with_for_update()
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _revive(user: User) -> User:
    """Clear a soft delete so the owner is usable again."""
    if user.deleted_at is not None:
        user.deleted_at = None
    return user


async def get_or_create_default_user(db: AsyncSession) -> User:
    """Return the shared ``default`` user, creating (or reviving) it if needed.

    The caller still owns the final commit. The insert goes through a SAVEPOINT so
    that losing a race to a concurrent creator rolls back only this row, not
    whatever the caller has already staged: ``user_id`` is the primary key, so
    without this the loser's commit would raise and surface as a 500 for a request
    that should simply have reused the row the winner just created.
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
    """Stage the user an organization's service key is owned by, and return it.

    A user of the key's own, so its end users are reachable from no other key or organization. It starts with the
    creator's model and tool access, so the key grants nothing its creator lacks. The caller owns the commit.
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
    """Create a missing request-plane owner without restoring a revoked one.

    Tenancy identities bill through a ``users`` row keyed on their UUID rendered as a string.
    Existing rows, including their deletion marker, spend and budget, are left untouched.
    The returned row may be soft-deleted and must not be presented as a usable key owner.

    The caller owns the commit. A SAVEPOINT confines a concurrent insert conflict to this row;
    the winner is adopted without reviving it.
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
    """Create or restore a request-plane owner, preserving its spend and budget.

    For provisioning that intentionally restores spending access. Membership provisioning uses
    :func:`ensure_attribution_user` instead, so it cannot undo an operator's revocation.
    """
    return await _revive(await ensure_attribution_user(db, user_id=user_id, alias=alias))


async def is_attribution_user_revoked(db: AsyncSession, user_id: str) -> bool:
    """Whether the request-plane owner a tenancy identity bills through exists and is soft-deleted.

    That is the operator's revocation of the identity's spend, which
    :func:`get_or_create_attribution_user` would undo by reviving the row, so a
    member's own key surface asks this first and refuses.
    """
    deleted_at = (await db.execute(select(User.deleted_at).where(User.user_id == user_id))).scalar_one_or_none()
    return deleted_at is not None


async def live_attribution_user_ids(db: AsyncSession, user_ids: Sequence[str]) -> set[str]:
    """Return which of ``user_ids`` name a usable request-plane owner.

    One query for the whole roster rather than a lookup per member. A row that is
    absent or soft-deleted is left out, so the caller reports ``None`` rather than
    an id that ``POST /v1/keys`` would reject.
    """
    if not user_ids:
        return set()
    rows = await db.execute(select(User.user_id).where(User.user_id.in_(list(user_ids)), User.deleted_at.is_(None)))
    return set(rows.scalars().all())


async def lock_live_users(db: AsyncSession | UnitOfWork, user_ids: Sequence[str]) -> set[str]:
    """Lock the request-plane rows of ``user_ids`` until the caller commits, and return which are not deleted.

    What serializes a user's deletion against anything granting that user access: each takes this lock first, so
    whichever commits second sees the other's write. Rows are locked in id order, so two callers cannot deadlock.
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
    """Mint a request-plane row for each of ``user_ids`` that has none, and return the ids whose row is live.

    For a member who has neither a key nor a Playground request yet, so something can name them before they
    first act. Unlike :func:`get_or_create_attribution_user`, nothing here revives a row: an insert that finds one
    already there, including one created and deleted by another transaction since, leaves it as it is, because
    deleting a user is an operator's revocation.

    Nothing existing is locked here, and rows are inserted in id order, the order :func:`lock_live_users` takes:
    a caller that then locks its users takes every lock in one order, so two such callers cannot deadlock. What
    is returned is a plain read; a caller that relies on it until commit locks the rows itself.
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
    """The request-plane rows behind these ids, by id.

    One query for the page rather than the whole ``users`` table: the roster read
    every identity on the deployment to put a spend figure beside a handful of
    members (otari#1381). Soft-deleted rows are left out, matching
    :func:`live_attribution_user_ids`, so a member whose row is gone reports no
    spend rather than a stale one.
    """

    if not user_ids:
        return {}
    rows = (await db.execute(select(User).where(User.user_id.in_(list(user_ids)), User.deleted_at.is_(None)))).scalars()
    return {row.user_id: row for row in rows}


def _keyed_in(organization_id: uuid.UUID | None) -> ColumnElement[bool]:
    """Whether this user owns an API key in ``organization_id``, or in any."""
    condition = select(APIKey.user_id).where(APIKey.user_id == User.user_id)
    if organization_id is not None:
        condition = condition.join(Workspace, col(Workspace.id) == APIKey.workspace_id).where(
            col(Workspace.organization_id) == organization_id
        )
    return condition.exists()


def _end_user_in(organization_id: uuid.UUID) -> ColumnElement[bool]:
    """Whether this user is an end user of a service key's owner holding a key in ``organization_id``.

    What puts an end user in scope before its first request settles, when it has
    no usage of its own yet. Only a service key names end users, so only its
    owner's key is membership: the shared ``default`` owner holds a plain key in
    every organization that minted one, and those put no end user anywhere.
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
    """Whether this user has usage in ``organization_id``, or in any.

    Separate from :func:`_keyed_in` because a key can be revoked: an owner whose
    keys are all gone still has the spend the budgets page is there to show, and
    dropping them would hide a ledger rather than a credential.
    """
    condition = select(UsageLog.user_id).where(UsageLog.user_id == User.user_id)
    if organization_id is not None:
        condition = condition.join(Workspace, col(Workspace.id) == UsageLog.workspace_id).where(
            col(Workspace.organization_id) == organization_id
        )
    return condition.exists()


def _on_roster_of(organization_id: uuid.UUID | None) -> ColumnElement[bool]:
    """Whether this user is the attribution row of a member of ``organization_id``.

    ``organization_member`` keys on the UUID identity while ``users`` keys on a
    string, and the attribution row is that UUID rendered as one (see
    :func:`get_or_create_attribution_user`), so the join is a cast rather than a
    foreign key. This is what puts a member who has not minted a key yet in
    their own organization's scope.
    """
    # SQLite stores a UUID column as CHAR(32) hex while ``users.user_id`` holds the
    # hyphenated string form, so the two only compare equal once the hyphens are
    # dropped from both sides. Comparing the raw text matched on PostgreSQL alone.
    stored = func.replace(cast(col(OrganizationMember.user_id), String), "-", "")
    condition = select(col(OrganizationMember.id)).where(
        stored == func.replace(User.user_id, "-", ""),
    )
    if organization_id is not None:
        condition = condition.where(col(OrganizationMember.organization_id) == organization_id)
    return condition.exists()


def in_organization(organization_id: uuid.UUID) -> ColumnElement[bool]:
    """Restrict a ``users`` query to the spend identities one organization can name.

    ``users`` is deployment-global and carries no organization of its own, which
    on a deployment serving mutually-untrusting tenants made every operator read
    here a read of every tenant's people (otari-ai#2108). The column that would
    make this a lookup is otari-ai#1727's to add, and membership is many-to-many
    besides: one identity's attribution row serves every organization that
    person belongs to, so a single column could not hold the answer anyway.

    So the scope is derived from the joins that do exist, any of which puts a
    user in reach: a key, usage, a roster row, or, for a service key's end user,
    a service key of its owner.

    A user reached by none of them, in any organization at all, is shared rather
    than hidden. That is the shared ``default`` owner by construction, and a user
    an operator has just created and not yet keyed, and hiding those would take a
    freshly created user out of the page that assigns it a budget. The first key
    written for one binds it, because the key is itself a join. An end user is
    never shared: it belongs to its owner's organization from the start.
    """
    return or_(
        _keyed_in(organization_id),
        _spent_in(organization_id),
        _on_roster_of(organization_id),
        _end_user_in(organization_id),
        and_(User.parent_user_id.is_(None), ~_keyed_in(None), ~_spent_in(None), ~_on_roster_of(None)),
    )


async def owned_by_organization(db: AsyncSession, user_id: str, organization_id: uuid.UUID) -> bool:
    """Whether ``organization_id`` may name ``user_id`` as an owner.

    The write-side half of :func:`in_organization`: scoping the read alone stops
    a picker offering another organization's people without stopping a client
    naming one.
    """
    found = await db.execute(select(User.user_id).where(User.user_id == user_id, in_organization(organization_id)))
    return found.scalar_one_or_none() is not None


@dataclass(frozen=True)
class UserFilter:
    """Narrows a ``users`` listing; a field left ``None`` does not filter."""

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
    """One page of the live users ``organization_id`` can name, in ``user_id`` order."""
    result = await db.execute(
        select(User).where(*_listed(organization_id, filters)).order_by(User.user_id).offset(skip).limit(limit)
    )
    return result.scalars().all()


async def count_users(db: AsyncSession, organization_id: uuid.UUID, filters: UserFilter) -> int:
    """How many users :func:`page_users` would page through."""
    total = await db.scalar(select(func.count()).select_from(User).where(*_listed(organization_id, filters)))
    return int(total or 0)


@dataclass(frozen=True)
class BudgetUse:
    """The budget a user is on and the user's use of it on every axis, with when its window ends."""

    budget_id: str
    spend: Decimal
    reserved: Decimal
    current_tokens: int
    reserved_tokens: int
    current_requests: int
    reserved_requests: int
    next_budget_reset_at: datetime | None


class AccessLists(NamedTuple):
    """A user's or a key's ``allowed_models`` and ``allowed_tools``."""

    models: list[str] | None
    tools: list[str] | None


class UserAccessRepository(BaseRepository[User, Never, Never]):
    """Read users' model and search tool access lists and display names, and erase users."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, User)

    async def ensure_app_key_owner(self, user_id: str, alias: str) -> bool:
        """Provision without revival and hold the owner through key issuance.

        Deletion locks the same row before sweeping its keys. A competing creator
        may win the insert, so read and lock its current state after the savepoint.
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
        """Lock ``user_id``'s row and its end users' rows, and return the ids of those that exist."""
        statement = (
            select(User.user_id)
            .where(or_(User.user_id == user_id, User.parent_user_id == user_id))
            .order_by(User.user_id)
            .with_for_update()
        )
        return list((await self.db.execute(statement)).scalars().all())

    async def add_tombstone(self) -> str:
        """Stage a new deleted user with no name, for rows kept after the users they belonged to are gone."""
        tombstone = User(user_id=str(uuid.uuid4()), alias=None, deleted_at=datetime.now(UTC))
        self.db.add(tombstone)
        await self.db.flush()
        return tombstone.user_id

    async def remove_all(self, user_ids: Collection[str]) -> None:
        """Stage the deletion of these users, which takes their keys and the other rows that cascade with them."""
        if not user_ids:
            return
        await self.db.execute(delete(User).where(User.user_id.in_(list(user_ids))))

    async def access_lists(self, user_id: str) -> AccessLists | None:
        """A user's access lists, or ``None`` when there is no such user."""
        row = (
            await self.db.execute(select(User.allowed_models, User.allowed_tools).where(User.user_id == user_id))
        ).one_or_none()
        return None if row is None else AccessLists(*row)

    async def live_access_lists(self) -> dict[str, AccessLists]:
        """Every live user's access lists, by user id."""
        rows = (
            await self.db.execute(
                select(User.user_id, User.allowed_models, User.allowed_tools).where(User.deleted_at.is_(None))
            )
        ).all()
        return {user_id: AccessLists(models, tools) for user_id, models, tools in rows}

    async def budget_use(self, user_id: str) -> BudgetUse | None:
        """The budget a live user is on and the user's use of it, or None when it is on none."""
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
        """Each of these users that has a row, deleted or not, to its alias."""
        if not user_ids:
            return {}
        rows = (await self.db.execute(select(User.user_id, User.alias).where(User.user_id.in_(sorted(user_ids))))).all()
        return {user_id: alias for user_id, alias in rows}


def live_end_user_conditions(owner_user_id: str) -> list[ColumnElement[bool]]:
    """The predicate that keeps ``owner_user_id``'s live end users: named by an external id and not deleted."""
    return [
        User.parent_user_id == owner_user_id,
        User.external_id.is_not(None),
        User.deleted_at.is_(None),
    ]


def live_end_user_ids_of(owner_user_id: str) -> Select[str]:
    """A select of the ids of ``owner_user_id``'s live end users, for a statement that filters on them."""
    return select(User.user_id).where(*live_end_user_conditions(owner_user_id))
