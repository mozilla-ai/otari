"""Data access for the reconciled control plane's identities."""

import uuid
from collections.abc import Collection
from datetime import datetime
from typing import Any, cast

from sqlalchemy import CursorResult, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import set_committed_value
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import col

from gateway.core.sql import LIKE_ESCAPE, contains_pattern, dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import User, UserBase, UserCreate
from gateway.repositories.base_repository import BaseRepository


def user_alphabetical_order() -> ColumnElement[str]:
    """Case-insensitive sort key for queries joined to ``User``.

    Sorts by full name, falling back to the email address for identities
    without one (or with a whitespace-only one), so a member roster reads
    top-to-bottom the way a directory would. A local identity has neither, and
    sorts last.

    ``nulls_last()`` is what makes that last sentence true on both engines:
    PostgreSQL puts NULLs last in an ascending sort and SQLite puts them first,
    so an email-less operator would otherwise head the roster on the engine the
    OSS base ships by default.
    """
    return func.lower(func.coalesce(func.nullif(func.trim(col(User.full_name)), ""), col(User.email))).nulls_last()


def user_matches_search(term: str) -> ColumnElement[bool]:
    """Match an identity whose name or email contains ``term``, case-insensitively."""
    pattern = contains_pattern(term)
    return or_(
        func.lower(col(User.full_name)).like(pattern, escape=LIKE_ESCAPE),
        func.lower(col(User.email)).like(pattern, escape=LIKE_ESCAPE),
    )


class UserRepository(BaseRepository[User, UserCreate, UserBase]):
    """Repository for identity rows."""

    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, User)

    async def get_by_email(self, email: str) -> User | None:
        """Return the identity with this email address, or None.

        Matched case-insensitively. The unique index is not, and rows written
        outside this service (a convergence backfill, an operator's own SQL) can
        carry any casing, so an exact match would answer "no identity holds this
        address" for one that does and mint a second identity for it.
        An address is the handle a claim flow matches on, so it has to resolve
        to one identity however it was typed.

        Ordered for the same reason ``get_active_owner`` is: the unique index is
        case-sensitive, so two rows differing only in case can both exist, and an
        unordered ``first()`` could answer with a different one on two reads.
        """
        result = await self.db.execute(
            select(User)
            .where(func.lower(col(User.email)) == email.strip().lower())
            .order_by(col(User.created_at), col(User.id))
        )
        return result.scalars().first()

    async def create_local_identity(
        self,
        *,
        full_name: str | None,
        active_organization_id: uuid.UUID,
        email: str | None = None,
        is_active: bool = True,
        is_superuser: bool = False,
    ) -> User:
        """Stage a local identity, claimable later.

        An operator identity is an operator-defined label rather than a
        sign-in address, so the row is stored with no email by default; the
        nullable column tolerates that where a create schema requiring an address
        would not. Any gateway users a future convergence brings onto this table
        (otari-ai#1727) are the same shape. An identity an admin adds by address carries it from the start, as
        the handle the claim flow will match on, but it is unverified and grants
        nothing until that flow exists.

        ``is_active`` is a parameter rather than a constant because the M5
        in-place upgrade needs it: the reconciliation spec maps a soft-deleted
        gateway user onto a deactivated identity so its history stays
        resolvable, and the platform's own backfill passes
        ``is_active=row.deleted_at is None`` for exactly that. A helper that can
        only produce active rows cannot carry out that migration.

        ``default_organization_id`` is stamped with the same organization, and
        that is a **deliberate divergence**, not parity. The platform stamps it
        on its signup paths but not in its own ``create_local_identity``, so its
        re-parenting backfill leaves it NULL. Stamping is the safer default
        here: the hosted edition resolves an identity's offered-credit owner
        through that column and reads NULL as nobody, so an unstamped identity
        silently forfeits the anchor the column exists to hold, and nothing in
        this edition reads it to notice. The cost is that the two editions
        disagree on this column for identically-shaped rows, which belongs in
        the reconciliation ledger rather than being found during a cutover.
        """
        user = User(
            email=email,
            full_name=full_name,
            is_active=is_active,
            is_superuser=is_superuser,
            active_organization_id=active_organization_id,
            default_organization_id=active_organization_id,
        )
        self.db.add(user)
        await self.db.flush()
        await self.db.refresh(user)
        return user

    async def try_create(
        self,
        *,
        email: str | None,
        full_name: str | None,
        active_organization_id: uuid.UUID,
    ) -> User | None:
        """Stage an identity for this address, or return None if an identity already holds it.

        A taken address leaves the transaction usable.

        NOTE: A NULL address never conflicts in the unique index, so passing none always succeeds.
        """
        user = User(
            email=email.strip().lower() if email is not None else None,
            full_name=full_name,
            active_organization_id=active_organization_id,
            default_organization_id=active_organization_id,
        )
        dialect_insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        statement = (
            dialect_insert(User)
            .values(user.model_dump(exclude_none=True))
            .on_conflict_do_nothing(index_elements=[col(User.email)])
            .returning(col(User.id))
        )
        created_id = (await self.db.execute(statement)).scalar_one_or_none()
        if created_id is None:
            return None
        return await self.get(created_id)

    async def any_active_with_password(self) -> bool:
        """Whether some active identity on this deployment could sign in with a password.

        Asked by the bootstrap so the sign-in screen offers the email and
        password form to anyone who has one, not only once the *operator*
        identity does (otari-ai#2100). ``POST /api/v1/auth/session`` has always
        accepted a password from any identity; publishing the method off the
        operator alone is what left a member who signed up on an unclaimed
        deployment looking at a master-key box they hold no key for.

        Deactivated rows are excluded because ``authenticate`` refuses them, so
        a deployment whose only password-holder has been deactivated is one
        where the form could not work.

        A ``LIMIT 1`` existence check rather than a count: the answer is a
        boolean and the table is unbounded.
        """
        result = await self.db.execute(
            select(col(User.id))
            .where(col(User.hashed_password).is_not(None))
            .where(col(User.is_active).is_(True))
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def list_all(self, *, skip: int = 0, limit: int = 100, search: str | None = None) -> tuple[list[User], int]:
        """Return a page of every identity on the deployment, plus the total.

        Deployment-wide and therefore unfiltered by organization: this is what
        the operator administration surface reads, and an identity that belongs
        to no organization (a membership suspended everywhere) is exactly the
        kind the surface exists to find, so a join would hide it.

        Ordered by ``user_alphabetical_order()`` with ``id`` as the tiebreak, for
        the reason ``get_by_organization_with_users`` orders the roster that way:
        the sort key is not unique, and a page whose order is not total can
        return one row twice and another never.

        ``search`` narrows on the name and the email, and the count narrows with it.
        """
        filters = [user_matches_search(term)] if (term := (search or "").strip()) else []
        count_result = await self.db.execute(select(func.count()).select_from(User).where(*filters))
        count = count_result.scalar_one()

        result = await self.db.execute(
            select(User).where(*filters).order_by(user_alphabetical_order(), col(User.id)).offset(skip).limit(limit)
        )
        return list(result.scalars().all()), count

    async def list_with_email_at(
        self, domains: Collection[str], *, include_subdomains: bool
    ) -> list[tuple[uuid.UUID, str]]:
        """Return ``(id, email)`` for every identity whose address is at one of ``domains``, or under one where
        ``include_subdomains``.

        Matched case-insensitively, as ``get_by_email`` is. ``domains`` are plain host names, so they hold no
        ``LIKE`` wildcard to escape.
        """
        email = func.lower(col(User.email))
        conditions = [email.like(f"%@{domain.lower()}") for domain in domains]
        if include_subdomains:
            conditions.extend(email.like(f"%@%.{domain.lower()}") for domain in domains)
        if not conditions:
            return []
        result = await self.db.execute(select(col(User.id), col(User.email)).where(or_(*conditions)))
        return [(user_id, email) for user_id, email in result.tuples().all() if email is not None]

    async def get_by_verification_token_hash(self, token_hash: str) -> User | None:
        """Return the identity a hashed email-verification token names, or None.

        Exact match: the hash is the key `gateway.core.tokens.hash_token`
        produces, and it either matches the one live row that column holds or it
        does not, the same way an invitation resolves by ``token_hash``.
        """
        result = await self.db.execute(select(User).where(col(User.email_verification_token_hash) == token_hash))
        return result.scalars().first()

    async def get_by_reset_token_hash(self, token_hash: str, *, populate_existing: bool = False) -> User | None:
        """Return the identity a hashed password-reset token names, or None.

        ``populate_existing`` replaces what this session already loaded of the row with what is
        committed, which a read under the row's lock needs to see another caller's write.
        """
        result = await self.db.execute(
            select(User)
            .where(col(User.password_reset_token_hash) == token_hash)
            .execution_options(populate_existing=populate_existing)
        )
        return result.scalars().first()

    async def lock_for_a_first_password(self, user_id: uuid.UUID) -> bool:
        """Take the row for a first password, and say whether a password may be its way in.

        False where the account names a provider, because an account has one kind of credential,
        and false where it already holds a password, which a concurrent write may have left there
        after the caller read the row.

        The rule is a condition on a write rather than a check before one, which is the reason
        ``claim_first_password`` gives for deciding in its own ``UPDATE``: a check followed by a
        plain write lets a concurrent provider sign-in land between the two. A write the caller
        makes after this one is in the same transaction, so it is covered by what this took.

        NOTE: A false answer does not say which condition refused it. A caller that reports a
        reason must re-read the row to find out which.
        """
        taken = cast(
            "CursorResult[Any]",
            await self.db.execute(
                update(User)
                .where(
                    col(User.id) == user_id,
                    col(User.oauth_provider).is_(None),
                    col(User.hashed_password).is_(None),
                )
                .values(id=User.id)
                .execution_options(synchronize_session=False)
            ),
        )
        return bool(taken.rowcount)

    async def lock(self, user_id: uuid.UUID) -> None:
        """Take a row lock on the identity, held to the end of the transaction.

        Same shape as ``OrganizationRepository.lock``. A read-then-write on this
        row belongs to whichever caller holds the lock: without it two callers
        can each read the row live and each write, and the later write lands on
        a decision the earlier one has already changed. Taking the lock and then
        reading the row again is what makes the second caller through it see the
        first caller's write. A token-hash column has no unique index to lose
        to, and a credential column has none either, so nothing else decides.

        PostgreSQL only. ``FOR NO KEY UPDATE`` is a no-op on SQLite, which has
        no row locks, and its driver opens no transaction for a bare ``SELECT``,
        so both callers read the live row before either writes and both writes
        land. A deployment that needs this guarantee runs PostgreSQL.
        """
        # Identity IDs never change. NO KEY UPDATE still serializes status and
        # token writes while allowing foreign keys to reference this identity.
        await self.db.execute(select(col(User.id)).where(col(User.id) == user_id).with_for_update(key_share=True))

    async def record_sign_in(self, user_id: uuid.UUID, *, at: datetime) -> None:
        """Stage ``at`` as the identity's last sign-in, unless a later one is already recorded."""
        await self.db.execute(
            update(User)
            .where(col(User.id) == user_id)
            .where(or_(col(User.last_sign_in_at).is_(None), col(User.last_sign_in_at) < at))
            .values(last_sign_in_at=at)
        )

    def act_in(self, user: User, organization_id: uuid.UUID | None) -> None:
        """Make this loaded identity act in ``organization_id`` for the rest of the request, writing nothing.

        For an access token bound to the organization it was created in, whatever the dashboard
        has since switched to. Set as the loaded value rather than a change, so no flush stores it.
        """
        set_committed_value(user, "active_organization_id", organization_id)

    async def get_fresh(self, user_id: uuid.UUID) -> User | None:
        """Return the identity read from its row, past this session's earlier copy, or None."""
        result = await self.db.execute(
            select(User).where(col(User.id) == user_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def get_locked(self, user_id: uuid.UUID) -> User | None:
        """Return the identity read fresh under a row lock, or None.

        NOTE: The lock applies on PostgreSQL only, because SQLite has no row locks.
        """
        result = await self.db.execute(
            select(User)
            .where(col(User.id) == user_id)
            .with_for_update(key_share=True)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    def stage(self, identity: User) -> None:
        """Stage the identity's changes for the caller's transaction to write."""
        self.db.add(identity)

    async def claim_first_password(
        self,
        user_id: uuid.UUID,
        *,
        hashed_password: str,
        require_unverified: bool,
        values: dict[str, str | datetime | None],
    ) -> bool:
        """Set a first password only while the identity still has none; say whether this call did.

        The one write every first-credential path goes through (signup, and an
        invitation accepted with a password), because each of them checks
        "no password yet" before it hashes one, and a check followed by a
        plain write lets a slower caller overwrite a faster one's password.
        The condition in the ``UPDATE`` is what decides instead: on PostgreSQL
        the second writer waits on the first's row lock and then matches no
        row, and on SQLite writes are serialized outright.

        A provider the account names is its one way in, so the condition says so outright rather
        than leaving it to ``require_unverified``, which excludes such an account only because a
        provider sign-in leaves a verified address behind.

        Staged, not committed, and not synchronized into the session: a caller
        that won commits, and one that lost rolls back.
        """
        statement = update(User).where(
            col(User.id) == user_id,
            col(User.hashed_password).is_(None),
            col(User.oauth_provider).is_(None),
            col(User.is_active).is_(True),
        )
        if require_unverified:
            statement = statement.where(col(User.email_verified_at).is_(None))
        result = cast(
            "CursorResult[Any]",
            await self.db.execute(
                statement.values(hashed_password=hashed_password, **values).execution_options(synchronize_session=False)
            ),
        )
        return bool(result.rowcount)

    async def set_full_name_if_unset(self, identity: User, name: str) -> bool:
        """Name the identity only while it still has no name and no credentials; say whether this call did.

        The caller checks for an empty name before it awaits the rule that decides
        whether this organization may claim the identity, and a signup on the same
        address can commit a name during that wait: it locks the identity, not the
        organization the caller holds. A staged attribute write would then flush that
        name away, so the condition in the ``UPDATE`` decides instead.

        The credential conditions repeat `_invitee_is_claimable`: an identity that gained
        a way in meanwhile belongs to whoever set it, so a name written here would be
        theirs to record, not this caller's.

        Staged, not committed, and not synchronized into the session. A caller that won
        has the value recorded on the loaded copy, so no later flush writes a stale one;
        one that lost leaves the row and the copy alone.
        """
        result = cast(
            "CursorResult[Any]",
            await self.db.execute(
                update(User)
                .where(
                    col(User.id) == identity.id,
                    or_(col(User.full_name).is_(None), col(User.full_name) == ""),
                    col(User.is_active).is_(True),
                    col(User.hashed_password).is_(None),
                    col(User.email_verified_at).is_(None),
                )
                .values(full_name=name)
                .execution_options(synchronize_session=False)
            ),
        )
        if result.rowcount:
            set_committed_value(identity, "full_name", name)
        return bool(result.rowcount)

    async def reload(self, identity: User) -> User:
        """Read the identity's columns again, for a caller whose conditional write bypassed the session.

        NOTE: ``identity`` is refreshed in place and returned, so a caller holding it reads the new columns.
        """
        await self.db.refresh(identity)
        return identity

    async def set_home_organization(self, user: User, organization_id: uuid.UUID) -> User:
        """Stage an organization the identity now owns as both its default and its active one."""
        user.default_organization_id = organization_id
        return await self.set_active_organization(user, organization_id)

    async def set_active_organization(self, user: User, organization_id: uuid.UUID | None) -> User:
        """Stage a change of the identity's active organization, or ``None`` for no organization."""
        user.active_organization_id = organization_id
        self.db.add(user)
        await self.db.flush()
        await self.db.refresh(user)
        return user

    async def get_ids_by_active_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        """Return the ID of every identity whose active organization is this one, member or not."""
        result = await self.db.execute(select(col(User.id)).where(col(User.active_organization_id) == organization_id))
        return list(result.scalars().all())

    async def get_by_ids(self, user_ids: Collection[uuid.UUID]) -> list[User]:
        """Return the identities these IDs name, in one query."""
        if not user_ids:
            return []
        result = await self.db.execute(select(User).where(col(User.id).in_(list(user_ids))))
        return list(result.scalars().all())

    async def email_of(self, user_id: uuid.UUID) -> str | None:
        """Return the address of the identity with this ID, or None when it has none or does not exist."""
        result = await self.db.execute(select(col(User.email)).where(col(User.id) == user_id))
        return result.scalar_one_or_none()

    async def get_active_ids(self, user_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        """Return which of these identities exist and are active, in one query."""
        if not user_ids:
            return set()
        result = await self.db.execute(
            select(col(User.id)).where(col(User.id).in_(list(user_ids)), col(User.is_active).is_(True))
        )
        return set(result.scalars().all())

    async def move_active_organization(
        self, user_ids: Collection[uuid.UUID], organization_id: uuid.UUID | None
    ) -> None:
        """Stage ``organization_id`` as the active organization of each of these identities."""
        if not user_ids:
            return
        await self.db.execute(
            update(User).where(col(User.id).in_(user_ids)).values(active_organization_id=organization_id)
        )


__all__ = ["UserRepository", "user_alphabetical_order"]
