import uuid
from collections.abc import Collection
from datetime import datetime
from typing import Any, cast

from sqlalchemy import CursorResult, delete, false, func, or_, select, update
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
    """nulls_last() because PostgreSQL puts NULLs last in ascending sorts and SQLite first, so an
    email-less operator would head the roster on SQLite.
    """
    return func.lower(func.coalesce(func.nullif(func.trim(col(User.full_name)), ""), col(User.email))).nulls_last()


def user_matches_search(term: str) -> ColumnElement[bool]:
    pattern = contains_pattern(term)
    return or_(
        func.lower(col(User.full_name)).like(pattern, escape=LIKE_ESCAPE),
        func.lower(col(User.email)).like(pattern, escape=LIKE_ESCAPE),
    )


class UserRepository(BaseRepository[User, UserCreate, UserBase]):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, User)

    async def get_by_email(self, email: str) -> User | None:
        """Matched case-insensitively because the unique index is not and rows written outside this
        service can carry any casing; checks both the IDNA2008 stored form and raw lower-cased
        spelling so pre-existing Unicode rows remain discoverable, preferring a raw match over an
        IDNA fallback when both spellings coexist. Ordered so first() is stable.
        """
        from gateway.core.addresses import normalized_address

        raw = email.strip().lower()
        normalized = normalized_address(email)
        candidates = (raw,) if normalized is None or normalized == raw else (raw, normalized)
        result = await self.db.execute(
            select(User)
            .where(func.lower(col(User.email)).in_(candidates))
            .order_by(col(User.created_at), col(User.id))
        )
        rows = list(result.scalars().all())
        exact_raw = next((r for r in rows if (r.email or "").strip().lower() == raw), None)
        if exact_raw is not None:
            return exact_raw
        if normalized is not None:
            local, _, domain = normalized.partition("@")
            # SQLite's lower() is ASCII-only, so a legacy mixed-case Unicode domain
            # (e.g. user@MÜNCHEN.de) won't match in_(); prefilter on the ASCII local part.
            if (not raw.isascii() or "xn--" in domain) and local.isascii():
                escaped_local = local
                for character in (LIKE_ESCAPE, "%", "_"):
                    escaped_local = escaped_local.replace(character, LIKE_ESCAPE + character)
                # Only legacy non-ASCII spellings can be missing from the initial query.
                address = col(User.email)
                non_ascii: ColumnElement[bool]
                if dialect_name(self.db) == "postgresql":
                    non_ascii = func.octet_length(address) > func.length(address)
                else:
                    non_ascii = address.bool_op("GLOB")("*[^ -~]*")
                fallback = await self.db.execute(
                    select(col(User.id), address)
                    .where(func.lower(address).like(f"{escaped_local}@%", escape=LIKE_ESCAPE), non_ascii)
                    .order_by(col(User.created_at), col(User.id))
                )
                matched_id = None
                for user_id, spelling in fallback:
                    if spelling is None:
                        continue
                    if spelling.strip().lower() == raw:
                        return await self.db.get(User, user_id)
                    if not rows and matched_id is None and normalized_address(spelling) == normalized:
                        matched_id = user_id
                if matched_id is not None:
                    return await self.db.get(User, matched_id)
        return rows[0] if rows else None

    async def create_local_identity(
        self,
        *,
        full_name: str | None,
        active_organization_id: uuid.UUID,
        email: str | None = None,
        is_active: bool = True,
        is_superuser: bool = False,
    ) -> User:
        """default_organization_id is stamped deliberately, unlike the platform's
        create_local_identity: the hosted edition reads NULL as no credit owner.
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
        """A NULL address never conflicts in the unique index, so passing none always succeeds."""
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
        result = await self.db.execute(
            select(col(User.id))
            .where(col(User.hashed_password).is_not(None))
            .where(col(User.is_active).is_(True))
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def list_all(self, *, skip: int = 0, limit: int = 100, search: str | None = None) -> tuple[list[User], int]:
        """Unfiltered by organization, so an identity with no membership anywhere still appears."""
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
        """Matched case-insensitively; domains are plain host names, so they hold no LIKE wildcard
        to escape.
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
        result = await self.db.execute(select(User).where(col(User.email_verification_token_hash) == token_hash))
        return result.scalars().first()

    async def get_by_reset_token_hash(self, token_hash: str, *, populate_existing: bool = False) -> User | None:
        """populate_existing replaces the session's loaded copy with what is committed, so a read
        under the row's lock sees another caller's write.
        """
        result = await self.db.execute(
            select(User)
            .where(col(User.password_reset_token_hash) == token_hash)
            .execution_options(populate_existing=populate_existing)
        )
        return result.scalars().first()

    async def lock_for_a_first_password(self, user_id: uuid.UUID) -> bool:
        """A false answer does not say which condition refused it; a caller that reports a reason
        must re-read the row.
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
        """FOR NO KEY UPDATE, because an identity's ID never changes and inserts that reference it
        must still be admitted.
        """
        if dialect_name(self.db) == "postgresql":
            await self.db.execute(select(col(User.id)).where(col(User.id) == user_id).with_for_update(key_share=True))
        else:
            await self.db.execute(delete(User).where(false()))

    async def record_sign_in(self, user_id: uuid.UUID, *, at: datetime) -> None:
        await self.db.execute(
            update(User)
            .where(col(User.id) == user_id)
            .where(or_(col(User.last_sign_in_at).is_(None), col(User.last_sign_in_at) < at))
            .values(last_sign_in_at=at)
        )

    async def write_ip_consent(
        self, user_id: uuid.UUID, *, at: datetime | None, ip: str | None, country: str | None
    ) -> None:
        """Stage the identity's IP consent: when it was given, and the address and country it came from.

        All three columns in one statement, None for each to withdraw it. Writing only what a loaded
        row sees as changed would keep a stale value, such as an address a concurrent withdrawal
        erased. A copy of the row loaded in this session takes the new values.
        """
        await self.db.execute(
            update(User)
            .where(col(User.id) == user_id)
            .values(ip_consented_at=at, consent_ip=ip, consent_country=country)
        )

    def act_in(self, user: User, organization_id: uuid.UUID | None) -> None:
        """Set as the loaded value rather than a change, so no flush stores it."""
        set_committed_value(user, "active_organization_id", organization_id)

    async def get_fresh(self, user_id: uuid.UUID) -> User | None:
        result = await self.db.execute(
            select(User).where(col(User.id) == user_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def get_locked(self, user_id: uuid.UUID) -> User | None:
        """The lock applies on PostgreSQL only, because SQLite has no row locks."""
        result = await self.db.execute(
            select(User)
            .where(col(User.id) == user_id)
            .with_for_update(key_share=True)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    def stage(self, identity: User) -> None:
        self.db.add(identity)

    async def claim_first_password(
        self,
        user_id: uuid.UUID,
        *,
        hashed_password: str,
        require_unverified: bool,
        values: dict[str, str | datetime | None],
    ) -> bool:
        """The condition in the UPDATE decides: on PostgreSQL the second writer waits on the row
        lock then matches no row, and on SQLite writes serialize.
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
        """A signup can commit a name while the caller awaits, so the condition in the UPDATE
        decides; a staged write would flush that name away.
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
        await self.db.refresh(identity)
        return identity

    async def set_home_organization(self, user: User, organization_id: uuid.UUID) -> User:
        user.default_organization_id = organization_id
        return await self.set_active_organization(user, organization_id)

    async def set_active_organization(self, user: User, organization_id: uuid.UUID | None) -> User:
        user.active_organization_id = organization_id
        self.db.add(user)
        await self.db.flush()
        await self.db.refresh(user)
        return user

    async def get_ids_by_active_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        result = await self.db.execute(select(col(User.id)).where(col(User.active_organization_id) == organization_id))
        return list(result.scalars().all())

    async def get_by_ids(self, user_ids: Collection[uuid.UUID]) -> list[User]:
        if not user_ids:
            return []
        result = await self.db.execute(select(User).where(col(User.id).in_(list(user_ids))))
        return list(result.scalars().all())

    async def email_of(self, user_id: uuid.UUID) -> str | None:
        result = await self.db.execute(select(col(User.email)).where(col(User.id) == user_id))
        return result.scalar_one_or_none()

    async def get_active_ids(self, user_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        if not user_ids:
            return set()
        result = await self.db.execute(
            select(col(User.id)).where(col(User.id).in_(list(user_ids)), col(User.is_active).is_(True))
        )
        return set(result.scalars().all())

    async def move_active_organization(
        self, user_ids: Collection[uuid.UUID], organization_id: uuid.UUID | None
    ) -> None:
        if not user_ids:
            return
        await self.db.execute(
            update(User).where(col(User.id).in_(user_ids)).values(active_organization_id=organization_id)
        )


__all__ = ["UserRepository", "user_alphabetical_order"]
