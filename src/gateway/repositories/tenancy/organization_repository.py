"""Data access for organizations."""

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import Organization, OrganizationCreate, OrganizationUpdate
from gateway.repositories.base_repository import BaseRepository

DELETED_ORGANIZATION_NAME = "Deleted organization"


@dataclass(frozen=True, kw_only=True)
class SsoSettings:
    """An organization's single sign-on settings, as its row holds them."""

    required: bool
    break_glass_user_id: uuid.UUID | None


class OrganizationRepository(BaseRepository[Organization, OrganizationCreate, OrganizationUpdate]):
    """Repository for organization rows."""

    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, Organization)

    async def exists(self, organization_id: uuid.UUID) -> bool:
        """Whether this deployment holds ``organization_id``."""
        result = await self.db.execute(select(col(Organization.id)).where(col(Organization.id) == organization_id))
        return result.scalar_one_or_none() is not None

    async def get_by_slug(self, slug: str) -> Organization | None:
        """Return the organization with this slug, or None."""
        result = await self.db.execute(select(Organization).where(col(Organization.slug) == slug))
        return result.scalars().first()

    async def lock(self, organization_id: uuid.UUID) -> None:
        """Take a row lock on the organization, serializing its invariant checks.

        Two of this slice's rules are "the organization keeps at least one of
        these": one active owner, and one workspace. Both are read-then-write,
        and neither has a unique index to lose to, so the ``IntegrityError``
        guards elsewhere in this slice cannot catch them: two transactions each
        counting two owners, then demoting a different one, both commit and
        leave none. Serializing on the parent row is what makes the count the
        writer acts on still true when it writes.

        ``FOR UPDATE`` is a no-op on SQLite, which has no row locks. That engine
        admits one writer at a time for the whole database, so the same pair of
        transactions serializes there anyway; PostgreSQL is where the lock is
        load-bearing.
        """
        await self.db.execute(
            select(col(Organization.id)).where(col(Organization.id) == organization_id).with_for_update()
        )

    async def anonymize(self, organization_id: uuid.UUID) -> None:
        """Stage replacing the organization's name and slug, which a signup derives from its founder's."""
        await self.db.execute(
            update(Organization)
            .where(col(Organization.id) == organization_id)
            .values(name=DELETED_ORGANIZATION_NAME, slug=f"deleted-{organization_id.hex}")
            .execution_options(synchronize_session=False)
        )

    async def lock_settings(self, organization_id: uuid.UUID) -> None:
        """Serialize a read-then-write of this organization's own settings against another.

        ``FOR NO KEY UPDATE`` rather than the ``FOR UPDATE`` that :meth:`lock` takes. Both modes
        hold off a second writer taking either, which is what makes two settings decisions
        serialize. Unlike ``FOR UPDATE``, this one does not block a concurrent insert of a row
        that references this organization: a foreign key takes ``FOR KEY SHARE`` on the parent,
        which ``FOR UPDATE`` conflicts with and this does not.

        ``FOR NO KEY UPDATE`` is a no-op on SQLite, as ``FOR UPDATE`` is, for the reason
        :meth:`lock` gives.
        """
        await self.db.execute(
            select(col(Organization.id)).where(col(Organization.id) == organization_id).with_for_update(key_share=True)
        )

    async def sso_settings(self, organization_id: uuid.UUID) -> SsoSettings | None:
        """This organization's single sign-on settings as the row holds them, or None where no row does.

        Read for the same reason :meth:`is_sso_enforced` is, and in one statement because the
        break-glass exception is part of the same decision.
        """
        row = (
            await self.db.execute(
                select(col(Organization.sso_required), col(Organization.sso_break_glass_user_id)).where(
                    col(Organization.id) == organization_id
                )
            )
        ).one_or_none()
        return None if row is None else SsoSettings(required=bool(row[0]), break_glass_user_id=row[1])

    async def is_sso_enforced(self, organization_id: uuid.UUID) -> bool:
        """Whether this organization requires sign-in through its own connection, read from the row.

        A read rather than an attribute of an instance already in hand, because a caller deciding a
        write inside a transaction resolved the organization before opening it, and the attribute
        holds whatever was true then.
        """
        result = await self.db.execute(
            select(col(Organization.sso_required)).where(col(Organization.id) == organization_id)
        )
        return bool(result.scalar_one_or_none())

    async def private_inference_enabled(self, organization_id: uuid.UUID) -> bool | None:
        """The organization's private inference choice, read from the row: ``None`` when it has made none."""
        result = await self.db.execute(
            select(col(Organization.private_inference_enabled)).where(col(Organization.id) == organization_id)
        )
        return result.scalar_one_or_none()

    async def create_organization(
        self,
        *,
        name: str,
        slug: str,
        created_by_user_id: uuid.UUID | None,
    ) -> Organization:
        """Stage a new organization."""
        organization = Organization(name=name, slug=slug, created_by_user_id=created_by_user_id)
        self.db.add(organization)
        await self.db.flush()
        await self.db.refresh(organization)
        return organization

    async def get_residency_floor(self, organization_id: uuid.UUID | None) -> str | None:
        """The organization's residency floor, or None (no floor).

        A single indexed read on the primary key. A missing organization
        reads as no floor rather than raising: the request path must not
        fail on tenancy data when the answer it needs is "unconstrained".
        """
        if organization_id is None:
            return None
        result = await self.db.execute(
            select(col(Organization.residency_floor)).where(col(Organization.id) == organization_id)
        )
        floor: str | None = result.scalars().first()
        return floor

    async def update_organization(
        self,
        organization: Organization,
        update_data: dict[str, Any],
    ) -> Organization:
        """Stage an update from a plain mapping of columns."""
        organization.sqlmodel_update(update_data)
        self.db.add(organization)
        await self.db.flush()
        await self.db.refresh(organization)
        return organization


__all__ = ["OrganizationRepository"]
