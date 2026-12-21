import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import OrganizationDomain, OrganizationDomainCreate, OrganizationDomainUpdate
from gateway.repositories.base_repository import BaseRepository


class OrganizationDomainRepository(
    BaseRepository[OrganizationDomain, OrganizationDomainCreate, OrganizationDomainUpdate]
):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, OrganizationDomain)

    async def get_verified_by_domain(self, domain: str) -> OrganizationDomain | None:
        """At most one proven claim can match, per the partial unique index; unproven claims are
        excluded since any number of organizations may hold one.
        """
        result = await self.db.execute(
            select(OrganizationDomain).where(
                col(OrganizationDomain.domain) == domain,
                col(OrganizationDomain.verified_at).is_not(None),
            )
        )
        return result.scalars().first()

    async def get_by_domain_and_organization(
        self,
        domain: str,
        organization_id: uuid.UUID,
    ) -> OrganizationDomain | None:
        result = await self.db.execute(
            select(OrganizationDomain).where(
                col(OrganizationDomain.domain) == domain,
                col(OrganizationDomain.organization_id) == organization_id,
            )
        )
        return result.scalars().first()

    async def count_for_organization(self, organization_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(OrganizationDomain)
            .where(col(OrganizationDomain.organization_id) == organization_id)
        )
        return int(result.scalar_one())

    async def get_by_id_and_organization(
        self,
        organization_domain_id: uuid.UUID,
        organization_id: uuid.UUID,
    ) -> OrganizationDomain | None:
        """Both halves are in the query, so another organization's claim is indistinguishable from
        one that does not exist.
        """
        result = await self.db.execute(
            select(OrganizationDomain).where(
                col(OrganizationDomain.id) == organization_domain_id,
                col(OrganizationDomain.organization_id) == organization_id,
            )
        )
        return result.scalars().first()

    async def list_by_organization(self, organization_id: uuid.UUID) -> list[OrganizationDomain]:
        result = await self.db.execute(
            select(OrganizationDomain)
            .where(col(OrganizationDomain.organization_id) == organization_id)
            .order_by(col(OrganizationDomain.created_at), col(OrganizationDomain.id))
        )
        return list(result.scalars().all())

    async def create_domain(
        self,
        *,
        organization_id: uuid.UUID,
        domain: str,
        default_role: str,
        enabled: bool,
        verification_token: str,
    ) -> OrganizationDomain:
        row = OrganizationDomain(
            organization_id=organization_id,
            domain=domain,
            default_role=default_role,
            enabled=enabled,
            verification_token=verification_token,
        )
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def update_domain(self, row: OrganizationDomain, update_data: dict[str, Any]) -> OrganizationDomain:
        row.sqlmodel_update(update_data)
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def mark_verified(self, row: OrganizationDomain, *, verified_at: datetime) -> OrganizationDomain:
        row.verified_at = verified_at
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def clear_verification(self, row: OrganizationDomain) -> OrganizationDomain:
        row.verified_at = None
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def delete_domain(self, row: OrganizationDomain) -> None:
        await self.db.delete(row)
        await self.db.flush()


__all__ = ["OrganizationDomainRepository"]
