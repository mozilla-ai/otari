import uuid
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.models.tenancy import (
    Invitation,
    InvitationCreate,
    InvitationUpdate,
    Organization,
    OrganizationMember,
)
from gateway.repositories.base_repository import BaseRepository


class InvitationRepository(BaseRepository[Invitation, InvitationCreate, InvitationUpdate]):
    def __init__(self, db: AsyncSession):
        super().__init__(db, Invitation)

    async def get_by_token_hash(self, token_hash: str) -> Invitation | None:
        result = await self.db.execute(select(Invitation).where(col(Invitation.token_hash) == token_hash))
        return result.scalars().first()

    async def get_pending_by_organization_members(
        self,
        organization_member_ids: Iterable[uuid.UUID],
    ) -> list[Invitation]:
        ids = list(organization_member_ids)
        if not ids:
            return []
        result = await self.db.execute(
            select(Invitation).where(
                col(Invitation.organization_member_id).in_(ids),
                col(Invitation.status) == "pending",
            )
        )
        return list(result.scalars().all())

    async def get_current_by_organization_members(
        self,
        organization_member_ids: Iterable[uuid.UUID],
    ) -> dict[uuid.UUID, Invitation]:
        ids = list(organization_member_ids)
        if not ids:
            return {}
        ranked = (
            select(
                col(Invitation.id).label("id"),
                func.row_number()
                .over(
                    partition_by=col(Invitation.organization_member_id),
                    order_by=(col(Invitation.created_at).desc(), col(Invitation.id).desc()),
                )
                .label("rank"),
            )
            .where(
                col(Invitation.organization_member_id).in_(ids),
                col(Invitation.status).in_(("pending", "expired")),
            )
            .subquery()
        )
        result = await self.db.execute(
            select(Invitation).join(ranked, col(Invitation.id) == ranked.c.id).where(ranked.c.rank == 1)
        )
        return {invitation.organization_member_id: invitation for invitation in result.scalars().all()}

    async def get_live_pending_for_user_with_context(
        self,
        user_id: uuid.UUID,
        *,
        now: datetime,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[list[tuple[Invitation, OrganizationMember, Organization]], int]:
        """Filtered on expires_at, not status alone, because expiry is lazy: an unopened link stays
        pending past its deadline.
        """
        conditions = [
            col(OrganizationMember.user_id) == user_id,
            col(OrganizationMember.status) == "invited",
            col(Invitation.status) == "pending",
            col(Invitation.expires_at) >= now,
        ]

        # Counting over a narrower join set lets a row be counted and not returned, ending
        # fetchAllPaged's walk early on a short page.
        def joined[*Ts](statement: Select[*Ts]) -> Select[*Ts]:
            return statement.join(
                OrganizationMember,
                col(Invitation.organization_member_id) == col(OrganizationMember.id),
            ).join(Organization, col(Invitation.organization_id) == col(Organization.id))

        count_result = await self.db.execute(joined(select(func.count()).select_from(Invitation)).where(*conditions))
        count = count_result.scalar_one()

        result = await self.db.execute(
            joined(select(Invitation, OrganizationMember, Organization))
            .where(*conditions)
            .order_by(col(Invitation.created_at), col(Invitation.id))
            .offset(skip)
            .limit(limit)
        )
        return [(invitation, membership, organization) for invitation, membership, organization in result.all()], count

    async def lock_live_pending_for_user(self, user_id: uuid.UUID, *, now: datetime) -> bool:
        """The lock applies on PostgreSQL only, because SQLite has no row locks."""
        result = await self.db.execute(
            select(col(OrganizationMember.id))
            .join(Invitation, col(Invitation.organization_member_id) == col(OrganizationMember.id))
            .where(
                col(OrganizationMember.user_id) == user_id,
                col(OrganizationMember.status) == "invited",
                col(Invitation.status) == "pending",
                col(Invitation.expires_at) >= now,
            )
            .limit(1)
            .with_for_update(of=OrganizationMember)
        )
        return result.first() is not None

    async def create_invitation(
        self,
        *,
        organization_id: uuid.UUID,
        organization_member_id: uuid.UUID,
        email: str,
        invited_by_user_id: uuid.UUID | None,
        token_hash: str,
        workspace_assignments: list[dict[str, str]],
        expires_at: datetime,
    ) -> Invitation:
        invitation = Invitation(
            organization_id=organization_id,
            organization_member_id=organization_member_id,
            email=email,
            invited_by_user_id=invited_by_user_id,
            token_hash=token_hash,
            workspace_assignments=workspace_assignments,
            expires_at=expires_at,
        )
        self.db.add(invitation)
        await self.db.flush()
        await self.db.refresh(invitation)
        return invitation

    async def update_status(self, invitation: Invitation, update_data: dict[str, Any]) -> Invitation:
        invitation.sqlmodel_update(update_data)
        self.db.add(invitation)
        await self.db.flush()
        await self.db.refresh(invitation)
        return invitation


__all__ = ["InvitationRepository"]
