import uuid
from collections.abc import Collection, Iterable
from typing import Any, cast

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.addresses import stored_address
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.budgets import Budget, ScopedBudget
from gateway.models.tenancy import (
    MEMBERSHIP_GRANT_UNKNOWN,
    MembershipEndedReason,
    MembershipGrant,
    Organization,
    OrganizationMember,
    OrganizationMemberCreate,
    OrganizationMemberRole,
    OrganizationMemberUpdate,
    User,
    Workspace,
    WorkspaceMember,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.tenancy.user_repository import user_alphabetical_order, user_matches_search

# Removal suspends rather than deletes, so suspended is the status that grants nothing.
LISTABLE_STATUSES = ("active",)
ENDED_STATUSES = ("suspended",)


class OrganizationMemberRepository(
    BaseRepository[OrganizationMember, OrganizationMemberCreate, OrganizationMemberUpdate]
):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, OrganizationMember)

    async def get_by_organization_and_user(
        self,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> OrganizationMember | None:
        result = await self.db.execute(
            select(OrganizationMember).where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.user_id) == user_id,
            )
        )
        return result.scalars().first()

    async def get_active_by_organization_and_user(
        self,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> OrganizationMember | None:
        result = await self.db.execute(
            select(OrganizationMember).where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.user_id) == user_id,
                col(OrganizationMember.status) == "active",
            )
        )
        return result.scalars().first()

    async def lock_for_users(self, organization_id: uuid.UUID, user_ids: Collection[uuid.UUID]) -> None:
        """The rows are locked in one order, so two callers locking overlapping sets cannot deadlock
        (PostgreSQL only).
        """
        if not user_ids:
            return
        await self.db.execute(
            select(col(OrganizationMember.id))
            .where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.user_id).in_(list(user_ids)),
            )
            .order_by(col(OrganizationMember.id))
            .with_for_update()
        )

    async def active_role(
        self, organization_id: uuid.UUID, user_id: uuid.UUID, *, lock: bool = False
    ) -> OrganizationMemberRole | None:
        """A read rather than an in-hand instance, which may predate the write that changed its
        role.
        """
        statement = select(col(OrganizationMember.role)).where(
            col(OrganizationMember.organization_id) == organization_id,
            col(OrganizationMember.user_id) == user_id,
            col(OrganizationMember.status) == "active",
        )
        if lock:
            statement = statement.with_for_update()
        result = await self.db.execute(statement)
        role = result.scalar_one_or_none()
        return cast(OrganizationMemberRole, role) if role is not None else None

    async def active_user_ids(self, organization_id: uuid.UUID, user_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        """The subset of ``user_ids`` with a membership that is still active."""
        if not user_ids:
            return set()
        result = await self.db.execute(
            select(col(OrganizationMember.user_id)).where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.user_id).in_(list(user_ids)),
                col(OrganizationMember.status) == "active",
            )
        )
        return set(result.scalars().all())

    async def get_active_roles(
        self, organization_ids: Collection[uuid.UUID], user_ids: Collection[uuid.UUID]
    ) -> dict[tuple[uuid.UUID, uuid.UUID], str]:
        if not organization_ids or not user_ids:
            return {}
        result = await self.db.execute(
            select(
                col(OrganizationMember.organization_id), col(OrganizationMember.user_id), col(OrganizationMember.role)
            ).where(
                col(OrganizationMember.organization_id).in_(list(organization_ids)),
                col(OrganizationMember.user_id).in_(list(user_ids)),
                col(OrganizationMember.status) == "active",
            )
        )
        return {(organization_id, user_id): role for organization_id, user_id, role in result.tuples().all()}

    async def active_member_addresses(self, organization_id: uuid.UUID, emails: Collection[str]) -> set[str]:
        """Matched case-insensitively, and against a stored address stripped of stray edge
        whitespace.
        """
        normalized = {address for email in emails if (address := stored_address(email)) is not None}
        if not normalized:
            return set()
        result = await self.db.execute(
            select(func.lower(func.trim(col(User.email))))
            .select_from(OrganizationMember)
            .join(User, col(OrganizationMember.user_id) == col(User.id))
            .where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.status) == "active",
                func.lower(func.trim(col(User.email))).in_(normalized),
            )
        )
        return {address for address in result.scalars().all() if address is not None}

    async def get_by_id_and_organization(
        self,
        organization_member_id: uuid.UUID,
        organization_id: uuid.UUID,
        *,
        refresh: bool = False,
    ) -> OrganizationMember | None:
        """A foreign organization's member id resolves to nothing; refresh overwrites an already-
        loaded membership with the row read now.
        """
        result = await self.db.execute(
            select(OrganizationMember)
            .where(
                col(OrganizationMember.id) == organization_member_id,
                col(OrganizationMember.organization_id) == organization_id,
            )
            .execution_options(populate_existing=refresh)
        )
        return result.scalars().first()

    async def get_by_user(
        self, user_id: uuid.UUID, *, active_only: bool = False, refresh: bool = False
    ) -> list[OrganizationMember]:
        """refresh overwrites memberships this session already loaded with what is committed now,
        for a read under a lock.
        """
        statement = select(OrganizationMember).where(col(OrganizationMember.user_id) == user_id)
        if active_only:
            statement = statement.where(col(OrganizationMember.status) == "active")
        statement = statement.order_by(col(OrganizationMember.created_at))
        if refresh:
            statement = statement.execution_options(populate_existing=True)
        result = await self.db.execute(statement)
        return list(result.scalars().all())

    async def get_first_active_for_user(self, user_id: uuid.UUID, *, lock: bool = False) -> OrganizationMember | None:
        """The id breaks a created_at tie so a stale pointer is always repaired onto the same
        organization; the lock applies on PostgreSQL only.
        """
        statement = (
            select(OrganizationMember)
            .where(
                col(OrganizationMember.user_id) == user_id,
                col(OrganizationMember.status) == "active",
            )
            .order_by(col(OrganizationMember.created_at), col(OrganizationMember.id))
            .limit(1)
        )
        if lock:
            statement = statement.with_for_update()
        result = await self.db.execute(statement)
        return result.scalars().first()

    async def active_with_roles(
        self,
        organization_id: uuid.UUID,
        user_ids: Collection[uuid.UUID],
        roles: Collection[str],
        *,
        lock: bool = False,
    ) -> set[uuid.UUID]:
        """lock holds the memberships found until the transaction ends, so a removal or demotion
        waits (PostgreSQL only).
        """
        if not user_ids or not roles:
            return set()
        statement = select(col(OrganizationMember.user_id)).where(
            col(OrganizationMember.organization_id) == organization_id,
            col(OrganizationMember.user_id).in_(list(user_ids)),
            col(OrganizationMember.status) == "active",
            col(OrganizationMember.role).in_(list(roles)),
        )
        if lock:
            statement = statement.with_for_update()
        result = await self.db.execute(statement)
        return set(result.scalars().all())

    async def active_user_ids_with_roles(self, organization_id: uuid.UUID, roles: Collection[str]) -> list[uuid.UUID]:
        if not roles:
            return []
        result = await self.db.execute(
            select(col(OrganizationMember.user_id))
            .where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.status) == "active",
                col(OrganizationMember.role).in_(list(roles)),
            )
            .order_by(col(OrganizationMember.created_at), col(OrganizationMember.id))
        )
        return list(result.scalars().all())

    async def get_active_by_user_with_organizations(
        self, user_id: uuid.UUID
    ) -> list[tuple[OrganizationMember, Organization]]:
        result = await self.db.execute(
            select(OrganizationMember, Organization)
            .join(Organization, col(OrganizationMember.organization_id) == col(Organization.id))
            .where(
                col(OrganizationMember.user_id) == user_id,
                col(OrganizationMember.status) == "active",
            )
            .order_by(col(OrganizationMember.created_at), col(OrganizationMember.id))
        )
        return [(member, organization) for member, organization in result.all()]

    async def get_organization_id(self, organization_member_id: uuid.UUID) -> uuid.UUID | None:
        result = await self.db.execute(
            select(col(OrganizationMember.organization_id)).where(col(OrganizationMember.id) == organization_member_id)
        )
        return result.scalar_one_or_none()

    async def get_ids_by_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        result = await self.db.execute(
            select(col(OrganizationMember.id)).where(col(OrganizationMember.organization_id) == organization_id)
        )
        return list(result.scalars().all())

    async def create_membership(
        self,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        role: str,
        status: str = "active",
        granted_through: MembershipGrant = MEMBERSHIP_GRANT_UNKNOWN,
    ) -> OrganizationMember:
        """granted_through defaults to the value that claims nothing, so an omitting caller records
        no claim rather than a wrong one.
        """
        member = OrganizationMember(
            organization_id=organization_id,
            user_id=user_id,
            role=role,
            status=status,
            granted_through=granted_through,
        )
        self.db.add(member)
        await self.db.flush()
        await self.db.refresh(member)
        return member

    async def add_if_absent(
        self,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        role: str,
        granted_through: MembershipGrant = MEMBERSHIP_GRANT_UNKNOWN,
    ) -> tuple[OrganizationMember, bool]:
        """An existing membership is returned untouched, so granted_through never restates what
        granted a membership this call found.
        """
        try:
            async with self.db.begin_nested():
                created = await self.create_membership(
                    organization_id=organization_id,
                    user_id=user_id,
                    role=role,
                    granted_through=granted_through,
                )
                return created, True
        except IntegrityError:
            existing = await self.get_by_organization_and_user(organization_id, user_id)
            if existing is None:
                raise
            return existing, False

    async def update_membership(
        self,
        member: OrganizationMember,
        update_data: dict[str, Any],
    ) -> OrganizationMember:
        member.sqlmodel_update(update_data)
        self.db.add(member)
        await self.db.flush()
        await self.db.refresh(member)
        return member

    async def count_active(self, organization_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(OrganizationMember)
            .where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.status) == "active",
            )
        )
        return result.scalar_one()

    async def count_active_owners(self, organization_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(OrganizationMember)
            .where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.role) == "owner",
                col(OrganizationMember.status) == "active",
            )
        )
        return result.scalar_one()

    async def get_active_owner(self, organization_id: uuid.UUID) -> OrganizationMember | None:
        result = await self.db.execute(
            select(OrganizationMember)
            .where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.role) == "owner",
                col(OrganizationMember.status) == "active",
            )
            .order_by(col(OrganizationMember.created_at), col(OrganizationMember.id))
        )
        return result.scalars().first()

    async def get_by_organization_with_users(
        self,
        organization_id: uuid.UUID,
        *,
        skip: int = 0,
        limit: int = 100,
        search: str | None = None,
        ended: MembershipEndedReason | None = None,
    ) -> tuple[list[tuple[OrganizationMember, User]], int]:
        """A membership whose stored reason is outside MembershipEndedReason is in none of the
        views, so retiring a value hides every row holding it.
        """
        filters = [
            col(OrganizationMember.organization_id) == organization_id,
            col(OrganizationMember.status).in_(LISTABLE_STATUSES if ended is None else ENDED_STATUSES),
        ]
        if ended is not None:
            filters.append(col(OrganizationMember.ended_reason) == ended)
        if term := (search or "").strip():
            filters.append(user_matches_search(term))

        count_result = await self.db.execute(
            select(func.count())
            .select_from(OrganizationMember)
            .join(User, col(OrganizationMember.user_id) == col(User.id))
            .where(*filters)
        )
        count = count_result.scalar_one()

        result = await self.db.execute(
            select(OrganizationMember, User)
            .join(User, col(OrganizationMember.user_id) == col(User.id))
            .where(*filters)
            .order_by(user_alphabetical_order(), col(OrganizationMember.id))
            .offset(skip)
            .limit(limit)
        )
        return [(member, user) for member, user in result.all()], count

    async def get_active_by_organization_with_users(
        self, organization_id: uuid.UUID
    ) -> list[tuple[OrganizationMember, User]]:
        result = await self.db.execute(
            select(OrganizationMember, User)
            .join(User, col(OrganizationMember.user_id) == col(User.id))
            .where(
                col(OrganizationMember.organization_id) == organization_id,
                col(OrganizationMember.status) == "active",
            )
        )
        return [(member, user) for member, user in result.all()]

    async def get_by_users_with_organizations(
        self,
        user_ids: Iterable[uuid.UUID],
    ) -> dict[uuid.UUID, list[tuple[OrganizationMember, Organization]]]:
        """Every status: an operator looking at a stuck account must see a suspended membership,
        which the roster hides.
        """
        ids = list(user_ids)
        if not ids:
            return {}

        result = await self.db.execute(
            select(OrganizationMember, Organization)
            .join(Organization, col(OrganizationMember.organization_id) == col(Organization.id))
            .where(col(OrganizationMember.user_id).in_(ids))
            .order_by(col(OrganizationMember.created_at), col(OrganizationMember.id))
        )
        grouped: dict[uuid.UUID, list[tuple[OrganizationMember, Organization]]] = {}
        for membership, organization in result.all():
            grouped.setdefault(membership.user_id, []).append((membership, organization))
        return grouped

    async def get_by_user_with_organizations(
        self,
        user_id: uuid.UUID,
        *,
        status: str | None = None,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[list[tuple[OrganizationMember, Organization]], int]:
        """id breaks the created_at tie: a page whose order is not total can return one row twice
        and another never.
        """
        conditions = [col(OrganizationMember.user_id) == user_id]
        if status is not None:
            conditions.append(col(OrganizationMember.status) == status)

        count_result = await self.db.execute(select(func.count()).select_from(OrganizationMember).where(*conditions))
        count = count_result.scalar_one()

        result = await self.db.execute(
            select(OrganizationMember, Organization)
            .join(Organization, col(OrganizationMember.organization_id) == col(Organization.id))
            .where(*conditions)
            .order_by(col(OrganizationMember.created_at), col(OrganizationMember.id))
            .offset(skip)
            .limit(limit)
        )
        return [(member, organization) for member, organization in result.all()], count

    async def placements_for_users(
        self,
        organization_id: uuid.UUID,
        user_ids: Iterable[uuid.UUID],
    ) -> dict[uuid.UUID, list[tuple[WorkspaceMember, Workspace]]]:

        ids = list(user_ids)
        if not ids:
            return {}

        rows = (
            await self.db.execute(
                select(WorkspaceMember, Workspace)
                .join(Workspace, col(WorkspaceMember.workspace_id) == col(Workspace.id))
                .where(
                    col(Workspace.organization_id) == organization_id,
                    col(WorkspaceMember.user_id).in_(ids),
                    # A suspended membership is no longer in that workspace, so only active ones are
                    # listed.
                    col(WorkspaceMember.status) == "active",
                )
                .order_by(col(Workspace.name), col(Workspace.id))
            )
        ).all()

        placements: dict[uuid.UUID, list[tuple[WorkspaceMember, Workspace]]] = {}
        for membership, workspace in rows:
            placements.setdefault(membership.user_id, []).append((membership, workspace))
        return placements

    async def ceilings_for_memberships(
        self,
        membership_ids: Iterable[uuid.UUID],
    ) -> dict[str, tuple[ScopedBudget, Budget]]:
        """scoped_budgets.scope_id is text while a membership id is a UUID, so ids are matched as
        strings here rather than cast in SQL.
        """

        keys = [str(membership_id) for membership_id in membership_ids]
        if not keys:
            return {}

        rows = (
            await self.db.execute(
                select(ScopedBudget, Budget)
                .join(Budget, ScopedBudget.budget_id == Budget.budget_id)
                .where(
                    ScopedBudget.scope_type == "workspace_member",
                    ScopedBudget.scope_id.in_(keys),
                    ScopedBudget.provider_key_id.is_(None),
                )
            )
        ).all()
        return {ceiling.scope_id: (ceiling, budget) for ceiling, budget in rows}


__all__ = ["ENDED_STATUSES", "LISTABLE_STATUSES", "OrganizationMemberRepository"]
