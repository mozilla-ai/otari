import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Never

from sqlalchemy import delete, literal, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.providers import (
    OrganizationProviderFilters,
    ProviderFilterLists,
    WorkspaceHostedProviderAccess,
    WorkspaceProviderFilters,
    WorkspaceProviderPolicy,
)
from gateway.repositories.base_repository import BaseRepository

FILTER_COLUMNS = ("allowed_providers", "blocked_providers", "allowed_vendors", "blocked_vendors")


@dataclass(frozen=True)
class StoredProviderFilter:
    """Names as stored, lowercased. ``None`` on an allow list allows every name."""

    allowed_providers: frozenset[str] | None
    blocked_providers: frozenset[str]
    allowed_vendors: frozenset[str] | None
    blocked_vendors: frozenset[str]

    @property
    def is_empty(self) -> bool:
        return (
            self.allowed_providers is None
            and not self.blocked_providers
            and self.allowed_vendors is None
            and not self.blocked_vendors
        )


@dataclass(frozen=True)
class WorkspacePolicyRequirements:
    zero_retention: frozenset[uuid.UUID]
    locations: dict[uuid.UUID, frozenset[str]]


def _names(stored: list[str] | None) -> frozenset[str] | None:
    return None if not stored else frozenset(name.lower() for name in stored)


class WorkspaceHostedAccessRepository(BaseRepository[WorkspaceHostedProviderAccess, Never, Never]):
    def __init__(self, db: UnitOfWork) -> None:
        super().__init__(db, WorkspaceHostedProviderAccess)

    async def list_for_workspace(self, workspace_id: uuid.UUID) -> Sequence[WorkspaceHostedProviderAccess]:
        result = await self.db.execute(
            select(WorkspaceHostedProviderAccess)
            .where(WorkspaceHostedProviderAccess.workspace_id == workspace_id)
            .order_by(WorkspaceHostedProviderAccess.provider)
        )
        return result.scalars().all()

    async def list_all(self) -> Sequence[WorkspaceHostedProviderAccess]:
        return (await self.db.execute(select(WorkspaceHostedProviderAccess))).scalars().all()

    async def put(
        self, workspace_id: uuid.UUID, provider: str, *, enabled: bool, models: list[str] | None
    ) -> WorkspaceHostedProviderAccess:
        """Two writers may both insert; the loser applies its values over the winner's in a
        SAVEPOINT, so losing rolls back that row alone.
        """
        row = await self._get(workspace_id, provider)
        if row is None:
            row = WorkspaceHostedProviderAccess(workspace_id=workspace_id, provider=provider)
            try:
                async with self.db.begin_nested():
                    self.db.add(row)
            except IntegrityError:
                row = await self._get(workspace_id, provider)
                if row is None:
                    raise  # not the race: nothing is there to have collided with
        row.enabled = enabled
        row.models = models
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def delete_for(self, workspace_id: uuid.UUID, provider: str) -> None:
        await self.db.execute(
            delete(WorkspaceHostedProviderAccess).where(
                WorkspaceHostedProviderAccess.workspace_id == workspace_id,
                WorkspaceHostedProviderAccess.provider == provider,
            )
        )
        await self.db.flush()

    async def _get(self, workspace_id: uuid.UUID, provider: str) -> WorkspaceHostedProviderAccess | None:
        result = await self.db.execute(
            select(WorkspaceHostedProviderAccess).where(
                WorkspaceHostedProviderAccess.workspace_id == workspace_id,
                WorkspaceHostedProviderAccess.provider == provider,
            )
        )
        return result.scalar_one_or_none()


class WorkspaceProviderPolicyRepository(BaseRepository[WorkspaceProviderPolicy, Never, Never]):
    def __init__(self, db: UnitOfWork) -> None:
        super().__init__(db, WorkspaceProviderPolicy)

    async def get_for(self, workspace_id: uuid.UUID) -> WorkspaceProviderPolicy | None:
        return await self.db.get(WorkspaceProviderPolicy, workspace_id)

    async def requirements(self) -> WorkspacePolicyRequirements:
        result = await self.db.execute(
            select(
                WorkspaceProviderPolicy.workspace_id,
                WorkspaceProviderPolicy.require_zero_data_retention,
                WorkspaceProviderPolicy.allowed_data_locations,
            ).where(
                WorkspaceProviderPolicy.require_zero_data_retention.is_(True)
                | WorkspaceProviderPolicy.allowed_data_locations.is_not(None)
            )
        )
        zero_retention: set[uuid.UUID] = set()
        locations: dict[uuid.UUID, frozenset[str]] = {}
        for workspace_id, requires_zero_retention, allowed in result.all():
            if requires_zero_retention:
                zero_retention.add(workspace_id)
            if allowed is not None:
                locations[workspace_id] = frozenset(allowed)
        return WorkspacePolicyRequirements(frozenset(zero_retention), locations)

    async def put(
        self,
        workspace_id: uuid.UUID,
        *,
        require_zero_data_retention: bool | None,
        allowed_data_locations: list[str] | None = None,
        set_locations: bool = False,
    ) -> WorkspaceProviderPolicy:
        """Two writers may both find no row; the primary key refuses the second, which applies its
        value over the winner's in a SAVEPOINT.
        """
        policy = await self.get_for(workspace_id)
        if policy is None:
            policy = WorkspaceProviderPolicy(workspace_id=workspace_id)
            try:
                async with self.db.begin_nested():
                    self.db.add(policy)
            except IntegrityError:
                policy = await self.get_for(workspace_id)
                if policy is None:
                    raise  # not the race: nothing is there to have collided with
        # Each requirement is written only when sent, also on a row a concurrent writer inserted, so
        # neither undoes the other's.
        if require_zero_data_retention is not None:
            policy.require_zero_data_retention = require_zero_data_retention
        if set_locations:
            policy.allowed_data_locations = allowed_data_locations
        await self.db.flush()
        await self.db.refresh(policy)
        return policy


def _stored_filter(row: ProviderFilterLists | None) -> StoredProviderFilter | None:
    """None where the row restricts nothing."""
    if row is None:
        return None
    stored = StoredProviderFilter(
        allowed_providers=_names(row.allowed_providers),
        blocked_providers=_names(row.blocked_providers) or frozenset(),
        allowed_vendors=_names(row.allowed_vendors),
        blocked_vendors=_names(row.blocked_vendors) or frozenset(),
    )
    return None if stored.is_empty else stored


type ProviderFilterDatabase = UnitOfWork | AsyncSession


class _ProviderFilterRepository[RowT: (OrganizationProviderFilters, WorkspaceProviderFilters)](
    BaseRepository[RowT, Never, Never]
):
    """The four lists of one owner, keyed by the owner's id."""

    _owner: str

    async def get_for(self, owner_id: uuid.UUID) -> RowT | None:
        return await self.db.get(self.model_class, owner_id, populate_existing=True)

    async def all_filters(self) -> dict[uuid.UUID, StoredProviderFilter]:
        rows = (await self.db.execute(select(self.model_class))).scalars().all()
        return {getattr(row, self._owner): stored for row in rows if (stored := _stored_filter(row)) is not None}

    async def put(self, owner_id: uuid.UUID, *, lists: dict[str, list[str] | None]) -> RowT:
        """Two writers may both find no row; the primary key refuses the second, which applies its
        value over the winner's in a SAVEPOINT.
        """
        filters = await self.get_for(owner_id)
        if filters is None:
            filters = self.model_class(**{self._owner: owner_id})
            try:
                async with self.db.begin_nested():
                    self.db.add(filters)
            except IntegrityError:
                filters = await self.get_for(owner_id)
                if filters is None:
                    raise  # not the race: nothing is there to have collided with
        for column, names in lists.items():
            setattr(filters, column, names)
        await self.db.flush()
        await self.db.refresh(filters)
        return filters


class OrganizationProviderFilterRepository(_ProviderFilterRepository[OrganizationProviderFilters]):
    _owner = "organization_id"

    def __init__(self, db: ProviderFilterDatabase) -> None:
        super().__init__(db, OrganizationProviderFilters)

    async def current(
        self, organization_id: uuid.UUID, workspace_id: uuid.UUID | None
    ) -> tuple[StoredProviderFilter | None, StoredProviderFilter | None]:
        """The organization's and the workspace's filters in one read, for admission."""
        if workspace_id is None:
            return _stored_filter(await self.get_for(organization_id)), None
        # Joined from a one-row anchor, so either row may be missing without losing the other.
        anchor = select(literal(1).label("anchor")).subquery()
        statement = (
            select(OrganizationProviderFilters, WorkspaceProviderFilters)
            .select_from(anchor)
            .outerjoin(OrganizationProviderFilters, OrganizationProviderFilters.organization_id == organization_id)
            .outerjoin(WorkspaceProviderFilters, WorkspaceProviderFilters.workspace_id == workspace_id)
            .execution_options(populate_existing=True)
        )
        row = (await self.db.execute(statement)).first()
        if row is None:
            return None, None
        return _stored_filter(row[0]), _stored_filter(row[1])


class WorkspaceProviderFilterRepository(_ProviderFilterRepository[WorkspaceProviderFilters]):
    _owner = "workspace_id"

    def __init__(self, db: ProviderFilterDatabase) -> None:
        super().__init__(db, WorkspaceProviderFilters)
