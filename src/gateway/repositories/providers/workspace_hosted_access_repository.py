import uuid
from collections.abc import Sequence
from typing import Never

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.providers import WorkspaceHostedProviderAccess, WorkspaceProviderPolicy
from gateway.repositories.base_repository import BaseRepository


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

    async def requirements(self) -> tuple[frozenset[uuid.UUID], dict[uuid.UUID, frozenset[str]]]:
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
        return frozenset(zero_retention), locations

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
