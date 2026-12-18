import uuid
from typing import Annotated

from fastapi import Depends
from sqlalchemy import Select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps.identity import CurrentIdentity
from gateway.core.database import get_db
from gateway.repositories.tenancy import WorkspaceRepository, ids_in_organization
from gateway.services.tenancy import OrganizationService
from gateway.services.usage_and_telemetry import UsageScope


async def _caller_organization_id(
    db: Annotated[AsyncSession, Depends(get_db)],
    identity: CurrentIdentity,
) -> uuid.UUID:
    return (await OrganizationService(db, membership_listener=None).get_active_organization_for_user(identity)).id


CallerOrganization = Annotated[uuid.UUID, Depends(_caller_organization_id)]


async def _caller_workspace_ids(
    db: Annotated[AsyncSession, Depends(get_db)],
    organization_id: CallerOrganization,
) -> frozenset[uuid.UUID]:
    return frozenset(await WorkspaceRepository(db).get_ids_by_organization(organization_id))


CallerWorkspaces = Annotated[frozenset[uuid.UUID], Depends(_caller_workspace_ids)]


def _caller_workspace_query(organization_id: CallerOrganization) -> Select[uuid.UUID]:
    return ids_in_organization(organization_id)


CallerWorkspaceQuery = Annotated[Select[uuid.UUID], Depends(_caller_workspace_query)]


def _caller_usage_scope(workspaces: CallerWorkspaceQuery) -> UsageScope:
    return UsageScope(workspaces=workspaces)


CallerUsageScope = Annotated[UsageScope, Depends(_caller_usage_scope)]
