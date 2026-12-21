"""The workspace comes off the key, never a header, or anyone could bill another workspace; the
default is resolved per call, not memoized.
"""

import uuid
from contextvars import ContextVar

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Organization, Workspace
from gateway.repositories.providers import OrganizationProviderFilterRepository, StoredProviderFilter
from gateway.services.tenancy.provisioning_service import (
    DEFAULT_ORGANIZATION_NAME,
    DEFAULT_ORGANIZATION_SLUG,
    DEFAULT_WORKSPACE_NAME,
)

# A worker's background snapshot may predate an administrator's last save. Bind
# the committed policy to this admission so parallel requests cannot replace it.
request_provider_policy: ContextVar[tuple[uuid.UUID, StoredProviderFilter | None] | None] = ContextVar(
    "request_provider_policy", default=None
)


async def load_request_provider_filter(db: AsyncSession, organization_id: uuid.UUID | None) -> None:
    request_provider_policy.set(None)
    if organization_id is not None:
        current = await OrganizationProviderFilterRepository(db).current(organization_id)
        request_provider_policy.set((organization_id, current))


# A key belongs to one workspace and never moves, so this cannot go stale; a deleted key's entry is
# inert.
_key_workspace: dict[str, uuid.UUID] = {}

# A workspace never moves between organizations; an endpoint that moved one would have to clear this
# or pricing would serve old rates.
_workspace_organization: dict[uuid.UUID, uuid.UUID] = {}


def reset_key_workspace_cache() -> None:
    """Called between tests, whose shared database is emptied, so the caches cannot hand the next
    test ids that no longer exist.
    """
    _key_workspace.clear()
    _workspace_organization.clear()


async def lookup_default_workspace_id(db: AsyncSession) -> uuid.UUID | None:
    """Read-only so cache refreshers on a timer in every worker never create a workspace and race
    three replicas.
    """
    resolved = (
        await db.execute(
            select(col(Workspace.id))
            .join(Organization, col(Organization.id) == col(Workspace.organization_id))
            .where(col(Organization.slug) == DEFAULT_ORGANIZATION_SLUG, col(Workspace.name) == DEFAULT_WORKSPACE_NAME)
        )
    ).scalar_one_or_none()
    if resolved is not None:
        return resolved
    # Falls back to the oldest workspace if the default was renamed; the id breaks a created_at tie
    # so every process picks the same one.
    return (
        await db.execute(select(col(Workspace.id)).order_by(col(Workspace.created_at), col(Workspace.id)).limit(1))
    ).scalar_one_or_none()


async def organization_default_workspace_id(db: AsyncSession, organization_id: uuid.UUID) -> uuid.UUID | None:
    """None is reachable only for an organization with no workspace, which provisioning and
    delete_workspace prevent; the caller reports it.
    """
    resolved = (
        await db.execute(
            select(col(Workspace.id)).where(
                col(Workspace.organization_id) == organization_id,
                col(Workspace.name) == DEFAULT_WORKSPACE_NAME,
            )
        )
    ).scalar_one_or_none()
    if resolved is not None:
        return resolved
    return (
        await db.execute(
            select(col(Workspace.id))
            .where(col(Workspace.organization_id) == organization_id)
            .order_by(col(Workspace.created_at), col(Workspace.id))
            .limit(1)
        )
    ).scalar_one_or_none()


async def default_workspace_id(db: AsyncSession) -> uuid.UUID:
    resolved = await lookup_default_workspace_id(db)
    if resolved is None:
        return await _create_default_workspace(db)

    return resolved


async def _create_default_workspace(db: AsyncSession) -> uuid.UUID:
    """Same slug and name as the migration and provisioning_service, so whichever runs first wins
    and the others adopt it: one default, never two.
    """
    organization = (
        (await db.execute(select(Organization).where(col(Organization.slug) == DEFAULT_ORGANIZATION_SLUG)))
        .scalars()
        .first()
    )
    if organization is None:
        organization = Organization(name=DEFAULT_ORGANIZATION_NAME, slug=DEFAULT_ORGANIZATION_SLUG)
        db.add(organization)
        await db.flush()

    workspace = Workspace(name=DEFAULT_WORKSPACE_NAME, organization_id=organization.id)
    db.add(workspace)
    await db.flush()
    return workspace.id


async def workspace_for_key_id(db: AsyncSession, api_key_id: str | None) -> uuid.UUID:
    """An id resolving to nothing (a key deleted mid-flight) lands in the default workspace, because
    refusing to record usage would lose the spend.
    """
    if api_key_id is None:
        return await default_workspace_id(db)

    cached = _key_workspace.get(api_key_id)
    if cached is not None:
        return cached

    resolved = (await db.execute(select(APIKey.workspace_id).where(APIKey.id == api_key_id))).scalar_one_or_none()
    if resolved is None:
        return await default_workspace_id(db)

    _key_workspace[api_key_id] = resolved
    return resolved


async def resolve_workspace_id(db: AsyncSession, api_key: APIKey | None) -> uuid.UUID:
    if api_key is not None:
        return api_key.workspace_id
    return await default_workspace_id(db)


def cached_workspace_organization(workspace_id: uuid.UUID) -> uuid.UUID | None:
    return _workspace_organization.get(workspace_id)


async def organization_for_workspace_id(db: AsyncSession, workspace_id: uuid.UUID) -> uuid.UUID | None:
    """Memoized because a workspace's organization is immutable here; None, not an exception, so a
    missing workspace still prices against the deployment row.
    """
    cached = _workspace_organization.get(workspace_id)
    if cached is not None:
        return cached

    resolved = (
        await db.execute(select(col(Workspace.organization_id)).where(col(Workspace.id) == workspace_id))
    ).scalar_one_or_none()
    if resolved is None:
        return None

    _workspace_organization[workspace_id] = resolved
    return resolved


async def organization_for_key_id(db: AsyncSession, api_key_id: str | None) -> uuid.UUID | None:
    """Never read from a header: the organization decides what a request costs, so it comes off the
    key, as the workspace does.
    """
    workspace_id = await workspace_for_key_id(db, api_key_id)
    return await organization_for_workspace_id(db, workspace_id)


__all__ = [
    "load_request_provider_filter",
    "request_provider_policy",
    "default_workspace_id",
    "lookup_default_workspace_id",
    "organization_for_key_id",
    "organization_for_workspace_id",
    "reset_key_workspace_cache",
    "resolve_workspace_id",
    "workspace_for_key_id",
]
