"""Saved guardrails must survive a cache reload and stay within the owning organization."""

from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

from gateway.api.deps import get_workspace_hosted_access_service
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.providers_exceptions import WorkspaceProviderFilterInvalidError
from gateway.models.tenancy import Organization, User, Workspace
from gateway.schemas.providers import OrganizationProviderFiltersRequest
from gateway.services.providers import (
    provider_filter_refusal,
    refresh_workspace_hosted_access_cache,
    reset_workspace_hosted_access_cache,
    workspace_provider_filter,
)


@pytest.mark.asyncio
async def test_filter_edits_survive_reload_and_never_restrict_another_organization() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            owner = Organization(name="Owner", slug="owner")
            other = Organization(name="Other", slug="other")
            team = Workspace(name="Team", organization_id=owner.id)
            outside = Workspace(name="Team", organization_id=other.id)
            team_id, outside_id = team.id, outside.id
            session.add_all([owner, other, team, outside])
            await session.commit()
            session.expunge_all()

            access = AsyncMock()
            access.require_organization_management_access.return_value = owner
            user = Mock(spec=User)
            uow = UnitOfWork(session)
            service = get_workspace_hosted_access_service(uow, access, Mock(), Mock())
            assert (await service.get_provider_filters(user=user)).allowed_providers is None
            await service.set_provider_filters(
                user=user, request=OrganizationProviderFiltersRequest(allowed_providers=[" Alpha ", "alpha"])
            )
            updated = await service.set_provider_filters(
                user=user, request=OrganizationProviderFiltersRequest(blocked_vendors=["Maker"])
            )
            assert updated.allowed_providers == ["alpha"]
            assert updated.blocked_vendors == ["maker"]

            with pytest.raises(WorkspaceProviderFilterInvalidError):
                await service.set_provider_filters(
                    user=user, request=OrganizationProviderFiltersRequest(blocked_providers=["ALPHA"])
                )

            reset_workspace_hosted_access_cache()
            await refresh_workspace_hosted_access_cache(uow)
            assert await service.get_provider_filters(user=user) == updated
            assert workspace_provider_filter(outside_id) is None
            denied = provider_filter_refusal(team_id, names=("beta",), implementation="openai", model=None)
            assert denied is not None
            assert (denied.kind, denied.side, denied.name) == ("provider", "allowed", "beta")
            assert provider_filter_refusal(team_id, names=("alpha",), implementation="openai", model=None) is None

            await service.set_provider_filters(
                user=user, request=OrganizationProviderFiltersRequest(allowed_providers=[], blocked_vendors=None)
            )
            assert workspace_provider_filter(team_id) is None
    finally:
        reset_workspace_hosted_access_cache()
        await engine.dispose()
