"""A suspended organization membership must fail the locked management recheck.

Suspension leaves the member's workspace rows active, so the recheck has to refuse an inactive
organization membership before it falls back to the workspace role.
"""

import uuid

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.services.tenancy.authorization import WorkspaceAccess
from gateway.services.tenancy.organization_service import OrganizationService

pytestmark = pytest.mark.asyncio


async def test_a_suspended_organization_member_cannot_pass_the_locked_management_recheck() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            organization = await OrganizationRepository(db).create_organization(
                name="Acme",
                slug=f"acme-{uuid.uuid4().hex[:8]}",
                created_by_user_id=None,
            )
            user = await UserRepository(db).create_local_identity(
                full_name="Ada",
                active_organization_id=organization.id,
            )
            await OrganizationMemberRepository(db).create_membership(
                organization_id=organization.id,
                user_id=user.id,
                role="admin",
                status="suspended",
            )
            workspace = await WorkspaceRepository(db).create_workspace(
                name="Main",
                organization_id=organization.id,
                created_by_user_id=None,
            )
            await WorkspaceMemberRepository(db).create(
                workspace_id=workspace.id,
                user_id=user.id,
                role="admin",
            )
            await db.commit()

            access = WorkspaceAccess(db, OrganizationService(db, membership_listener=None))

            with pytest.raises(NotAuthorizedError):
                await access.resolve_visible_workspace(user=user, workspace_id=workspace.id)

            with pytest.raises(NotAuthorizedError):
                await access.lock_and_recheck_management(
                    user_id=user.id,
                    workspace_id=workspace.id,
                    organization_id=organization.id,
                )
    finally:
        await engine.dispose()
