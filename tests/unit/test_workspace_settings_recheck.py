"""A workspace admin demoted or suspended while a settings write waits on the workspace lock must be refused."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, col

import gateway.models  # noqa: F401 - registers every table on the metadata
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.models.tenancy import OrganizationMember, User, Workspace, WorkspaceMember
from gateway.models.tools import WorkspaceMcpServer, WorkspaceMcpServerOverride
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.services.tenancy.workspace_mcp_server_service import (
    WorkspaceMcpServerService,
    WorkspaceMcpServerSettingsUpdate,
)
from gateway.services.tools import AttachedMcpServerIndex

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def sessions(tmp_path: Path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'settings.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def _seed(sessions: async_sessionmaker[AsyncSession]) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    async with sessions() as db:
        organization = await OrganizationRepository(db).create_organization(
            name="Acme", slug="acme", created_by_user_id=None
        )
        admin = await UserRepository(db).create_local_identity(
            full_name="Admin", active_organization_id=organization.id
        )
        await OrganizationMemberRepository(db).create_membership(
            organization_id=organization.id, user_id=admin.id, role="member"
        )
        workspace = await WorkspaceRepository(db).create_workspace(
            name="Engineering", organization_id=organization.id, created_by_user_id=admin.id
        )
        await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=admin.id, role="admin")
        server = WorkspaceMcpServer(
            organization_id=organization.id,
            workspace_id=None,
            name="jira",
            url="https://93.184.216.34/mcp",
        )
        db.add(server)
        await db.commit()
        return admin.id, workspace.id, server.id


@pytest.mark.parametrize("change", ["demoted", "suspended"])
async def test_workspace_settings_write_rechecks_management_after_the_workspace_lock(
    sessions: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    admin_id, workspace_id, server_id = await _seed(sessions)
    monkeypatch.setattr(AttachedMcpServerIndex, "refresh_after_write", AsyncMock())

    async with sessions() as db:
        admin = await db.get(User, admin_id)
        assert admin is not None
        service = WorkspaceMcpServerService(db)
        original_lock = WorkspaceRepository.lock
        demoted = False

        async def demote_while_waiting(repository: WorkspaceRepository, target_workspace_id: uuid.UUID) -> None:
            nonlocal demoted
            if not demoted:
                demoted = True
                async with sessions() as other:
                    if change == "demoted":
                        await other.execute(
                            update(WorkspaceMember)
                            .where(
                                col(WorkspaceMember.workspace_id) == workspace_id,
                                col(WorkspaceMember.user_id) == admin_id,
                            )
                            .values(role="member")
                        )
                    else:
                        await other.execute(
                            update(OrganizationMember)
                            .where(col(OrganizationMember.user_id) == admin_id)
                            .values(status="suspended")
                        )
                    await other.commit()
            await original_lock(repository, target_workspace_id)

        monkeypatch.setattr(WorkspaceRepository, "lock", demote_while_waiting)

        with pytest.raises(NotAuthorizedError):
            await service.set_workspace_settings(
                user=admin,
                workspace_id=workspace_id,
                server_id=server_id,
                request=WorkspaceMcpServerSettingsUpdate(enabled=False),
            )
        await db.rollback()

    async with sessions() as check:
        rows = (
            (
                await check.execute(
                    select(WorkspaceMcpServerOverride).where(
                        col(WorkspaceMcpServerOverride.workspace_id) == workspace_id,
                        col(WorkspaceMcpServerOverride.server_id) == server_id,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert rows == [], f"a {change} admin's settings write must not land"
        workspace = await check.get(Workspace, workspace_id)
        assert workspace is not None
