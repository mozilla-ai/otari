"""A member's own Files allowance, counted by the real queries.

A plan holder is held to their plan across their organization's workspaces, so
their files count against that plan and not against the workspace they were
uploaded into: a teammate without a plan keeps the workspace's whole room.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.adapters.provider_file_adapter import AnyLlmProviderFiles
from gateway.api.deps.vector_stores import file_removal_listener
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import FileStorageError, OwnerStorageFullError, WorkspaceStorageFullError
from gateway.models.files import FileObject
from gateway.models.users import User as SpendUser
from gateway.ports.billing_port import BillingPort, FileAllowance
from gateway.repositories.files import FileRepositories
from gateway.repositories.files.file_repository import FileRepository
from gateway.repositories.tenancy import WorkspaceRepository
from gateway.services.files import FileBackends, FileService, NewFile, OwnerAllowances
from gateway.services.files._staging import CODE_EXECUTION_OUTPUT_PURPOSE
from gateway.services.workspace_scope import organization_for_workspace_id

from .tenancy_helpers import create_member, create_organization, create_workspace

pytestmark = pytest.mark.asyncio

_TEAMMATE = "teammate-without-a-plan"


@dataclass(frozen=True)
class _Tenancy:
    member: str
    workspace: uuid.UUID
    sibling: uuid.UUID
    elsewhere: uuid.UUID


async def _tenancy(db: AsyncSession) -> _Tenancy:
    """An organization with two workspaces and a member, and a workspace in another organization."""
    organization = await create_organization(db, slug="plan-files")
    member = await create_member(db, organization, role="owner", full_name="Plan Holder")
    workspace = await create_workspace(db, organization, name="Team", owner=member)
    sibling = await create_workspace(db, organization, name="Side", owner=member)
    other = await create_organization(db, slug="other-files")
    other_owner = await create_member(db, other, role="owner", full_name="Other Owner")
    elsewhere = await create_workspace(db, other, name="Elsewhere", owner=other_owner)
    db.add_all([SpendUser(user_id=str(member.id)), SpendUser(user_id=_TEAMMATE)])
    await db.commit()
    return _Tenancy(str(member.id), workspace.id, sibling.id, elsewhere.id)


def _row(user_id: str, workspace_id: uuid.UUID, size: int, **values: object) -> FileObject:
    file_id = f"file-{uuid.uuid4().hex}"
    defaults: dict[str, object] = {"purpose": "user_data"}
    return FileObject(
        id=file_id,
        user_id=user_id,
        workspace_id=workspace_id,
        filename=file_id,
        mime_type="text/plain",
        bytes=size,
        storage_ref=file_id,
        **(defaults | values),
    )


async def test_owner_usage_counts_one_users_live_files_across_the_workspaces_named(async_db: AsyncSession) -> None:
    tenancy = await _tenancy(async_db)
    member, now = tenancy.member, datetime.now(UTC)
    async_db.add_all(
        [
            _row(member, tenancy.workspace, 1),
            _row(member, tenancy.sibling, 2),
            # In flight: its bytes are about to land, so it already counts.
            _row(member, tenancy.workspace, 4, pending_since=now),
            _row(member, tenancy.workspace, 8, expires_at=now + timedelta(days=1)),
            # None of these count.
            _row(member, tenancy.workspace, 16, deleted_at=now),
            _row(member, tenancy.sibling, 32, expires_at=now - timedelta(seconds=1)),
            _row(member, tenancy.workspace, 64, purpose=CODE_EXECUTION_OUTPUT_PURPOSE),
            _row(member, tenancy.elsewhere, 128),
            _row(_TEAMMATE, tenancy.workspace, 256),
        ]
    )
    await async_db.commit()

    uow = UnitOfWork(async_db)
    async with uow:
        usage = await FileRepository(uow).owner_usage(
            member, [tenancy.workspace, tenancy.sibling], excluding_purpose=CODE_EXECUTION_OUTPUT_PURPOSE
        )

    assert usage == (4, 1 + 2 + 4 + 8)


async def test_workspace_usage_leaves_out_files_counted_against_their_owner(async_db: AsyncSession) -> None:
    tenancy = await _tenancy(async_db)
    async_db.add_all(
        [
            _row(tenancy.member, tenancy.workspace, 1),
            _row(tenancy.member, tenancy.workspace, 2, owner_allowance=True),
            _row(_TEAMMATE, tenancy.workspace, 4),
        ]
    )
    await async_db.commit()

    uow = UnitOfWork(async_db)
    async with uow:
        usage = await FileRepository(uow).workspace_usage(
            tenancy.workspace, excluding_purpose=CODE_EXECUTION_OUTPUT_PURPOSE
        )

    assert usage == (2, 1 + 4)


class _Plan:
    """The billing port's file allowance alone, granting ``allowance`` to one member while it is set."""

    def __init__(self, member: str, allowance: FileAllowance | None) -> None:
        self._member = uuid.UUID(member)
        self.allowance = allowance

    async def file_allowance(self, *, organization_id: uuid.UUID, actor_user_id: uuid.UUID) -> FileAllowance | None:
        return self.allowance if actor_user_id == self._member else None


class _BrokenPlan:
    """A billing port whose read fails in the database, on the session the upload uses."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def file_allowance(self, *, organization_id: uuid.UUID, actor_user_id: uuid.UUID) -> FileAllowance | None:
        await self._db.execute(text("SELECT allowance FROM no_such_table"))
        return None


def _service(db: AsyncSession, root: Path, billing: object, **config: Any) -> FileService:
    uow = UnitOfWork(db)

    async def no_default_workspace() -> uuid.UUID:
        raise AssertionError("Every upload here names its workspace")

    allowances = OwnerAllowances(
        cast(BillingPort, billing),
        partial(organization_for_workspace_id, db),
        WorkspaceRepository(db).get_ids_by_organization,
    )
    gateway_config = GatewayConfig(**config)
    return FileService(
        uow,
        FileRepositories.on(uow),
        FileBackends(storage=LocalDirFileStore(str(root)), provider_files=AnyLlmProviderFiles()),
        gateway_config,
        no_default_workspace,
        file_removal_listener(uow, gateway_config),
        allowances,
    )


async def _chunks(payload: bytes) -> AsyncIterator[bytes]:
    yield payload


def _upload(user_id: str, workspace_id: uuid.UUID, payload: bytes) -> NewFile:
    return NewFile(
        user_id=user_id,
        workspace_id=workspace_id,
        filename="notes.txt",
        content_type="text/plain",
        purpose="user_data",
        chunks=_chunks(payload),
    )


async def test_a_plan_holders_files_leave_the_workspace_its_room(async_db: AsyncSession, tmp_path: Path) -> None:
    tenancy = await _tenancy(async_db)
    plan = _Plan(tenancy.member, FileAllowance(max_bytes=100, max_file_bytes=100))
    service = _service(async_db, tmp_path, plan, files_workspace_max_bytes=8)

    stored = await service.store(_upload(tenancy.member, tenancy.workspace, b"x" * 20))
    teammate = await service.store(_upload(_TEAMMATE, tenancy.workspace, b"y" * 8))

    assert stored.owner_allowance is True
    assert teammate.owner_allowance is False
    with pytest.raises(WorkspaceStorageFullError) as refused:
        await service.store(_upload(_TEAMMATE, tenancy.workspace, b"z"))
    assert not isinstance(refused.value, OwnerStorageFullError)


async def test_a_plan_holder_is_refused_past_their_plan_across_the_organization(
    async_db: AsyncSession, tmp_path: Path
) -> None:
    tenancy = await _tenancy(async_db)
    plan = _Plan(tenancy.member, FileAllowance(max_bytes=10, max_file_bytes=10))
    service = _service(async_db, tmp_path, plan)

    await service.store(_upload(tenancy.member, tenancy.sibling, b"x" * 10))

    with pytest.raises(OwnerStorageFullError):
        await service.store(_upload(tenancy.member, tenancy.workspace, b"x"))


async def test_a_lapsed_plan_puts_new_uploads_back_on_the_workspace(async_db: AsyncSession, tmp_path: Path) -> None:
    """What the plan stored keeps counting against its holder; what comes after counts against the workspace."""
    tenancy = await _tenancy(async_db)
    plan = _Plan(tenancy.member, FileAllowance(max_bytes=100, max_file_bytes=100))
    service = _service(async_db, tmp_path, plan, files_workspace_max_bytes=8)
    await service.store(_upload(tenancy.member, tenancy.workspace, b"x" * 20))

    plan.allowance = None
    after = await service.store(_upload(tenancy.member, tenancy.workspace, b"x" * 8))

    assert after.owner_allowance is False
    with pytest.raises(WorkspaceStorageFullError):
        await service.store(_upload(_TEAMMATE, tenancy.workspace, b"z"))


async def test_a_billing_port_database_error_fails_the_upload_closed(async_db: AsyncSession, tmp_path: Path) -> None:
    tenancy = await _tenancy(async_db)
    service = _service(async_db, tmp_path, _BrokenPlan(async_db), files_workspace_max_bytes=8)

    with pytest.raises(FileStorageError):
        await service.store(_upload(tenancy.member, tenancy.workspace, b"x"))

    assert not list(tmp_path.rglob("file-*"))
