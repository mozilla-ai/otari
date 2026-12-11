"""The import ledger, on PostgreSQL."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.repositories.account_import import AccountImportItemRepository, AccountImportRunRepository, ImportedItem
from gateway.repositories.tenancy import OrganizationRepository, WorkspaceRepository

pytestmark = pytest.mark.asyncio


async def _run(async_db: AsyncSession) -> tuple[uuid.UUID, uuid.UUID]:
    """A planned run, and its organization."""
    organization = await OrganizationRepository(async_db).create_organization(
        name="Acme", slug=f"acme-{uuid.uuid4().hex[:8]}", created_by_user_id=None
    )
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Default", organization_id=organization.id, created_by_user_id=None
    )
    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    await AccountImportRunRepository(async_db).add_plan(
        run_id=run_id,
        organization_id=organization.id,
        workspace_id=workspace.id,
        source="openrouter",
        token_sha256="0" * 64,
        plan={},
        created_by=None,
        created_at=now,
        expires_at=now + timedelta(minutes=30),
    )
    return run_id, organization.id


async def test_a_lookup_past_the_drivers_parameter_limit_finds_every_item(async_db: AsyncSession) -> None:
    run_id, organization_id = await _run(async_db)
    items = AccountImportItemRepository(async_db)
    await items.record(
        run_id=run_id,
        organization_id=organization_id,
        source="openrouter",
        items=[ImportedItem("key", source_id, f"sk-{source_id}") for source_id in ("first", "last")],
    )
    # As many as five workspaces of keys and their budgets ask about, past what one statement takes.
    pairs = [("key", "first"), *(("key", f"unseen-{n}") for n in range(20_000)), ("key", "last")]

    found = await items.imported_targets(organization_id, "openrouter", pairs)

    assert found == {("key", "first"): "sk-first", ("key", "last"): "sk-last"}
