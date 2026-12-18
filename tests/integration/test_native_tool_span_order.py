"""PostgreSQL and SQLite return identical pages and preserve native-only windows."""

import uuid
from collections.abc import AsyncIterator, Collection

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import NoSessionOwners
from gateway.core.config import GatewayConfig
from gateway.core.database import dispose_db, init_db
from gateway.core.unit_of_work import create_unit_of_work
from gateway.repositories.tenancy import OrganizationRepository, WorkspaceRepository
from gateway.repositories.traces import TracesRepositories
from gateway.services.traces import SpanContent, TraceService
from gateway.types.traces import ModelLabel
from native_tool_storage_cases import assert_native_growth, assert_native_order

pytestmark = pytest.mark.asyncio


def _no_window(provider: str | None, model: str, organization_id: uuid.UUID | None) -> int | None:
    return None


def _no_names(model_ids: Collection[str]) -> dict[str, ModelLabel]:
    return {}


@pytest_asyncio.fixture
async def store(test_config: GatewayConfig, clean_database: None) -> AsyncIterator[TraceService]:
    init_db(test_config)
    try:
        async with create_unit_of_work() as uow:
            yield TraceService(
                uow, TracesRepositories.on(uow), SpanContent.disabled(), NoSessionOwners(), _no_window, _no_names
            )
    finally:
        await dispose_db()


@pytest_asyncio.fixture
async def workspace(async_db: AsyncSession) -> uuid.UUID:
    organization = await OrganizationRepository(async_db).create_organization(
        name="Native", slug="native-order", created_by_user_id=None
    )
    workspace = await WorkspaceRepository(async_db).create_workspace(
        name="Native", organization_id=organization.id, created_by_user_id=None
    )
    await async_db.commit()
    return workspace.id


async def test_native_only_incremental_growth(store: TraceService, workspace: uuid.UUID) -> None:
    await assert_native_growth(store, workspace)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit", [1, 3, 4, 5, 6, 7, 20])
async def test_null_last_order_before_limit(
    store: TraceService, workspace: uuid.UUID, reverse: bool, limit: int
) -> None:
    await assert_native_order(store, workspace, reverse=reverse, limit=limit)
