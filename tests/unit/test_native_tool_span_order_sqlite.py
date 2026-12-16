"""SQLite uses the same native ordering and incremental windows as PostgreSQL."""

import uuid
from collections.abc import AsyncIterator, Collection
from dataclasses import replace
from datetime import timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.api.deps import NoSessionOwners
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.traces import TracesRepositories
from gateway.services.traces import SpanContent, TraceService
from gateway.types.traces import ModelLabel, TraceScope
from native_tool_storage_cases import T0, assert_native_growth, assert_native_order, timed, write


def _no_window(provider: str | None, model: str, organization_id: uuid.UUID | None) -> int | None:
    return None


def _no_names(model_ids: Collection[str]) -> dict[str, ModelLabel]:
    return {}


@pytest_asyncio.fixture
async def store() -> AsyncIterator[TraceService]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            yield TraceService(
                uow, TracesRepositories.on(uow), SpanContent.disabled(), NoSessionOwners(), _no_window, _no_names
            )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_native_only_incremental_growth(store: TraceService) -> None:
    await assert_native_growth(store, uuid.uuid4())


@pytest.mark.asyncio
@pytest.mark.parametrize("hours", [-1, 1])
@pytest.mark.parametrize("offset", [-2, 2])
async def test_incremental_growth_normalizes_offsets(store: TraceService, hours: int, offset: int) -> None:
    workspace = uuid.uuid4()
    initial = write(workspace, timed("initial"))
    await store.write((initial,))
    start = T0 + timedelta(hours=hours)
    end = start + timedelta(seconds=1)
    zone = timezone(timedelta(hours=offset))
    incoming = replace(timed("incoming"), start_time=start.astimezone(zone), end_time=end.astimezone(zone))
    await store.write((write(workspace, incoming),))

    detail = await store.get(TraceScope.deployment(), initial.trace_id, span_limit=20)
    assert detail is not None
    assert detail.summary.started_at == min(T0, start)
    assert detail.summary.last_activity_at == max(T0 + timedelta(seconds=1), end)


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit", [1, 3, 4, 5, 6, 7, 20])
async def test_null_last_order_before_limit(store: TraceService, reverse: bool, limit: int) -> None:
    await assert_native_order(store, uuid.uuid4(), reverse=reverse, limit=limit)
