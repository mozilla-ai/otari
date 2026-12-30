"""The session list's sort on SQLite, where timestamps are text and latency cannot be a plain subtraction."""

import uuid
from collections.abc import AsyncIterator, Collection
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.api.deps import NoSessionOwners
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.traces import TracesRepositories
from gateway.services.traces import SpanContent, TraceService
from gateway.types.traces import ModelLabel, SpanRecord, TraceFilter, TraceScope, TraceSort, TraceWrite


def _no_window(provider: str | None, model: str, organization_id: uuid.UUID | None) -> int | None:
    return None


def _no_names(model_ids: Collection[str]) -> dict[str, ModelLabel]:
    return {}


pytestmark = pytest.mark.asyncio

_T0 = datetime(2026, 10, 7, 12, 0, tzinfo=UTC)
_WORKSPACE = uuid.uuid4()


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


def _lasting(trace_id: str, seconds: int) -> TraceWrite:
    span = SpanRecord(
        span_id=f"{trace_id}-span",
        kind="step",
        origin="gateway",
        name="step",
        outcome="ok",
        start_time=_T0,
        end_time=_T0 + timedelta(seconds=seconds),
    )
    return TraceWrite(
        workspace_id=_WORKSPACE,
        trace_id=trace_id,
        user_id=None,
        api_key_id=None,
        session_source="harness",
        harness="claude-code",
        spans=(span,),
    )


async def test_the_list_sorts_by_latency(store: TraceService) -> None:
    await store.write((_lasting("minute", 60), _lasting("hour", 3600), _lasting("second", 1)))

    page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0, sort=TraceSort(key="latency"))

    assert [item.trace_id for item in page.items] == ["hour", "minute", "second"]


def _spanning(trace_id: str, count: int, ended_after: int) -> TraceWrite:
    spans = tuple(
        SpanRecord(
            span_id=f"{trace_id}-span-{index}",
            kind="step",
            origin="gateway",
            name="step",
            outcome="ok",
            start_time=_T0,
            end_time=_T0 + timedelta(seconds=ended_after),
        )
        for index in range(count)
    )
    return TraceWrite(
        workspace_id=_WORKSPACE,
        trace_id=trace_id,
        user_id=None,
        api_key_id=None,
        session_source="harness",
        harness="claude-code",
        spans=spans,
    )


async def test_the_list_sorts_by_span_count_with_ties_on_newest_activity(store: TraceService) -> None:
    await store.write(
        (
            _spanning("few", 1, 10),
            _spanning("many", 5, 10),
            _spanning("some-older", 3, 20),
            _spanning("some-newer", 3, 30),
        )
    )

    async def paged(descending: bool) -> list[str]:
        sort = TraceSort(key="spans", descending=descending)
        pages = [
            await store.search(TraceScope.deployment(), TraceFilter(), limit=1, offset=offset, sort=sort)
            for offset in range(4)
        ]
        return [item.trace_id for page in pages for item in page.items]

    assert await paged(descending=True) == ["many", "some-newer", "some-older", "few"]
    assert await paged(descending=False) == ["few", "some-newer", "some-older", "many"]


async def test_renaming_updates_one_trace_in_place_without_clobbering_or_cross_owner_writes(
    store: TraceService,
) -> None:
    def write(span_id: str, *, name: str | None, rename: bool, user_id: str | None = "alice") -> TraceWrite:
        span = SpanRecord(
            span_id=span_id,
            kind="step",
            origin="gateway",
            name="step",
            outcome="ok",
            start_time=_T0,
            end_time=_T0 + timedelta(seconds=1),
        )
        return TraceWrite(
            workspace_id=_WORKSPACE,
            trace_id="s-stable",
            user_id=user_id,
            api_key_id=None,
            session_source="client",
            name=name,
            rename=rename,
            spans=(span,),
        )

    async def stored() -> list[tuple[str, str | None, int]]:
        page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0)
        return [(item.trace_id, item.name, item.span_count) for item in page.items]

    await store.write((write("sp-1", name="Initial-Name", rename=True),))
    assert await stored() == [("s-stable", "Initial-Name", 1)]
    await store.write((write("sp-2", name="Renamed-Session", rename=True),))
    assert await stored() == [("s-stable", "Renamed-Session", 2)]
    # Subsequent write without Otari-Session-Name (rename=False) keeps the renamed display name.
    await store.write((write("sp-3", name="stable-key", rename=False),))
    assert await stored() == [("s-stable", "Renamed-Session", 3)]
    # Another user cannot overwrite the owner's trace name.
    other = await store.write((write("sp-4", name="Other-User", rename=True, user_id="bob"),))
    assert (other.accepted, other.rejected) == (0, 1)
    assert await stored() == [("s-stable", "Renamed-Session", 3)]
    # Duplicate span with a new explicit name still updates the trace name.
    dup = await store.write((write("sp-2", name="Final-Name", rename=True),))
    assert (dup.accepted, dup.duplicate, dup.rejected) == (0, 1, 0)
    assert await stored() == [("s-stable", "Final-Name", 3)]
