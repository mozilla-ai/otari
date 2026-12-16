"""The hourly usage rollup on SQLite: cells kept by the flush match cells rebuilt from the rows.

``tests/integration/test_usage_rollup.py`` runs the same properties against Postgres.
"""

import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, inspect, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.sql import insert_ignoring_duplicates
from gateway.models.usage import UsageHourly, UsageLog
from gateway.repositories.usage_and_telemetry import UsageLogRepository, UsageRollupRepository, install_usage_rollup
from gateway.repositories.usage_and_telemetry.usage_log_repository import HOUR_S

pytestmark = pytest.mark.asyncio

_WORKSPACE = uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
_HOUR = datetime(2026, 6, 1, 10, tzinfo=UTC)


def usage_row(row_id: str, at: datetime = _HOUR, **fields: Any) -> UsageLog:
    values: dict[str, Any] = {
        "id": row_id,
        "timestamp": at,
        "workspace_id": _WORKSPACE,
        "user_id": "user-a",
        "api_key_id": None,
        "model": "m",
        "provider": "openai",
        "endpoint": "/v1/chat/completions",
        "status": "success",
        "latency_ms": 100,
        "counts_toward_budget": True,
        "request_group_id": row_id,
        "cost": Decimal("0.25"),
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    values.update(fields)
    return UsageLog(**values)


# Rows across two hours that differ in every way a cell is keyed or summed by:
# an absent provider, user and status code, a failure, an absorbed attempt, an
# unpriced row, a deployment-paid one and billing meters that disagree with the
# raw token columns.
ROWS: list[Callable[[], UsageLog]] = [
    lambda: usage_row("a"),
    lambda: usage_row("b", latency_ms=300),
    lambda: usage_row("c", provider=None, user_id=None),
    lambda: usage_row("d", status="error", status_code=429, cost=None),
    lambda: usage_row("e", status="absorbed", cost=Decimal("0.01")),
    lambda: usage_row("f", cost=None, latency_ms=None),
    lambda: usage_row("g", deployment_paid=True, cost=Decimal("2.00")),
    lambda: usage_row("h", billing_meters={"total_input_tokens": 40, "completion_tokens": 7, "cache_read_tokens": 30}),
    lambda: usage_row("i", at=_HOUR + timedelta(minutes=59, seconds=59, microseconds=999_999)),
    lambda: usage_row("j", at=_HOUR + timedelta(hours=1)),
]


async def cells(session: AsyncSession) -> list[tuple[Any, ...]]:
    """Every cell, column by column, in key order."""
    rows = await session.execute(select(UsageHourly.__table__).order_by(*inspect(UsageHourly).primary_key))
    return [tuple(row) for row in rows.all()]


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    install_usage_rollup()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            yield db
    finally:
        await engine.dispose()


async def test_cells_kept_as_rows_are_flushed_match_cells_rebuilt_from_them(session: AsyncSession) -> None:
    # Over several flushes, so later rows add to cells earlier ones made.
    for make in ROWS[:4]:
        session.add(make())
        await session.flush()
    session.add_all([make() for make in ROWS[4:]])
    await session.commit()
    kept = await cells(session)

    hour = int(_HOUR.timestamp()) // HOUR_S
    await UsageRollupRepository(session).rebuild(hour, hour + 2)
    assert await cells(session) == kept

    rows = (await session.execute(select(UsageLog))).scalars().all()
    totals = (await session.execute(select(UsageHourly))).scalars().all()
    assert sum(cell.rows for cell in totals) == len(rows)
    assert sum(cell.cost for cell in totals) == sum(row.cost or 0 for row in rows)
    assert {cell.hour for cell in totals} == {hour, hour + 1}


async def test_billed_tokens_follow_the_meters_and_absent_values_their_stand_ins(session: AsyncSession) -> None:
    session.add_all([ROWS[7](), ROWS[2]()])
    await session.commit()
    by_provider = {cell.provider: cell for cell in (await session.execute(select(UsageHourly))).scalars()}

    assert by_provider[""].user_id == ""
    assert by_provider[""].status_code == 0
    metered = by_provider["openai"]
    assert (metered.billed_input_tokens, metered.prompt_tokens) == (40, 10)
    assert (metered.billed_cache_read_tokens, metered.cache_read_tokens) == (30, 0)


async def test_rows_written_outside_the_orm_are_added_by_id(session: AsyncSession) -> None:
    inserted = await insert_ignoring_duplicates(
        session, [make() for make in ROWS], conflict=(UsageLog.id,), returning=UsageLog.id
    )
    assert await cells(session) == []
    await UsageRollupRepository(session).add_rows(inserted)
    await session.commit()
    kept = await cells(session)

    hour = int(_HOUR.timestamp()) // HOUR_S
    await UsageRollupRepository(session).rebuild(hour, hour + 2)
    assert await cells(session) == kept != []


async def test_a_rebuild_removes_the_cells_of_rows_that_are_gone(session: AsyncSession) -> None:
    session.add_all([make() for make in ROWS])
    await session.commit()
    rollup = UsageRollupRepository(session)

    hours = await UsageLogRepository(session).hours_by_workspace(conditions=[UsageLog.id == "j"])
    await session.execute(delete(UsageLog).where(UsageLog.id == "j"))
    await rollup.rebuild_hours(hours)
    await session.commit()

    hour = int(_HOUR.timestamp()) // HOUR_S
    assert {cell[1] for cell in await cells(session)} == {hour}


async def test_coverage_starts_unset_and_moves(session: AsyncSession) -> None:
    rollup = UsageRollupRepository(session)
    assert await rollup.covered_from() is None
    await rollup.set_covered_from(10)
    await rollup.set_covered_from(4)
    assert await rollup.covered_from() == 4
    usage = UsageLogRepository(session)
    assert await usage.oldest_hour() is None
    session.add(ROWS[0]())
    await session.flush()
    assert await usage.oldest_hour() == int(_HOUR.timestamp()) // HOUR_S


async def test_rebuilding_hours_leaves_the_hours_between_them_alone(session: AsyncSession) -> None:
    hour = int(_HOUR.timestamp()) // HOUR_S
    middle = hour + 2
    session.add_all(
        [usage_row("a"), usage_row("b", at=_HOUR + timedelta(hours=2)), usage_row("c", at=_HOUR + timedelta(hours=5))]
    )
    await session.commit()
    rollup = UsageRollupRepository(session)

    # Deleting the middle row without rebuilding its hour leaves the stale cell there,
    # so a rebuild of the span between the other two hours would be visible.
    await session.execute(delete(UsageLog).where(UsageLog.id == "b"))
    await rollup.rebuild_hours({_WORKSPACE: [hour, hour + 5]})
    await session.commit()

    assert {cell.hour for cell in (await session.execute(select(UsageHourly))).scalars()} == {hour, middle, hour + 5}
