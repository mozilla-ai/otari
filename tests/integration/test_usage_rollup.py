"""The hourly usage rollup on Postgres.

A refresh builds the hours that have closed, the summary totals read from cells
match the totals read from rows, and the changes that rewrite rows already
written leave their hours rebuilt.
``tests/unit/test_usage_rollup_sqlite.py`` covers the same cells on SQLite.
"""

import secrets
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import func, inspect, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageHourly, UsageLog
from gateway.models.users import User
from gateway.repositories.usage_and_telemetry import (
    Coverage,
    UsageFilters,
    UsageLogRepository,
    UsageRollupRepository,
    UsageScope,
)
from gateway.repositories.usage_and_telemetry.usage_log_repository import HOUR_S

pytestmark = pytest.mark.asyncio

_HOUR = datetime(2026, 6, 1, 10, tzinfo=UTC)
_FIRST = int(_HOUR.timestamp()) // HOUR_S


def usage_row(row_id: str, workspace_id: uuid.UUID, at: datetime = _HOUR, **fields: Any) -> UsageLog:
    values: dict[str, Any] = {
        "id": row_id,
        "timestamp": at,
        "workspace_id": workspace_id,
        "user_id": "user-a",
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


def varied_rows(workspace_id: uuid.UUID) -> list[UsageLog]:
    return [
        usage_row("a", workspace_id),
        usage_row("b", workspace_id, latency_ms=300),
        usage_row("c", workspace_id, provider=None, user_id=None),
        usage_row("d", workspace_id, status="error", status_code=429, cost=None),
        usage_row("e", workspace_id, status="absorbed", cost=Decimal("0.01")),
        usage_row("f", workspace_id, cost=None, latency_ms=None),
        usage_row("g", workspace_id, deployment_paid=True, cost=Decimal("2.00")),
        usage_row("h", workspace_id, billing_meters={"total_input_tokens": 40, "completion_tokens": 7}),
        usage_row("i", workspace_id, at=_HOUR + timedelta(minutes=59, seconds=59, microseconds=999_999)),
        usage_row("j", workspace_id, at=_HOUR + timedelta(hours=1), user_id="user-b"),
    ]


async def cells(session: AsyncSession) -> list[tuple[Any, ...]]:
    rows = await session.execute(select(UsageHourly.__table__).order_by(*inspect(UsageHourly).primary_key))
    return [tuple(row) for row in rows.all()]


@pytest_asyncio.fixture
async def workspace(async_db: AsyncSession) -> uuid.UUID:
    organization = Organization(name="Rollup", slug=f"rollup-{uuid.uuid4().hex[:8]}")
    async_db.add(organization)
    await async_db.flush()
    workspace = Workspace(name="Rollup", organization_id=organization.id)
    async_db.add_all([workspace, User(user_id="user-a"), User(user_id="user-b"), User(user_id="tombstone")])
    await async_db.commit()
    return workspace.id


async def build(session: AsyncSession) -> None:
    await UsageRollupRepository(session).rebuild(_FIRST, _FIRST + 2)
    await session.commit()


async def test_cells_sum_to_the_totals_read_from_the_rows(async_db: AsyncSession, workspace: uuid.UUID) -> None:
    async_db.add_all(varied_rows(workspace))
    await async_db.commit()
    await build(async_db)
    uow = UnitOfWork(async_db)
    async with uow:
        totals = await UsageLogRepository(uow).totals(
            UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=2)), UsageScope(workspaces={workspace})
        )

    cell = UsageHourly
    absorbed = cell.status == "absorbed"
    summed = (
        await async_db.execute(
            select(
                func.sum(cell.cost),
                func.sum(cell.billed_input_tokens),
                func.sum(cell.billed_output_tokens),
                func.sum(cell.rows).filter(~absorbed),
                func.sum(cell.rows).filter(cell.status == "error"),
                func.sum(cell.needs_pricing).filter(cell.status == "success"),
                func.sum(cell.latency_ms_sum).filter(~absorbed) / func.sum(cell.latency_ms_count).filter(~absorbed),
                func.sum(cell.deployment_paid_cost),
            )
        )
    ).one()
    assert summed[0] == Decimal(str(totals.cost))
    assert (summed[1], summed[2]) == (totals.billed_input_tokens, totals.billed_output_tokens)
    assert (summed[3], summed[4], summed[5]) == (totals.request_count, totals.error_count, totals.unpriced_requests)
    assert float(summed[6]) == pytest.approx(totals.avg_latency_ms)
    assert summed[7] == Decimal(str(totals.deployment_paid_cost))


async def test_reassigning_an_owner_moves_their_hours(async_db: AsyncSession, workspace: uuid.UUID) -> None:
    async_db.add_all(varied_rows(workspace))
    await async_db.commit()
    await build(async_db)

    await get_usage_service(UnitOfWork(async_db)).reassign_owner(["user-b"], "tombstone")

    users = {cell.user_id for cell in (await async_db.execute(select(UsageHourly))).scalars()}
    assert "user-b" not in users
    assert "tombstone" in users
    kept = await cells(async_db)
    await build(async_db)
    assert await cells(async_db) == kept


async def test_values_too_long_to_index_together_still_have_their_cell(
    async_db: AsyncSession, workspace: uuid.UUID
) -> None:
    # Each fits the usage log's own indexes; together they pass the btree entry limit. Random
    # text, so PostgreSQL cannot compress them under it.
    user_id, model = secrets.token_urlsafe(1100), secrets.token_urlsafe(1100)
    async_db.add(User(user_id=user_id))
    async_db.add(usage_row("long", workspace, user_id=user_id, model=model))
    await async_db.commit()

    await build(async_db)
    cell = (await async_db.execute(select(UsageHourly))).scalar_one()
    assert (cell.user_id, cell.model) == (user_id, model)


async def test_an_import_holds_off_a_rebuild_until_it_commits(async_db: AsyncSession, workspace: uuid.UUID) -> None:
    other_session = async_sessionmaker(async_db.bind)
    async_db.add(usage_row("imported", workspace))
    await async_db.flush()
    await UsageRollupRepository(async_db).add_rows(["imported"])

    async with other_session() as other, other.begin():
        assert not await UsageRollupRepository(other).try_lock()
    await async_db.commit()
    async with other_session() as other, other.begin():
        assert await UsageRollupRepository(other).try_lock()


async def test_a_refresh_builds_closed_hours_and_fills_history_a_chunk_at_a_time(
    async_db: AsyncSession, workspace: uuid.UUID
) -> None:
    now = _HOUR + timedelta(days=3, minutes=10)
    current = int(now.timestamp()) // HOUR_S
    async_db.add_all(
        [
            usage_row("old", workspace, at=_HOUR),
            usage_row("closed", workspace, at=now - timedelta(hours=1)),
            usage_row("open", workspace, at=now - timedelta(minutes=1)),
        ]
    )
    await async_db.commit()
    assert await cells(async_db) == []

    async def refresh(at: datetime = now) -> Coverage | None:
        await get_usage_service(UnitOfWork(async_db)).refresh_rollup(
            now=at, settle=timedelta(minutes=5), recent_hours=6, backfill_hours=24
        )
        return await UsageRollupRepository(async_db).coverage()

    async def rows_by_hour() -> dict[int, int]:
        return {cell.hour: cell.rows for cell in (await async_db.execute(select(UsageHourly))).scalars()}

    assert await refresh() == Coverage(current - 30, current)
    assert await rows_by_hour() == {current - 1: 1}

    # Built again on the next pass, so a row landing in an hour already built is counted.
    async_db.add(usage_row("late", workspace, at=now - timedelta(minutes=50)))
    await async_db.commit()
    assert await refresh() == Coverage(current - 54, current)
    assert await rows_by_hour() == {current - 1: 2}

    # Ten hours on, from where the last pass stopped; the backfill reaches the oldest row and stops there.
    assert await refresh(now + timedelta(hours=10)) == Coverage(_FIRST, current + 10)
    assert await refresh(now + timedelta(hours=10)) == Coverage(_FIRST, current + 10)
    assert await rows_by_hour() == {_FIRST: 1, current - 1: 2, current: 1}
