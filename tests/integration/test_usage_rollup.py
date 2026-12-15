"""The hourly usage rollup on Postgres.

Cells kept as rows are written match cells rebuilt from the rows, the summary
totals read from cells match the totals read from rows, and the changes that
rewrite rows already written leave their hours rebuilt.
``tests/unit/test_usage_rollup_sqlite.py`` covers the same cells on SQLite.
"""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import func, insert, inspect, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageHourly, UsageLog
from gateway.models.users import User
from gateway.repositories.usage_and_telemetry import (
    UsageFilters,
    UsageLogRepository,
    UsageRollupRepository,
    UsageScope,
    install_usage_rollup,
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
    install_usage_rollup()
    organization = Organization(name="Rollup", slug=f"rollup-{uuid.uuid4().hex[:8]}")
    async_db.add(organization)
    await async_db.flush()
    workspace = Workspace(name="Rollup", organization_id=organization.id)
    async_db.add_all([workspace, User(user_id="user-a"), User(user_id="user-b"), User(user_id="tombstone")])
    await async_db.commit()
    return workspace.id


async def test_cells_kept_as_rows_are_written_match_cells_rebuilt_from_them(
    async_db: AsyncSession, workspace: uuid.UUID
) -> None:
    rows = varied_rows(workspace)
    for row in rows[:3]:
        async_db.add(row)
        await async_db.flush()
    async_db.add_all(rows[3:])
    await async_db.commit()
    kept = await cells(async_db)

    await UsageRollupRepository(async_db).rebuild(_FIRST, _FIRST + 2)
    await async_db.commit()
    assert await cells(async_db) == kept
    assert {cell[1] for cell in kept} == {_FIRST, _FIRST + 1}


async def test_cells_sum_to_the_totals_read_from_the_rows(async_db: AsyncSession, workspace: uuid.UUID) -> None:
    async_db.add_all(varied_rows(workspace))
    await async_db.commit()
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

    await get_usage_service(UnitOfWork(async_db)).reassign_owner(["user-b"], "tombstone")

    users = {cell.user_id for cell in (await async_db.execute(select(UsageHourly))).scalars()}
    assert "user-b" not in users
    assert "tombstone" in users
    kept = await cells(async_db)
    await UsageRollupRepository(async_db).rebuild(_FIRST, _FIRST + 2)
    await async_db.commit()
    assert await cells(async_db) == kept


async def test_a_refresh_rebuilds_recent_hours_and_fills_history_a_chunk_at_a_time(
    async_db: AsyncSession, workspace: uuid.UUID
) -> None:
    now = _HOUR + timedelta(days=3)
    # Written by a statement no flush sees, as a deployment without the rollup would.
    old = usage_row("old", workspace, at=_HOUR)
    recent = usage_row("recent", workspace, at=now - timedelta(hours=1))
    await async_db.execute(
        insert(UsageLog),
        [{key: value for key, value in vars(row).items() if not key.startswith("_")} for row in (old, recent)],
    )
    await async_db.commit()
    assert await cells(async_db) == []

    async def refresh() -> int | None:
        uow = UnitOfWork(async_db)
        await get_usage_service(uow).refresh_rollup(now=now, recent_hours=6, backfill_hours=24)
        return await UsageRollupRepository(async_db).covered_from()

    current = int(now.timestamp()) // HOUR_S
    assert await refresh() == current - 30
    assert {cell.hour for cell in (await async_db.execute(select(UsageHourly))).scalars()} == {current - 1}
    assert await refresh() == current - 54
    # The third pass reaches the oldest row and stops there.
    assert await refresh() == _FIRST
    assert await refresh() == _FIRST
    assert {cell.hour for cell in (await async_db.execute(select(UsageHourly))).scalars()} == {_FIRST, current - 1}
