"""The hourly usage rollup on SQLite: cells built from the rows sum them, whether built by hour or by id.

``tests/integration/test_usage_rollup.py`` runs the same properties against Postgres.
"""

import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, inspect, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.core.sql import insert_ignoring_duplicates
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey
from gateway.models.usage import UsageHourly, UsageLog
from gateway.models.users import User
from gateway.repositories import users_repository
from gateway.repositories.usage_and_telemetry import (
    Coverage,
    UsageFilters,
    UsageLogRepository,
    UsageRollupRepository,
    UsageScope,
    usage_rollup_repository,
)
from gateway.repositories.usage_and_telemetry.usage_log_repository import HOUR_S, hour_of
from gateway.schemas.usage_and_telemetry import Bucket
from gateway.services.usage_and_telemetry import _service as usage_service

pytestmark = pytest.mark.asyncio

_WORKSPACE = uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
_HOUR = datetime(2026, 6, 1, 10, tzinfo=UTC)
_FIRST = int(_HOUR.timestamp()) // HOUR_S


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
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            yield db
    finally:
        await engine.dispose()


async def build(session: AsyncSession) -> None:
    await UsageRollupRepository(session).rebuild(_FIRST, _FIRST + 6)
    await session.commit()


async def test_written_rows_have_no_cells_until_their_hours_are_built(session: AsyncSession) -> None:
    session.add_all([make() for make in ROWS])
    await session.commit()
    assert await cells(session) == []
    await build(session)

    hour = _FIRST
    rows = (await session.execute(select(UsageLog))).scalars().all()
    totals = (await session.execute(select(UsageHourly))).scalars().all()
    assert sum(cell.rows for cell in totals) == len(rows)
    assert sum(cell.cost for cell in totals) == sum(row.cost or 0 for row in rows)
    assert {cell.hour for cell in totals} == {hour, hour + 1}


async def test_billed_tokens_follow_the_meters_and_absent_values_their_stand_ins(session: AsyncSession) -> None:
    session.add_all([ROWS[7](), ROWS[2]()])
    await session.commit()
    await build(session)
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
    await build(session)
    rollup = UsageRollupRepository(session)

    hours = await UsageLogRepository(session).hours_by_workspace(conditions=[UsageLog.id == "j"])
    await session.execute(delete(UsageLog).where(UsageLog.id == "j"))
    await rollup.rebuild_hours(hours)
    await session.commit()

    hour = int(_HOUR.timestamp()) // HOUR_S
    assert {cell[1] for cell in await cells(session)} == {hour}


async def test_a_row_before_1970_is_in_the_hour_before_it(session: AsyncSession) -> None:
    at = datetime(1969, 12, 31, 23, 30, tzinfo=UTC)
    session.add(usage_row("old", at=at))
    await session.commit()
    await UsageRollupRepository(session).rebuild(-1, 1)

    assert [cell.hour for cell in (await session.execute(select(UsageHourly))).scalars()] == [-1]
    assert hour_of(at) == hour_of(at + timedelta(minutes=29, seconds=59, microseconds=999_999)) == -1


@pytest.mark.parametrize("bucket", ["hour", "day"])
async def test_a_summary_from_the_rollup_answers_as_one_from_the_rows(session: AsyncSession, bucket: Bucket) -> None:
    session.add_all([make() for make in ROWS])
    await session.commit()
    await build(session)
    # Partial hours at both ends, so the read joins cells to rows.
    window = UsageFilters(start_date=_HOUR + timedelta(minutes=30), end_date=_HOUR + timedelta(hours=2, minutes=30))
    scope = UsageScope(workspaces={_WORKSPACE})

    async def summary() -> dict[str, Any]:
        service = get_usage_service(UnitOfWork(session))
        result = await service.summary(window, scope, bucket=bucket, dimensions=["model", "provider", "status_code"])
        dumped = result.model_dump()
        dumped["totals"]["avg_latency_ms"] = pytest.approx(dumped["totals"]["avg_latency_ms"])
        return dumped

    # No coverage yet, so this one sums the rows.
    expected = await summary()
    await UsageRollupRepository(session).set_coverage(Coverage(_FIRST, _FIRST + 6))
    await session.commit()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(UsageLogRepository, "summary_aggregates", None)
        assert await summary() == expected


async def test_a_summary_from_the_rollup_labels_users_and_keys_and_folds_deleted_ones(
    session: AsyncSession,
) -> None:
    session.add_all(
        [
            usage_row("a", user_id="user-a", api_key_id="key-a", cost=Decimal("1.00")),
            usage_row("b", user_id="user-b", api_key_id="key-b", cost=Decimal("2.00")),
            usage_row("c", user_id=None, api_key_id=None, cost=Decimal("0.50")),
            User(user_id="user-a", alias="Alice"),
            APIKey(id="key-a", key_hash="hash-a", workspace_id=_WORKSPACE, key_name="Key A"),
        ]
    )
    await session.commit()
    await build(session)
    # Deleting a user or key sets the usage row's reference to null while its cell keeps the id.
    await session.execute(update(UsageLog).where(UsageLog.id == "b").values(user_id=None, api_key_id=None))
    await session.commit()

    window = UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=1))
    scope = UsageScope(workspaces={_WORKSPACE})

    async def summary() -> dict[str, Any]:
        result = await get_usage_service(UnitOfWork(session)).summary(
            window, scope, bucket="hour", dimensions=["user", "api_key"]
        )
        return result.model_dump()

    expected = await summary()
    await UsageRollupRepository(session).set_coverage(Coverage(_FIRST, _FIRST + 1))
    await session.commit()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(UsageLogRepository, "summary_aggregates", None)
        served = await summary()

    assert served == expected
    assert {(row["key"], row["label"], row["requests"]) for row in served["by_user"]} == {
        ("user-a", "Alice", 1),
        (None, None, 2),
    }
    assert {(row["key"], row["label"], row["requests"]) for row in served["by_api_key"]} == {
        ("key-a", "Key A", 1),
        (None, None, 2),
    }


async def test_over_cap_user_and_key_breakdowns_read_the_rows(
    session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session.add_all(
        [
            usage_row("a", user_id="user-a", api_key_id="key-a", cost=Decimal("3.00")),
            usage_row("b", user_id="user-b", api_key_id="key-b", cost=Decimal("2.00")),
            usage_row("c", user_id="user-c", api_key_id="key-c", cost=Decimal("1.00")),
            User(user_id="user-a", alias="Alice"),
            User(user_id="user-b", alias="Bob"),
            User(user_id="user-c", alias="Carol"),
            APIKey(id="key-a", key_hash="hash-a", workspace_id=_WORKSPACE, key_name="Key A"),
            APIKey(id="key-b", key_hash="hash-b", workspace_id=_WORKSPACE, key_name="Key B"),
            APIKey(id="key-c", key_hash="hash-c", workspace_id=_WORKSPACE, key_name="Key C"),
        ]
    )
    await session.commit()
    await build(session)
    monkeypatch.setattr(usage_rollup_repository, "FOLD_GROUP_CAP", 1)
    monkeypatch.setattr(usage_service, "FOLD_GROUP_CAP", 1)
    monkeypatch.setattr(
        usage_service, "_SUMMARY_DIMENSIONS", {**usage_service._SUMMARY_DIMENSIONS, "user": 1, "api_key": 1}
    )

    window = UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=1))
    scope = UsageScope(workspaces={_WORKSPACE})

    async def summary() -> dict[str, Any]:
        result = await get_usage_service(UnitOfWork(session)).summary(
            window, scope, bucket="hour", dimensions=["user", "api_key"]
        )
        return result.model_dump()

    expected = await summary()
    await UsageRollupRepository(session).set_coverage(Coverage(_FIRST, _FIRST + 1))
    await session.commit()
    calls: list[tuple[str | None, int | None]] = []
    original = UsageLogRepository.groups

    async def spy(self: UsageLogRepository, *args: Any, **kwargs: Any) -> Any:
        calls.append((kwargs.get("dimension"), kwargs.get("limit")))
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(UsageLogRepository, "groups", spy)
    served = await summary()

    assert served == expected
    assert sorted(calls) == [("api_key", 1), ("user", 1)]


async def test_coverage_starts_unset_and_moves(session: AsyncSession) -> None:
    rollup = UsageRollupRepository(session)
    assert await rollup.coverage() is None
    await rollup.set_coverage(Coverage(10, 12))
    await rollup.set_coverage(Coverage(4, 13))
    assert await rollup.coverage() == Coverage(4, 13)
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
    await build(session)
    rollup = UsageRollupRepository(session)

    # Deleting the middle row without rebuilding its hour leaves the stale cell there,
    # so a rebuild of the span between the other two hours would be visible.
    await session.execute(delete(UsageLog).where(UsageLog.id == "b"))
    await rollup.rebuild_hours({_WORKSPACE: [hour, hour + 5]})
    await session.commit()

    assert {cell.hour for cell in (await session.execute(select(UsageHourly))).scalars()} == {hour, middle, hour + 5}


async def test_a_pre_1970_day_series_from_the_rollup_stays_on_1969_12_31(session: AsyncSession) -> None:
    session.add(usage_row("old", at=datetime(1969, 12, 31, 23, 30, tzinfo=UTC)))
    await session.commit()
    rollup = UsageRollupRepository(session)
    await rollup.rebuild(-2, 2)
    await session.commit()
    window = UsageFilters(
        start_date=datetime(1969, 12, 31, 22, 0, tzinfo=UTC),
        end_date=datetime(1970, 1, 1, 1, 0, tzinfo=UTC),
    )
    scope = UsageScope(workspaces={_WORKSPACE})

    async def summary() -> dict[str, Any]:
        result = await get_usage_service(UnitOfWork(session)).summary(window, scope, bucket="day", dimensions=["model"])
        return result.model_dump()

    expected = await summary()
    await rollup.set_coverage(Coverage(-2, 2))
    await session.commit()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(UsageLogRepository, "summary_aggregates", None)
        served = await summary()
    assert served == expected
    assert [point["bucket_start"] for point in served["series"] if point["requests"]] == ["1969-12-31T00:00:00Z"]


async def test_a_summary_with_non_utc_offsets_matches_the_rows(session: AsyncSession) -> None:
    session.add_all([make() for make in ROWS])
    await session.commit()
    await build(session)
    offset = timezone(timedelta(hours=2))
    window = UsageFilters(
        start_date=(_HOUR + timedelta(minutes=30)).astimezone(offset),
        end_date=(_HOUR + timedelta(hours=2, minutes=30)).astimezone(offset),
    )
    scope = UsageScope(workspaces={_WORKSPACE})

    async def summary() -> dict[str, Any]:
        result = await get_usage_service(UnitOfWork(session)).summary(
            window, scope, bucket="hour", dimensions=["model", "provider"]
        )
        dumped = result.model_dump()
        dumped["totals"]["avg_latency_ms"] = pytest.approx(dumped["totals"]["avg_latency_ms"])
        return dumped

    expected = await summary()
    await UsageRollupRepository(session).set_coverage(Coverage(_FIRST, _FIRST + 6))
    await session.commit()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(UsageLogRepository, "summary_aggregates", None)
        assert await summary() == expected


async def test_user_aliases_batches_lookups(session: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(users_repository, "_ALIASES_BATCH", 2)
    users = [User(user_id=f"u-{i}", alias=f"User {i}") for i in range(5)]
    session.add_all(users)
    await session.commit()

    async with UnitOfWork(session) as uow:
        got = await users_repository.UserAccessRepository(uow).aliases({u.user_id for u in users} | {"missing"})
    assert got == {f"u-{i}": f"User {i}" for i in range(5)}
