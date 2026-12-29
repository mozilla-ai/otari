"""A usage summary read from the hourly rollup answers exactly as one summed from the usage log.

Every summary here is asked twice: as served, and with the rollup's coverage hidden, which
sums only the usage log, as a deployment does before the worker's first pass.
"""

import random
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps.api_keys import get_api_key_service
from gateway.api.deps.organizations import get_user_access
from gateway.api.deps.usage_and_telemetry import get_usage_service
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageHourly, UsageLog
from gateway.models.users import User
from gateway.repositories.usage_and_telemetry import (
    Coverage,
    MemoryProviderCallRepository,
    TaskBudgetRepository,
    TaskContextRepository,
    UsageFilters,
    UsageLogRepository,
    UsageRollupRepository,
    UsageScope,
    usage_rollup_repository,
)
from gateway.repositories.usage_and_telemetry.usage_log_repository import HOUR_S, hour_of
from gateway.schemas.usage_and_telemetry import SummaryDimension, UsageSummary
from gateway.services.usage_and_telemetry import UsageService
from gateway.services.usage_and_telemetry import _service as usage_service_module

pytestmark = pytest.mark.asyncio

_HOUR = datetime(2026, 6, 1, 10, tzinfo=UTC)
_FIRST = int(_HOUR.timestamp()) // HOUR_S
_HOURS = 48
_USERS = ["user-a", "user-b", "user-c", "user-gone"]
_KEYS = ["key-a", "key-b", "key-gone"]
_MODELS = ["gpt-a", "gpt-b", "claude-c", "llama-d"]
_PROVIDERS = ["openai", "anthropic", "together", None]
_SOURCES = ["otari", "claude_code", "codex"]
_ENDPOINTS = ["/v1/chat/completions", "/v1/messages", "/v1/responses"]
_CELL_DIMENSIONS: list[SummaryDimension] = ["model", "user", "api_key", "source", "endpoint", "provider", "status_code"]


@dataclass(frozen=True)
class World:
    workspaces: tuple[uuid.UUID, uuid.UUID]


class _Counted(UsageRollupRepository):
    """Counts the summaries answered from cells, so a test can tell the rollup was read at all."""

    reads = 0

    async def summary_aggregates(self, *args: Any, **kwargs: Any) -> Any:
        type(self).reads += 1
        return await super().summary_aggregates(*args, **kwargs)


class _Uncovered(UsageRollupRepository):
    async def coverage(self) -> Coverage | None:
        return None


def _service(db: AsyncSession, rollup: type[UsageRollupRepository]) -> UsageService:
    uow = UnitOfWork(db)
    return UsageService(
        uow,
        UsageLogRepository(uow),
        TaskContextRepository(uow),
        TaskBudgetRepository(uow),
        rollup=rollup(uow),
        keys=get_api_key_service(uow),
        users=get_user_access(uow),
        memory_provider_calls=MemoryProviderCallRepository(uow),
    )


def comparable(result: UsageSummary) -> dict[str, Any]:
    dumped = result.model_dump()
    latency = dumped["totals"].pop("avg_latency_ms")
    dumped["totals"]["avg_latency_ms"] = None if latency is None else pytest.approx(latency)
    # Groups of equal spend, and status codes of equal count, come back in no particular order from either read.
    for name, value in dumped.items():
        if name.startswith("by_"):
            dumped[name] = sorted(value, key=lambda row: (-row["cost"], str(row.get("key"))))
    dumped["errors_by_status_code"].sort(key=lambda row: (-row["requests"], str(row["status_code"])))
    return dumped


async def both(
    db: AsyncSession,
    filters: UsageFilters,
    scope: UsageScope,
    *,
    bucket: Any = "hour",
    dimensions: list[SummaryDimension] | None = _CELL_DIMENSIONS,
    include_series: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """The summary as served and as summed from the rows, and whether the served one read cells."""
    before = _Counted.reads
    served = await _service(db, _Counted).summary(
        filters, scope, bucket=bucket, dimensions=dimensions, include_series=include_series
    )
    rows = await _service(db, _Uncovered).summary(
        filters, scope, bucket=bucket, dimensions=dimensions, include_series=include_series
    )
    return comparable(served), comparable(rows), _Counted.reads > before


def random_row(rng: random.Random, number: int, workspaces: tuple[uuid.UUID, uuid.UUID]) -> UsageLog:
    """A row anywhere in the hours, varied in every column a cell is keyed or summed by."""
    at = _HOUR + timedelta(minutes=rng.randrange(_HOURS * 60), seconds=rng.randrange(60))
    edge = rng.random()
    if edge < 0.05:
        at = at.replace(minute=0, second=0, microsecond=0)
    elif edge < 0.1:
        at = at.replace(minute=59, second=59, microsecond=999_999)
    status = rng.choices(["success", "error", "absorbed"], weights=[8, 2, 1])[0]
    prompt, completion = rng.randrange(1, 5000), rng.randrange(0, 2000)
    cache_read = rng.choice([None, 0, rng.randrange(1, 3000)])
    metered = rng.random() < 0.4
    return UsageLog(
        id=f"row-{number}",
        timestamp=at,
        workspace_id=rng.choice(workspaces),
        user_id=rng.choice([*_USERS, None]),
        api_key_id=rng.choice([*_KEYS, None]),
        model=rng.choice(_MODELS),
        provider=rng.choice(_PROVIDERS),
        endpoint=rng.choice(_ENDPOINTS),
        source=rng.choice(_SOURCES),
        status=status,
        status_code=rng.choice([429, 500, 502, None]) if status == "error" else None,
        latency_ms=rng.choice([None, rng.randrange(20, 30_000)]),
        counts_toward_budget=rng.random() < 0.9,
        deployment_paid=rng.random() < 0.15,
        request_group_id=f"group-{number}",
        cost=rng.choice([None, Decimal(rng.randrange(0, 5_000_000)) / Decimal(1_000_000)]),
        deployment_paid_cost=rng.choice([None, Decimal(rng.randrange(0, 900_000)) / Decimal(1_000_000)]),
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        cache_read_tokens=cache_read,
        cache_write_tokens=rng.choice([None, rng.randrange(0, 1000)]),
        cache_write_1h_tokens=rng.choice([None, rng.randrange(0, 500)]),
        reasoning_tokens=rng.choice([None, rng.randrange(0, 4000)]),
        billing_meters=(
            {
                "total_input_tokens": prompt + (cache_read or 0),
                "completion_tokens": completion,
                "cache_read_tokens": cache_read or 0,
                "cache_write_tokens": rng.randrange(0, 1000),
            }
            if metered
            else None
        ),
    )


def random_window(rng: random.Random) -> tuple[datetime, datetime]:
    start = _HOUR + timedelta(minutes=rng.randrange(-90, _HOURS * 60), seconds=rng.randrange(60))
    end = start + timedelta(minutes=rng.randrange(1, (_HOURS + 4) * 60))
    if rng.random() < 0.3:
        start = start.replace(minute=0, second=0)
    if rng.random() < 0.3:
        end = max(end.replace(minute=0, second=0), start + timedelta(hours=1))
    return start, end


def random_filters(rng: random.Random, world: World) -> dict[str, Any]:
    pools: dict[str, Any] = {
        "user_id": lambda: rng.sample(_USERS, rng.randint(1, 2)),
        "api_key_id": lambda: rng.sample(_KEYS, rng.randint(1, 2)),
        "model": lambda: rng.sample(_MODELS, rng.randint(1, 2)),
        "status": lambda: rng.choice(["success", "error", "absorbed"]),
        "status_code": lambda: rng.choice([429, 500]),
        "provider": lambda: rng.choice(_PROVIDERS[:-1]),
        "source": lambda: rng.choice(_SOURCES),
        "endpoint": lambda: rng.choice(_ENDPOINTS),
        "counts_toward_budget": lambda: rng.random() < 0.5,
        "deployment_paid": lambda: rng.random() < 0.5,
        "workspace_id": lambda: rng.choice(world.workspaces),
    }
    return {name: make() for name, make in pools.items() if rng.random() < 0.15}


def random_scope(rng: random.Random, world: World) -> UsageScope:
    first, second = world.workspaces
    return rng.choice(
        [
            UsageScope(workspaces={first}),
            UsageScope(workspaces={first, second}),
            UsageScope(workspaces={first, second}, api_key_id=rng.choice(_KEYS)),
            # A member who manages one workspace reads all of it and only their own rows in the other.
            UsageScope(workspaces={first, second}, reader_id=rng.choice(_USERS), managed_workspaces=frozenset({first})),
            UsageScope(workspaces={first}, reader_id=rng.choice(_USERS)),
        ]
    )


async def refresh_until_covered(db: AsyncSession, now: datetime) -> Coverage:
    """Run the worker's passes until the backfill reaches the oldest row."""
    reached: int | None = None
    while True:
        await get_usage_service(UnitOfWork(db)).refresh_rollup(
            now=now, settle=timedelta(minutes=5), recent_hours=6, backfill_hours=12
        )
        coverage = await UsageRollupRepository(db).coverage()
        assert coverage is not None
        if coverage.from_hour == reached:
            return coverage
        reached = coverage.from_hour


@pytest_asyncio.fixture
async def world(async_db: AsyncSession) -> World:
    organization = Organization(name="Rollup", slug=f"rollup-{uuid.uuid4().hex[:8]}")
    async_db.add(organization)
    await async_db.flush()
    workspaces = (
        Workspace(name="Rollup", organization_id=organization.id),
        Workspace(name="Rollup 2", organization_id=organization.id),
    )
    async_db.add_all([*workspaces, *(User(user_id=user) for user in _USERS)])
    await async_db.flush()
    async_db.add_all(
        APIKey(id=key, key_hash=uuid.uuid4().hex, workspace_id=workspaces[0].id, key_name=key) for key in _KEYS
    )
    await async_db.commit()
    return World(workspaces=(workspaces[0].id, workspaces[1].id))


@pytest.mark.parametrize("seed", [1, 2, 3])
async def test_random_summaries_read_from_the_rollup_answer_as_the_rows_do(
    async_db: AsyncSession, world: World, seed: int
) -> None:
    rng = random.Random(seed)
    async_db.add_all(random_row(rng, number, world.workspaces) for number in range(3000))
    await async_db.commit()
    # Built up to hour 40 of 48, so the hours after it are read from the rows.
    coverage = await refresh_until_covered(async_db, now=_HOUR + timedelta(hours=40, minutes=10))
    assert coverage == Coverage(_FIRST, _FIRST + 40)
    # Cells keep deleted user and key ids where their rows lose them.
    await async_db.delete(await async_db.get(APIKey, "key-gone"))
    await async_db.delete(await async_db.get(User, "user-gone"))
    await async_db.commit()

    from_cells = 0
    for asked in range(150):
        start, end = random_window(rng)
        filters = UsageFilters(start_date=start, end_date=end, **random_filters(rng, world))
        scope = random_scope(rng, world)
        dimensions: list[SummaryDimension] = rng.choice(
            [_CELL_DIMENSIONS, rng.sample(_CELL_DIMENSIONS, rng.randint(1, 4)), [], ["model", "tool"]]
        )
        served, rows, cells = await both(
            async_db,
            filters,
            scope,
            bucket=rng.choice(["hour", "day"]),
            dimensions=dimensions,
            include_series=rng.random() < 0.8,
        )
        assert served == rows, f"seed {seed}, summary {asked}: {filters} {scope} {dimensions}"
        from_cells += cells
    # A run whose summaries all fell back to the rows would prove nothing.
    assert from_cells >= 40


async def test_groups_past_the_cap_fold_into_other_as_the_rows_do(async_db: AsyncSession, world: World) -> None:
    async_db.add_all(
        UsageLog(
            id=f"row-{number}",
            timestamp=_HOUR + timedelta(hours=1, minutes=number % 60),
            workspace_id=world.workspaces[0],
            model=f"model-{number:03}",
            endpoint=_ENDPOINTS[0],
            status="success",
            counts_toward_budget=True,
            request_group_id=f"group-{number}",
            cost=Decimal(number + 1) / Decimal(1000),
            prompt_tokens=number,
            completion_tokens=1,
            total_tokens=number + 1,
        )
        for number in range(130)
    )
    await async_db.commit()
    await refresh_until_covered(async_db, now=_HOUR + timedelta(hours=4))

    filters = UsageFilters(start_date=_HOUR + timedelta(minutes=30), end_date=_HOUR + timedelta(hours=3))
    served, rows, cells = await both(async_db, filters, UsageScope(workspaces={world.workspaces[0]}))
    assert cells
    assert served == rows
    assert len(served["by_model"]) == 101


@pytest.mark.parametrize(
    "fields",
    [
        {"tags": {"team": ["a"]}},
        {"source_label": "s"},
        {"priced": True},
        {"tool": "web_search"},
        {"request_group_id": ["group-1"]},
        {"api_key_id": ["key-gone"]},
        {"user_id": ["user-gone"]},
        {"provider": ""},
        {"status_code": 0},
        {"endpoint": ""},
        {"model": [""]},
        {"end_date": _HOUR + timedelta(minutes=50)},
    ],
)
async def test_what_cells_cannot_answer_reads_the_rows(
    async_db: AsyncSession, world: World, fields: dict[str, Any]
) -> None:
    rng = random.Random(0)
    async_db.add_all(random_row(rng, number, world.workspaces) for number in range(300))
    await async_db.commit()
    await refresh_until_covered(async_db, now=_HOUR + timedelta(hours=_HOURS + 1))
    await async_db.delete(await async_db.get(APIKey, "key-gone"))
    await async_db.delete(await async_db.get(User, "user-gone"))
    await async_db.commit()

    window = {"start_date": _HOUR + timedelta(minutes=10), "end_date": _HOUR + timedelta(hours=20)} | fields
    served, rows, cells = await both(async_db, UsageFilters(**window), UsageScope(workspaces=set(world.workspaces)))
    assert not cells
    assert served == rows


async def test_a_source_label_breakdown_reads_the_rows(async_db: AsyncSession, world: World) -> None:
    rng = random.Random(0)
    async_db.add_all(random_row(rng, number, world.workspaces) for number in range(100))
    await async_db.commit()
    await refresh_until_covered(async_db, now=_HOUR + timedelta(hours=_HOURS + 1))

    filters = UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=_HOURS))
    served, rows, cells = await both(
        async_db, filters, UsageScope(workspaces=set(world.workspaces)), dimensions=["model", "source_label"]
    )
    assert not cells
    assert served["totals"]["request_count"] > 0
    assert served == rows


async def test_a_deleted_reader_scope_reads_the_rows(async_db: AsyncSession, world: World) -> None:
    rng = random.Random(0)
    rows_to_add = [random_row(rng, number, world.workspaces) for number in range(100)]
    assert any(row.user_id == "user-gone" for row in rows_to_add)
    async_db.add_all(rows_to_add)
    await async_db.commit()
    await refresh_until_covered(async_db, now=_HOUR + timedelta(hours=_HOURS + 1))
    await async_db.delete(await async_db.get(User, "user-gone"))
    await async_db.commit()

    filters = UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=_HOURS))
    served, rows, cells = await both(
        async_db, filters, UsageScope(workspaces=set(world.workspaces), reader_id="user-gone")
    )
    assert not cells
    assert served == rows


async def test_a_stale_coverage_tail_reads_the_rows(async_db: AsyncSession, world: World) -> None:
    rng = random.Random(0)
    async_db.add_all(random_row(rng, number, world.workspaces) for number in range(300))
    await async_db.commit()
    rollup = UsageRollupRepository(async_db)
    await rollup.rebuild(_FIRST, _FIRST + 3)
    await rollup.set_coverage(Coverage(_FIRST, _FIRST + 3))
    await async_db.commit()

    filters = UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=10))
    served, rows, cells = await both(async_db, filters, UsageScope(workspaces=set(world.workspaces)))
    assert not cells
    assert served["totals"]["request_count"] > 0
    assert served == rows


async def test_a_future_end_date_still_reads_cells(async_db: AsyncSession, world: World) -> None:
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    rng = random.Random(0)
    rows_to_add = [random_row(rng, number, world.workspaces) for number in range(10)]
    for index, row in enumerate(rows_to_add):
        row.timestamp = now - timedelta(hours=1 + (index % 5), minutes=15)
    async_db.add_all(rows_to_add)
    await async_db.commit()
    current_hour = hour_of(now)
    rollup = UsageRollupRepository(async_db)
    await rollup.rebuild(current_hour - 6, current_hour)
    await rollup.set_coverage(Coverage(current_hour - 6, current_hour))
    await async_db.commit()

    filters = UsageFilters(start_date=now - timedelta(hours=6), end_date=now + timedelta(days=30))
    served, rows, cells = await both(async_db, filters, UsageScope(workspaces=set(world.workspaces)))
    assert cells
    assert served == rows


async def test_a_window_starting_before_the_coverage_reads_the_rows(async_db: AsyncSession, world: World) -> None:
    rng = random.Random(0)
    async_db.add_all(random_row(rng, number, world.workspaces) for number in range(300))
    await async_db.commit()
    rollup = UsageRollupRepository(async_db)
    await rollup.rebuild(_FIRST + 2, _FIRST + 10)
    await rollup.set_coverage(Coverage(_FIRST + 2, _FIRST + 10))
    await async_db.commit()

    filters = UsageFilters(start_date=_HOUR + timedelta(hours=1), end_date=_HOUR + timedelta(hours=8))
    served, rows, cells = await both(async_db, filters, UsageScope(workspaces=set(world.workspaces)))
    assert not cells
    assert served["totals"]["request_count"] > 0
    assert served == rows


async def test_cells_past_the_coverage_are_not_read(async_db: AsyncSession, world: World) -> None:
    rng = random.Random(0)
    async_db.add_all(random_row(rng, number, world.workspaces) for number in range(300))
    await async_db.commit()
    rollup = UsageRollupRepository(async_db)
    await rollup.rebuild(_FIRST, _FIRST + 10)
    await rollup.set_coverage(Coverage(_FIRST, _FIRST + 5))
    # Whatever a cell past the coverage holds, the rows answer for its hour.
    updated = await async_db.execute(update(UsageHourly).where(UsageHourly.hour >= _FIRST + 5).values(cost=999))
    assert (updated.rowcount or 0) > 0  # type: ignore[attr-defined]
    await async_db.commit()

    filters = UsageFilters(start_date=_HOUR + timedelta(minutes=30), end_date=_HOUR + timedelta(hours=9))
    served, rows, cells = await both(async_db, filters, UsageScope(workspaces=set(world.workspaces)))
    assert cells
    assert served["totals"]["request_count"] > 0
    assert served == rows


async def test_over_cap_user_breakdown_falls_back_to_rows(
    async_db: AsyncSession, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(usage_rollup_repository, "FOLD_GROUP_CAP", 2)
    monkeypatch.setattr(usage_service_module, "FOLD_GROUP_CAP", 2)
    async_db.add_all(
        UsageLog(
            id=f"user-{index}",
            timestamp=_HOUR + timedelta(hours=1, minutes=index),
            workspace_id=world.workspaces[0],
            user_id=user_id,
            model=_MODELS[0],
            endpoint=_ENDPOINTS[0],
            status="success",
            counts_toward_budget=True,
            request_group_id=f"group-user-{index}",
            cost=Decimal(index + 1) / Decimal(100),
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )
        for index, user_id in enumerate(_USERS)
    )
    await async_db.commit()
    await refresh_until_covered(async_db, now=_HOUR + timedelta(hours=4))
    await async_db.delete(await async_db.get(User, "user-gone"))
    await async_db.commit()

    filters = UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=3))
    served, rows, cells = await both(
        async_db, filters, UsageScope(workspaces={world.workspaces[0]}), dimensions=["model", "user"]
    )
    assert cells
    assert served["totals"]["request_count"] > 0
    assert served == rows


async def test_empty_model_string_is_not_decoded_as_none(async_db: AsyncSession, world: World) -> None:
    async_db.add(
        UsageLog(
            id="empty-model",
            timestamp=_HOUR + timedelta(hours=1),
            workspace_id=world.workspaces[0],
            model="",
            endpoint=_ENDPOINTS[0],
            status="success",
            counts_toward_budget=True,
            request_group_id="empty-model",
            cost=Decimal("0.01"),
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
        )
    )
    await async_db.commit()
    rollup = UsageRollupRepository(async_db)
    await rollup.rebuild(_FIRST, _FIRST + 4)
    await rollup.set_coverage(Coverage(_FIRST, _FIRST + 4))
    await async_db.commit()

    filters = UsageFilters(start_date=_HOUR, end_date=_HOUR + timedelta(hours=3))
    served, rows, cells = await both(
        async_db, filters, UsageScope(workspaces={world.workspaces[0]}), dimensions=["model"]
    )
    assert cells
    assert served == rows
    assert [row["key"] for row in served["by_model"]] == [""]
