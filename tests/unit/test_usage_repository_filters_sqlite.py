"""A tag key may hold a double quote, which would end a compiled JSON path's member early and make
SQLite reject the query.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy import create_mock_engine, select
from sqlalchemy.engine import Dialect
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageLog
from gateway.repositories.usage_and_telemetry.usage_log_repository import (
    UsageFilters,
    UsageLogRepository,
    UsageScope,
    usage_conditions,
)
from gateway.services.usage_admin_service import UsageSelection, _selection_conditions

pytestmark = pytest.mark.asyncio

_WORKSPACE = uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
_WHEN = datetime(2026, 6, 1, tzinfo=UTC)

_KEYS = ('team"eu', "team.eu", "team eu", "team$eu", "team")

# ``nested`` is a ``team`` member inside a ``team`` object, which a path that read
# the dot as a separator would take for the ``team.eu`` key.
_ROWS: dict[str, dict[str, object]] = {
    "plain": {"team": "acme"},
    "nested": {"team": {"eu": "acme"}},
    "dotted": {"team.eu": "acme"},
    "quoted": {'team"eu': "acme"},
    "spaced": {"team eu": "acme"},
    "dollar": {"team$eu": "acme"},
    "other": {"team": "globex"},
}


def _row(row_id: str, tags: dict[str, object]) -> UsageLog:
    return UsageLog(
        id=row_id,
        timestamp=_WHEN,
        workspace_id=_WORKSPACE,
        user_id=None,
        model="m",
        endpoint="/v1/chat/completions",
        status="success",
        latency_ms=10,
        counts_toward_budget=True,
        request_group_id=row_id,
        cost=Decimal("1.00"),
        tags=tags,
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
    )


def _carrying(key: str) -> set[str]:
    return {row_id for row_id, tags in _ROWS.items() if tags.get(key) == "acme"}


@pytest_asyncio.fixture
async def repo() -> AsyncIterator[UsageLogRepository]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            repository = UsageLogRepository(uow)
            async with uow:
                yield repository

    finally:
        await engine.dispose()


async def test_each_tag_key_filters_and_groups_its_own_rows(repo: UsageLogRepository) -> None:
    scope = UsageScope(workspaces={_WORKSPACE})
    for row_id, tags in _ROWS.items():
        await repo.add(_row(row_id, tags))
    for key in _KEYS:
        rows = await repo.page(UsageFilters(tags={key: ["acme"]}), scope, skip=0, limit=10)
        assert {row.id for row in rows} == _carrying(key), key

        groups = await repo.groups(UsageFilters(), scope, tag_key=key, limit=None)
        assert {"acme": len(_carrying(key))}.items() <= {group.key: group.requests for group in groups}.items(), key


async def test_tool_filters_handle_missing_and_null_namespaces(repo: UsageLogRepository) -> None:
    scope = UsageScope(workspaces={_WORKSPACE})
    for name, tools in (("null", None), ("mcp", {"custom": {"billed": 1}}), ("fetch", {"web_fetch": {"billed": 2}})):
        row = _row(name, {})
        row.billing_meters = {"tools": tools}
        await repo.add(row)
    await repo.add(_row("missing", {}))

    assert await repo.count_matching(UsageFilters(tool="any"), scope) == 2
    assert await repo.count_matching(UsageFilters(tool="web_fetch"), scope) == 1
    assert await repo.count_matching(UsageFilters(tool="code_execution"), scope) == 0
    assert [(row.tool, row.calls) for row in await repo.tool_usage(UsageFilters(), scope)] == [("web_fetch", 2)]


def _dialect_of(name: str) -> Dialect:
    return create_mock_engine("sqlite://" if name == "sqlite" else "postgresql://", None).dialect


def _sql(condition: object, dialect: Dialect) -> str:
    return str(condition.compile(dialect=dialect))  # type: ignore[attr-defined]


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql"])
def test_the_key_reaches_neither_dialect_as_sql_text(dialect: str) -> None:
    key = 'team"eu\\back'
    engine = _dialect_of(dialect)
    conditions = usage_conditions(UsageFilters(tags={key: ["acme"]}), UsageScope(workspaces={_WORKSPACE}), dialect)
    assert not any(key in _sql(condition, engine) for condition in conditions)
    assert any(key in bound.values() for condition in conditions if (bound := _bound(condition, engine)))


def _bound(condition: object, dialect: Dialect) -> dict[str, object]:
    return dict(condition.compile(dialect=dialect).params)  # type: ignore[attr-defined]


async def test_offset_bounds_select_the_instants_they_name(repo: UsageLogRepository) -> None:
    """Rows either side of each bound, asked for in an offset that moves the wall clock past them."""
    scope = UsageScope(workspaces={_WORKSPACE})
    start = datetime(2026, 5, 31, 22, tzinfo=UTC)
    end = start + timedelta(hours=1)
    for row_id, at in (
        ("before", start - timedelta(minutes=1)),
        ("first", start),
        ("inside", start + timedelta(minutes=30)),
        ("at-end", end),
    ):
        row = _row(row_id, {})
        row.timestamp, row.source, row.counts_toward_budget = at, "claude_code", False
        await repo.add(row)

    for hours in (2, -7):
        offset = timezone(timedelta(hours=hours))
        filters = UsageFilters(start_date=start.astimezone(offset), end_date=end.astimezone(offset))
        listed = await repo.page(filters, scope, skip=0, limit=10)
        assert [row.id for row in listed] == ["inside", "first"], hours
        assert await repo.count_matching(filters, scope) == 2, hours
        selection = UsageSelection(by_filter=True, start_date=filters.start_date, end_date=filters.end_date)
        selected = await repo.db.execute(
            select(UsageLog.id).where(*_selection_conditions(selection, workspace_ids={_WORKSPACE}))
        )
        assert set(selected.scalars()) == {"first", "inside"}, hours
