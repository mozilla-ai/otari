"""Filtering and grouping usage by a tag key holding a double quote.

``tags`` is a JSON document, and a tag key is any string of 1 to 64 characters,
so a key can hold a double quote. Reading one compiles a JSON path from the key,
and the quote ends the path's member early, so SQLite rejects the whole query:
filtering or grouping usage by such a key raised a ``bad JSON path`` database
error rather than reading its rows. The key is read from the object's own
members now, so it selects the rows that carry it and groups them under its own
name.

Every key below must behave, and those without a quote already did.
``tests/integration/test_usage_repository_filters.py`` runs the same keys
against Postgres.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy import create_mock_engine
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

pytestmark = pytest.mark.asyncio

_WORKSPACE = uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
_WHEN = datetime(2026, 6, 1, tzinfo=UTC)

# The quoted key first: it is the one that broke, so a failure names it.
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
    """The rows whose ``key`` reads ``acme``, which is what the filter below asks for."""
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

        # Grouped by the same key, every row carrying it reads its value and no other
        # row does, so the group's spend is the rows the filter above selected.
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
    """The dialect the repository would compile for, without a driver engine."""
    return create_mock_engine("sqlite://" if name == "sqlite" else "postgresql://", None).dialect


def _sql(condition: object, dialect: Dialect) -> str:
    """A condition compiled for one engine, as the statement it would run."""
    return str(condition.compile(dialect=dialect))  # type: ignore[attr-defined]


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql"])
def test_the_key_reaches_neither_dialect_as_sql_text(dialect: str) -> None:
    """A key is compared, not parsed: no quote, path member or its escape enters the statement."""
    key = 'team"eu\\back'
    engine = _dialect_of(dialect)
    conditions = usage_conditions(UsageFilters(tags={key: ["acme"]}), UsageScope(workspaces={_WORKSPACE}), dialect)
    assert not any(key in _sql(condition, engine) for condition in conditions)
    assert any(key in bound.values() for condition in conditions if (bound := _bound(condition, engine)))


def _bound(condition: object, dialect: Dialect) -> dict[str, object]:
    """The values a condition binds, rather than writes into its text."""
    return dict(condition.compile(dialect=dialect).params)  # type: ignore[attr-defined]
