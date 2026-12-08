"""Filtering and grouping usage by a tag key, whatever characters the key holds.

``tags`` is a JSON document, and a tag key is any string of 1 to 64 characters,
so a key can hold a dot, a double quote, a space or a dollar sign. Reading one
compiles a JSON path from the key, and both backends' stock form splices it in
as a bare string: the dot then reads a nested member and the quote ends the
member early, so the query names a tag nobody asked for or fails outright. Every
key below must still select the rows that carry it, and group them under its own
name.

This is the SQLite half, and the one that fails without the fix.
``tests/integration/test_usage_repository_filters.py`` runs the same keys
against Postgres, whose path syntax differs.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageLog
from gateway.repositories.usage_and_telemetry.usage_log_repository import (
    UsageFilters,
    UsageLogRepository,
    UsageScope,
)

pytestmark = pytest.mark.asyncio

_WORKSPACE = uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
_WHEN = datetime(2026, 6, 1, tzinfo=UTC)

# The plain key comes last, so a failure names the character that broke the path
# rather than the ordinary key every path reads.
_KEYS = ("team.eu", 'team"eu', "team eu", "team$eu", "team")

# ``nested`` is what an unescaped ``team.eu`` reads, a ``team`` member inside a
# ``team`` object.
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
