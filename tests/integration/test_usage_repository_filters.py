"""The Postgres half of reading a usage tag by a key holding a special character.

``tags`` is a JSON document, and a tag key is any string of 1 to 64 characters,
so a key can hold a dot, a double quote, a space or a dollar sign. Reading one
compiles a JSON path from the key, and a key spliced into that path unescaped
names a different member or fails to parse. This pins what every key must do on
Postgres: select the rows that carry it, and group them under its own name.

Postgres reads this column as ``json`` and takes a key through ``->>``, which
already handled the keys below, so this is a guard rather than a reproduction.
The SQLite half, in ``tests/unit/test_usage_repository_filters_sqlite.py``,
fails without the escape this shares a shape with.
"""

import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageLog
from gateway.repositories.usage_and_telemetry.usage_log_repository import (
    UsageFilters,
    UsageLogRepository,
    UsageScope,
)

pytestmark = pytest.mark.asyncio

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


def _row(row_id: str, workspace_id: uuid.UUID, tags: dict[str, object]) -> UsageLog:
    return UsageLog(
        id=row_id,
        timestamp=_WHEN,
        workspace_id=workspace_id,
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


@pytest.fixture
def workspace(db_session_factory: Callable[[], Session]) -> uuid.UUID:
    """A workspace for the rows to belong to; Postgres enforces the foreign key."""
    session = db_session_factory()
    try:
        organization = Organization(name="Tags", slug=f"tags-{uuid.uuid4().hex[:8]}")
        session.add(organization)
        session.flush()
        workspace = Workspace(name=f"Tags {uuid.uuid4().hex[:8]}", organization_id=organization.id)
        session.add(workspace)
        session.commit()
        return workspace.id
    finally:
        session.close()


@pytest_asyncio.fixture
async def repo(async_db: AsyncSession) -> AsyncIterator[UsageLogRepository]:
    uow = UnitOfWork(async_db)
    repository = UsageLogRepository(uow)
    async with uow:
        yield repository


async def test_each_tag_key_filters_and_groups_its_own_rows(repo: UsageLogRepository, workspace: uuid.UUID) -> None:
    scope = UsageScope(workspaces={workspace})
    for row_id, tags in _ROWS.items():
        await repo.add(_row(row_id, workspace, tags))
    for key in _KEYS:
        rows = await repo.page(UsageFilters(tags={key: ["acme"]}), scope, skip=0, limit=10)
        assert {row.id for row in rows} == _carrying(key), key

        # Grouped by the same key, every row carrying it reads its value and no other
        # row does, so the group's spend is the rows the filter above selected.
        groups = await repo.groups(UsageFilters(), scope, tag_key=key, limit=None)
        assert {group.key: group.requests for group in groups}.get("acme") == len(_carrying(key)), key
