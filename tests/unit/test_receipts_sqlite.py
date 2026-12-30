"""Receipts on SQLite, the engine the OSS edition ships by default.

``tests/integration/test_receipts.py`` runs the same join against PostgreSQL.
The join carries a correlated subquery in its ``ON`` clause and compares stored
timestamps, both of which the two engines could read differently.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.usage import UsageLog
from gateway.repositories.usage_and_telemetry import (
    TaskBudgetRepository,
    TaskContextRepository,
    UsageFilters,
    UsageLogRepository,
    UsageScope,
)
from gateway.services.usage_and_telemetry import resolve_window

pytestmark = pytest.mark.asyncio

_WORKSPACE = uuid.UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
_T0 = datetime(2026, 6, 1, 12, tzinfo=UTC)
_SCOPE = UsageScope(workspaces={_WORKSPACE})


def _at(minutes: int) -> datetime:
    return _T0 + timedelta(minutes=minutes)


def _row(minutes: int, cost: str, trace_id: str = "s-one") -> UsageLog:
    return UsageLog(
        id=str(uuid.uuid4()),
        timestamp=_at(minutes),
        workspace_id=_WORKSPACE,
        model="m",
        endpoint="/v1/messages",
        source="gateway",
        source_label=trace_id,
        status="success",
        cost=Decimal(cost),
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
    )


@pytest_asyncio.fixture
async def repos() -> AsyncIterator[tuple[UsageLogRepository, TaskContextRepository]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            async with uow:
                yield UsageLogRepository(uow), TaskContextRepository(uow)
    finally:
        await engine.dispose()


async def _report(contexts: TaskContextRepository, minutes: int, branch: str, trace_id: str = "s-one") -> None:
    await contexts.insert_absent(
        workspace_id=_WORKSPACE, trace_id=trace_id, observed_at=_at(minutes), user_id=None, repo="otari", branch=branch
    )


async def test_a_row_goes_to_the_newest_context_at_or_before_it_else_the_first(
    repos: tuple[UsageLogRepository, TaskContextRepository],
) -> None:
    usage, contexts = repos
    await _report(contexts, 10, "fix/login")
    await _report(contexts, 30, "main")
    for minutes, cost in ((5, "1.00"), (20, "2.00"), (30, "0.25"), (40, "0.50")):
        await usage.add(_row(minutes, cost))
    await usage.add(_row(20, "100", trace_id="s-silent"))

    rows = await contexts.receipts(UsageFilters(), _SCOPE, limit=10)

    assert [(row.branch, row.cost, row.requests, row.sessions) for row in rows] == [
        ("fix/login", Decimal("3.00"), 2, 1),
        ("main", Decimal("0.75"), 2, 1),
    ]
    sessions = await contexts.receipt_sessions(UsageFilters(), _SCOPE, repo="otari", branch="main", limit=10)
    assert [(row.trace_id, row.cost) for row in sessions] == [("s-one", Decimal("0.75"))]
    models = await contexts.receipt_models(UsageFilters(), _SCOPE, repo="otari", branch="fix/login", limit=10)
    assert models == [("m", Decimal("3.00"), 4, 2)]
    # The whole branch, whatever cap the two lists are read with.
    assert await contexts.receipt_totals(UsageFilters(), _SCOPE, repo="otari", branch="fix/login") == (
        Decimal("3.00"),
        4,
        2,
    )
    assert await contexts.receipt_totals(UsageFilters(), _SCOPE, repo="otari", branch="gone") is None
    assert [row.branch for row in await contexts.receipts(UsageFilters(), _SCOPE, skip=1, limit=10)] == ["main"]

    costs = await contexts.receipt_costs(UsageFilters(), _SCOPE, branches=[("otari", "main"), ("otari", "never-used")])
    assert costs == {("otari", "main"): Decimal("0.75")}


async def test_a_repeated_report_is_one_context(
    repos: tuple[UsageLogRepository, TaskContextRepository],
) -> None:
    _, contexts = repos
    await _report(contexts, 10, "fix/login")
    await _report(contexts, 10, "fix/login")
    await _report(contexts, 30, "main")

    assert await contexts.count_for_trace(_WORKSPACE, "s-one") == 2
    latest = await contexts.latest_at(_WORKSPACE, "s-one", _at(20))
    assert latest is not None
    assert latest.branch == "fix/login"


async def test_a_window_given_in_another_offset_is_read_in_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    start, end = resolve_window(
        datetime(2026, 6, 1, 13, 30, tzinfo=plus_two), datetime(2026, 6, 1, 14, 30, tzinfo=plus_two)
    )

    assert (start.isoformat(), end.isoformat()) == ("2026-06-01T11:30:00+00:00", "2026-06-01T12:30:00+00:00")


async def test_a_session_expires_whole_or_not_at_all(
    repos: tuple[UsageLogRepository, TaskContextRepository],
) -> None:
    _, contexts = repos
    await _report(contexts, 25, "fix/login", trace_id="s-live")
    await _report(contexts, 30, "main", trace_id="s-live")
    await _report(contexts, 5, "old-a", trace_id="s-dead")
    await _report(contexts, 40, "old-b", trace_id="s-dead")

    assert await contexts.delete_expired_sessions(_at(20)) == 2
    assert await contexts.count_for_trace(_WORKSPACE, "s-live") == 2
    assert await contexts.count_for_trace(_WORKSPACE, "s-dead") == 0


async def test_a_branch_with_only_an_absorbed_attempt_still_has_totals(
    repos: tuple[UsageLogRepository, TaskContextRepository],
) -> None:
    usage, contexts = repos
    await _report(contexts, 0, "fix/login")
    row = _row(5, "0.40")
    row.status = "absorbed"
    await usage.add(row)

    assert [(r.branch, r.requests) for r in await contexts.receipts(UsageFilters(), _SCOPE, limit=10)] == [
        ("fix/login", 0)
    ]
    assert await contexts.receipt_totals(UsageFilters(), _SCOPE, repo="otari", branch="fix/login") == (
        Decimal("0.40"),
        2,
        0,
    )


async def test_the_list_read_issues_one_query_however_many_tasks_there_are(
    repos: tuple[UsageLogRepository, TaskContextRepository],
) -> None:
    usage, contexts = repos
    bind = contexts.db.get_bind()
    sync_engine = getattr(bind, "sync_engine", bind)

    async def statements_for(tasks: int, offset: int) -> int:
        for index in range(offset, offset + tasks):
            trace_id = f"s-{index}"
            await _report(contexts, index, f"branch-{index}", trace_id=trace_id)
            await usage.add(_row(index + 1, "1.00", trace_id=trace_id))
        issued: list[str] = []

        def record(conn: object, cursor: object, statement: str, *args: object) -> None:
            issued.append(statement)

        event.listen(sync_engine, "before_cursor_execute", record)
        try:
            rows = await contexts.receipts(UsageFilters(), _SCOPE, limit=100)
        finally:
            event.remove(sync_engine, "before_cursor_execute", record)
        assert len(rows) == offset + tasks
        return len(issued)

    few = await statements_for(2, 0)
    many = await statements_for(30, 2)

    assert few == many == 1


@pytest_asyncio.fixture
async def budget_repos() -> AsyncIterator[tuple[UsageLogRepository, TaskContextRepository, TaskBudgetRepository]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            async with uow:
                yield UsageLogRepository(uow), TaskContextRepository(uow), TaskBudgetRepository(uow)
    finally:
        await engine.dispose()


async def test_receipts_of_one_repository_leave_the_others_out(
    budget_repos: tuple[UsageLogRepository, TaskContextRepository, TaskBudgetRepository],
) -> None:
    usage, contexts, _ = budget_repos
    for trace_id, repo, branch in (("s-a", "otari", "main"), ("s-b", "other", "main"), ("s-c", "otari", "fix")):
        await contexts.insert_absent(
            workspace_id=_WORKSPACE, trace_id=trace_id, observed_at=_at(0), user_id=None, repo=repo, branch=branch
        )
        await usage.add(_row(1, "1.00", trace_id=trace_id))

    rows = await contexts.receipts(UsageFilters(), _SCOPE, repo="otari", limit=10)

    assert sorted((row.repo, row.branch) for row in rows) == [("otari", "fix"), ("otari", "main")]
    assert len(await contexts.receipts(UsageFilters(), _SCOPE, limit=10)) == 3


async def test_the_workspace_a_user_last_reported_a_branch_in_is_the_newest_one_in_scope(
    budget_repos: tuple[UsageLogRepository, TaskContextRepository, TaskBudgetRepository],
) -> None:
    _, contexts, _ = budget_repos
    other = uuid.UUID("11111111-2222-4333-8444-555555555555")
    for workspace, trace_id, minutes, user in (
        (_WORKSPACE, "s-1", 0, "alice"),
        (other, "s-2", 10, "alice"),
        (_WORKSPACE, "s-3", 20, "bob"),
    ):
        await contexts.insert_absent(
            workspace_id=workspace, trace_id=trace_id, observed_at=_at(minutes), user_id=user, repo="otari", branch="b"
        )

    assert await contexts.latest_workspace(None, "alice", "otari", "b") == other
    assert await contexts.latest_workspace({_WORKSPACE}, "alice", "otari", "b") == _WORKSPACE
    assert await contexts.latest_workspace(None, "alice", "otari", "unreported") is None
    assert await contexts.latest_workspace(None, "carol", "otari", "b") is None
    assert await contexts.latest_workspace(set(), "alice", "otari", "b") is None


async def test_a_budget_is_put_read_replaced_and_removed_per_user_and_branch(
    budget_repos: tuple[UsageLogRepository, TaskContextRepository, TaskBudgetRepository],
) -> None:
    _, _, budgets = budget_repos

    await budgets.put(_WORKSPACE, "alice", "otari", "b", Decimal("5"))
    await budgets.put(_WORKSPACE, "alice", "otari", "b", Decimal("7.25"))
    await budgets.put(_WORKSPACE, "bob", "otari", "b", Decimal("1"))

    assert await budgets.limit(_WORKSPACE, "alice", "otari", "b") == Decimal("7.25")
    assert await budgets.limit(_WORKSPACE, "bob", "otari", "b") == Decimal("1")
    assert await budgets.limit(_WORKSPACE, "alice", "otari", "other") is None

    await budgets.remove(_WORKSPACE, "alice", "otari", "b")
    await budgets.remove(_WORKSPACE, "alice", "otari", "never-set")

    assert await budgets.limit(_WORKSPACE, "alice", "otari", "b") is None
    assert await budgets.limit(_WORKSPACE, "bob", "otari", "b") == Decimal("1")


async def test_a_users_budgets_are_listed_across_workspaces_and_the_newest_wins_a_shared_branch(
    budget_repos: tuple[UsageLogRepository, TaskContextRepository, TaskBudgetRepository],
) -> None:
    _, _, budgets = budget_repos
    other = uuid.UUID("11111111-2222-4333-8444-555555555555")
    await budgets.put(_WORKSPACE, "alice", "otari", "shared", Decimal("1"))
    await budgets.put(other, "alice", "otari", "shared", Decimal("2"))
    await budgets.put(_WORKSPACE, "alice", "otari", "only", Decimal("3"))
    await budgets.put(_WORKSPACE, "bob", "otari", "bobs", Decimal("4"))

    assert await budgets.limits_of(None, "alice") == {
        ("otari", "shared"): Decimal("2"),
        ("otari", "only"): Decimal("3"),
    }
    assert await budgets.limits_of({_WORKSPACE}, "alice") == {
        ("otari", "shared"): Decimal("1"),
        ("otari", "only"): Decimal("3"),
    }
    assert await budgets.limits_of(None, "nobody") == {}


async def test_budgets_are_deleted_by_user_and_by_age(
    budget_repos: tuple[UsageLogRepository, TaskContextRepository, TaskBudgetRepository],
) -> None:
    _, _, budgets = budget_repos
    for user in ("alice", "bob", "carol"):
        await budgets.put(_WORKSPACE, user, "otari", "b", Decimal("1"))

    await budgets.delete_for_users([])
    await budgets.delete_for_users(["alice", "nobody"])

    assert [await budgets.limit(_WORKSPACE, user, "otari", "b") for user in ("alice", "bob", "carol")] == [
        None,
        Decimal("1"),
        Decimal("1"),
    ]
    assert await budgets.delete_set_before(datetime.now(UTC) - timedelta(days=1)) == 0
    assert await budgets.delete_set_before(datetime.now(UTC) + timedelta(days=1)) == 2
    assert await budgets.limit(_WORKSPACE, "bob", "otari", "b") is None
