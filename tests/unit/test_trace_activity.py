"""How stored model calls become the activity of a window, a quarter of an hour at a time."""

import threading
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.api.deps import NoSessionOwners
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.traces_exceptions import TraceActivityWindowFullError
from gateway.repositories.traces import TracesRepositories, span_repository
from gateway.services.traces import SpanContent, TraceService, _service
from gateway.services.traces._activity import ActivityFold, ToolFold
from gateway.types.trace_activity import (
    ActivityModel,
    ActivitySession,
    ActivityTask,
    SessionTask,
    StoredCall,
    StoredToolRun,
    TraceActivity,
)
from gateway.types.traces import SpanRecord, TraceFilter, TraceKey, TraceScope, TraceWrite

_T0 = datetime(2026, 10, 7, 12, tzinfo=UTC)
_T0_MS = int(_T0.timestamp() * 1000)
_WORKSPACE = uuid.uuid4()
_MINUTE = 60


def _at(seconds: float) -> datetime:
    return _T0 + timedelta(seconds=seconds)


def _session(trace_id: str = "s-1", *, cost: str = "0", started: float = 0) -> ActivitySession:
    return ActivitySession(_WORKSPACE, trace_id, f"about {trace_id}", "codex", _at(started), _at(100), 1, Decimal(cost))


def _llm(span_id: str, start: float | None, end: float | None, **fields: Any) -> StoredCall:
    return StoredCall(
        span_id=span_id,
        kind="llm",
        origin=fields.pop("origin", "gateway"),
        outcome=fields.pop("outcome", "ok"),
        start_time=None if start is None else _at(start),
        end_time=None if end is None else _at(end),
        **fields,
    )


def _activity(
    calls: Mapping[str, Sequence[StoredCall]],
    sessions: Sequence[ActivitySession] = (),
    tasks: Sequence[SessionTask] = (),
) -> TraceActivity:
    fold = ActivityFold(sessions or [_session()], tasks)
    for trace_id, spans in calls.items():
        fold.add((_WORKSPACE, trace_id), spans)
    return fold.result(_T0, _at(200))


def test_calls_of_one_model_in_one_quarter_are_one_row() -> None:
    activity = _activity(
        {
            "s-1": [
                _llm("late", 14 * _MINUTE, 16 * _MINUTE, model="m", provider="p", input_tokens=5),
                _llm(
                    "first", 10, 11.26, model="m", provider="p", input_tokens=10, cache_read_tokens=6, output_tokens=2
                ),
                _llm("failed", 20, 23, model="m", provider="p", outcome="error"),
                _llm("other", 30, 31, model="m", provider="q"),
                _llm("next", 15 * _MINUTE, 15 * _MINUTE + 1, model="m", provider="p"),
            ]
        }
    )

    work = activity.work
    assert activity.models == (ActivityModel("m", "p"), ActivityModel("m", "q"))
    assert work.model == [0, 1, 0]
    assert work.at == [_T0_MS + 10_000, _T0_MS + 30_000, _T0_MS + 900_000]
    assert work.until == [_T0_MS + 960_000, _T0_MS + 31_000, _T0_MS + 901_000]
    assert work.took == [[1200, 13], [10], [10]]
    assert work.failed == [1, 0, 0]
    assert work.ms == [124_260, 1_000, 1_000]
    assert (work.tokens_in, work.tokens_out, work.cache_read) == ([15, 0, 0], [2, 0, 0], [6, 0, 0])


def test_an_attempt_a_fallback_recovered_is_no_call_and_shows_only_what_it_came_to() -> None:
    activity = _activity(
        {
            "s-1": [
                _llm("refused", 0, 1, model="refused", outcome="error", recovered=True),
                _llm("cut", 1, 3, model="cut", outcome="error", recovered=True, output_tokens=4),
                _llm("answered", 3, 5, model="answered"),
            ]
        }
    )

    assert [model.id for model in activity.models] == ["cut", "answered"]
    assert (activity.work.failed, activity.work.took) == ([0, 0], [[], [20]])
    assert (activity.work.tokens_out, activity.work.ms) == ([4, 0], [2_000, 2_000])


def test_a_call_with_no_time_is_when_its_session_began_and_a_canceled_one_did_not_fail() -> None:
    activity = _activity({"s-1": [_llm("a", None, None), _llm("b", None, 5, outcome="cancelled")]})

    assert activity.work.at == [_T0_MS]
    assert activity.work.until == [_T0_MS + 5_000]
    assert activity.work.took == [[0, 0]]
    assert activity.work.failed == [0]
    assert activity.work.model == [-1]


def test_what_a_request_cost_is_on_its_call_and_a_call_told_twice_counts_once() -> None:
    activity = _activity(
        {
            "s-1": [
                _llm("call", 0, 1, origin="otlp", request_id="req-1", model="m"),
                _llm("usage", 2, 2, origin="otlp", request_id="req-1", operation="usage", cost_snapshot=Decimal("0.5")),
                _llm("thin", 3, 4, origin="otlp", request_id="resp", otel_span_id="x", cost_snapshot=Decimal("0.25")),
                _llm("rich", 3, 4, origin="otlp", request_id="resp", otel_span_id="y", input_tokens=9),
            ]
        }
    )

    assert activity.work.cost == [0.5, 0.25]
    assert activity.work.took == [[10], [10]]
    assert activity.work.tokens_in == [0, 9]


def test_what_a_session_cost_beside_its_calls_is_with_its_last_one() -> None:
    calls = {
        "s-1": [
            _llm("a", 0, 1, model="a", cost_snapshot=Decimal("0.1")),
            _llm("b", 2, 3, model="b", cost_snapshot=Decimal("0.2")),
        ]
    }

    assert _activity(calls, [_session(cost="0.34")]).work.cost == [0.1, 0.24]
    # A total still catching up with its calls takes nothing from them.
    assert _activity(calls, [_session(cost="0.1")]).work.cost == [0.1, 0.2]


def test_only_a_known_session_that_called_a_model_is_listed_by_start() -> None:
    activity = _activity(
        {"s-late": [_llm("a", 60, 61)], "s-early": [_llm("a", 70, 71)], "unknown": [_llm("a", 0, 1)], "s-idle": []},
        [_session("s-idle"), _session("s-late", started=50), _session("s-early", started=10)],
    )

    assert activity.sessions.id == ["s-early", "s-late"]
    assert activity.sessions.name == ["about s-early", "about s-late"]
    assert activity.sessions.harness == ["codex", "codex"]
    assert activity.sessions.workspace_id == [_WORKSPACE, _WORKSPACE]
    assert activity.work.session == [1, 0]


def test_a_call_is_on_the_branch_last_reported_by_the_time_it_was_answered() -> None:
    login, docs = ActivityTask("acme/shop", "fix/login"), ActivityTask("acme/shop", "docs")

    def said(seconds: float, task: ActivityTask, trace_id: str = "s-1") -> SessionTask:
        return SessionTask(_WORKSPACE, trace_id, _at(seconds), task)

    activity = _activity(
        {
            "s-1": [_llm("before", 0, 5), _llm("during", 20, 40), _llm("back", 60, 65)],
            "s-2": [_llm("silent", 70, 75)],
        },
        [_session(), _session("s-2")],
        [said(10, login), said(30, docs), said(50, login), said(0, docs, "s-3")],
    )

    assert activity.tasks == (login, docs)
    assert list(zip(activity.work.task, activity.work.took, strict=True)) == [(0, [50, 50]), (1, [200]), (-1, [50])]


@pytest_asyncio.fixture
async def store() -> AsyncIterator[TraceService]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            yield TraceService(
                uow,
                TracesRepositories.on(uow),
                SpanContent.disabled(),
                NoSessionOwners(),
                lambda provider, model, organization_id: None,
                lambda model_ids: {},
            )
    finally:
        await engine.dispose()


def _written(trace_id: str, *ended: datetime, **fields: Any) -> TraceWrite:
    return TraceWrite(
        workspace_id=_WORKSPACE,
        trace_id=trace_id,
        user_id=None,
        api_key_id=None,
        session_source="harness",
        spans=tuple(
            SpanRecord(
                span_id=f"{trace_id}-{number}",
                kind=fields.get("kind", "llm"),
                origin="otlp",
                name="chat",
                outcome="ok",
                start_time=at,
                end_time=at,
                tool_name=fields.get("tool_name"),
            )
            for number, at in enumerate(ended)
        ),
    )


@pytest.mark.asyncio
async def test_a_window_past_what_one_answer_holds_starts_later_with_the_newest_sessions_whole(
    store: TraceService, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC).replace(microsecond=0)

    def ago(minutes: int) -> datetime:
        return now - timedelta(minutes=minutes)

    async def read() -> tuple[list[str], int, int]:
        activity = await store.activity(TraceScope.deployment(), TraceFilter(), retention_days=30)
        return activity.sessions.id, sum(len(took) for took in activity.work.took), activity.start

    # The long one began first and ended last, so it is among the newest.
    await store.write(
        (_written("s-long", ago(90), ago(5)), _written("s-old", ago(60), ago(50)), _written("s-new", ago(30), ago(20)))
    )
    after_the_old_one = int(ago(50).timestamp() * 1000) + 1

    assert (await read())[:2] == (["s-long", "s-old", "s-new"], 6)
    monkeypatch.setattr(_service, "MAX_ACTIVITY_SPANS", 4)
    assert await read() == (["s-long", "s-new"], 4, after_the_old_one)
    monkeypatch.setattr(_service, "MAX_ACTIVITY_SPANS", 1)
    # The newest alone is past it, and is read as far as it goes.
    assert (await read())[:2] == (["s-long"], 1)
    monkeypatch.setattr(_service, "MAX_ACTIVITY_SPANS", 100)
    monkeypatch.setattr(_service, "MAX_ACTIVITY_SESSIONS", 2)
    assert await read() == (["s-long", "s-new"], 4, after_the_old_one)


@pytest.mark.asyncio
async def test_a_window_whose_overflow_outlived_it_is_refused(
    store: TraceService, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    ended = now - timedelta(minutes=55)
    await store.write(
        (
            _written("s-long", now - timedelta(minutes=90), now - timedelta(minutes=5)),
            _written("s-old", now - timedelta(minutes=60), now - timedelta(minutes=50)),
        )
    )
    monkeypatch.setattr(_service, "MAX_ACTIVITY_SPANS", 2)

    with pytest.raises(TraceActivityWindowFullError):
        await store.activity(TraceScope.deployment(), TraceFilter(end=ended), retention_days=30)


@pytest.mark.asyncio
async def test_no_session_is_folded_on_the_event_loop(store: TraceService, monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[int] = []
    add = ActivityFold.add

    def watched(fold: ActivityFold, key: TraceKey, spans: Sequence[StoredCall]) -> None:
        threads.append(threading.get_ident())
        add(fold, key, spans)

    monkeypatch.setattr(ActivityFold, "add", watched)
    await store.write((_written("s-one", datetime.now(UTC)), _written("s-two", datetime.now(UTC))))

    activity = await store.activity(TraceScope.deployment(), TraceFilter(), retention_days=30)

    assert len(activity.sessions.id) == len(threads) == 2
    assert threading.get_ident() not in threads


@pytest.mark.asyncio
async def test_a_session_read_in_several_parts_is_whole(store: TraceService, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    await store.write((_written("s-big", *[now] * 7), _written("s-small", now), _written("s-two", now, now)))
    monkeypatch.setattr(span_repository, "_CALLS_PER_PART", 3)

    activity = await store.activity(TraceScope.deployment(), TraceFilter(), retention_days=30)

    counts = map(len, activity.work.took)
    assert dict(zip(activity.sessions.id, counts, strict=True)) == {"s-big": 7, "s-small": 1, "s-two": 2}


@pytest.mark.asyncio
async def test_more_tools_than_one_answer_holds_start_later_with_the_newest(
    store: TraceService, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    old, new = now - timedelta(hours=3), now - timedelta(hours=1)
    await store.write((_written("s-one", old, new, new, kind="tool", tool_name="Bash"),))

    async def read() -> tuple[int, int]:
        tools = await store.activity_tools(TraceScope.deployment(), TraceFilter(start=old), retention_days=30)
        return sum(tools.runs.count), tools.start

    assert await read() == (3, int(old.timestamp() * 1000))
    monkeypatch.setattr(_service, "MAX_ACTIVITY_SPANS", 2)
    assert await read() == (2, int(new.timestamp() * 1000) + 1)


@pytest.mark.asyncio
async def test_no_tool_is_folded_on_the_event_loop(store: TraceService, monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[int] = []
    add = ToolFold.add

    def watched(fold: ToolFold, runs: Sequence[StoredToolRun]) -> None:
        threads.append(threading.get_ident())
        add(fold, runs)

    monkeypatch.setattr(ToolFold, "add", watched)
    await store.write((_written("s-one", datetime.now(UTC) - timedelta(minutes=1), kind="tool", tool_name="Bash"),))

    tools = await store.activity_tools(TraceScope.deployment(), TraceFilter(), retention_days=30)

    assert (tools.runs.count, len(threads)) == ([1], 1)
    assert threading.get_ident() not in threads
