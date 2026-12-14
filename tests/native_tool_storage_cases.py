"""Identical native-span storage assertions for PostgreSQL and SQLite."""

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from gateway.services.traces import TraceService
from gateway.services.traces._service import _growth
from gateway.types.traces import SpanRecord, TraceScope, TraceWrite

T0 = datetime(2026, 12, 10, tzinfo=UTC)


def native(span_id: str = "native", *, parent: str = "model", ordinal: int = 0) -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        parent_span_id=parent,
        kind="tool",
        origin="gateway",
        name="execute_tool",
        operation="execute_tool",
        outcome="error",
        error_class="unavailable",
        tool_name="web_search",
        tool_type="provider",
        provider="anthropic",
        attributes={
            "otari.tool.executor": "provider",
            "otari.tool.timing_source": "unavailable",
            "otari.tool.ordinal": ordinal,
        },
    )


def write(workspace: uuid.UUID, *spans: SpanRecord) -> TraceWrite:
    return TraceWrite(workspace, "native-order", None, None, "none", spans)


def timed(span_id: str, kind: str = "llm", seconds: int = 0) -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        parent_span_id="step" if kind != "step" else None,
        kind=kind,
        origin="gateway",
        name="chat",
        outcome="ok",
        start_time=T0 + timedelta(seconds=seconds),
        end_time=T0 + timedelta(seconds=seconds + 1),
    )


async def assert_native_growth(store: TraceService, workspace: uuid.UUID) -> None:
    scope = TraceScope.deployment()
    initial = write(workspace, timed("step", "step"), timed("model"))
    await store.write((initial,))
    before = await store.get(scope, initial.trace_id, span_limit=20)
    assert before is not None
    observation = native()
    growth = _growth((workspace, initial.trace_id), [observation], T0 + timedelta(days=30))
    assert growth.earliest is growth.latest is None
    assert (growth.spans, growth.errors, growth.failing_errors) == (1, 1, 0)
    result = await store.write((replace(initial, spans=(*initial.spans, observation)),))
    assert (result.accepted, result.duplicate) == (1, 2)
    after = await store.get(scope, initial.trace_id, span_limit=20)
    assert after is not None
    assert after.summary.started_at == before.summary.started_at
    assert after.summary.last_activity_at == before.summary.last_activity_at
    assert after.summary.span_count == before.summary.span_count + 1
    assert after.summary.error_count == before.summary.error_count + 1
    assert after.summary.cost_snapshot == before.summary.cost_snapshot
    assert all(
        value is None for value in (after.spans[-1].start_time, after.spans[-1].end_time, after.spans[-1].duration_ms)
    )
    replay = await store.write((replace(initial, spans=(*initial.spans, observation)),))
    assert (replay.accepted, replay.duplicate) == (0, 3)
    mixed = write(workspace, native("native-2", ordinal=1), timed("later", seconds=10))
    await store.write((mixed,))
    latest = await store.get(scope, initial.trace_id, span_limit=20)
    assert latest is not None
    assert latest.summary.started_at == before.summary.started_at
    assert latest.summary.last_activity_at == T0 + timedelta(seconds=11)
    view = await store.detail(scope, initial.trace_id)
    assert view.turns[0].state == "completed"
    assert view.turns[0].tool_calls == 2


async def assert_native_order(store: TraceService, workspace: uuid.UUID, *, reverse: bool, limit: int) -> None:
    spans = [
        timed("step", "step"),
        timed("model"),
        timed("equal"),
        replace(timed("end-only"), start_time=None, end_time=T0 + timedelta(seconds=2)),
        native("a-native", ordinal=1),
        native("b-native", ordinal=0),
        native("c-orphan", parent="missing"),
    ]
    await store.write((write(workspace, *(reversed(spans) if reverse else spans)),))
    detail = await store.get(TraceScope.deployment(), "native-order", span_limit=limit)
    assert detail is not None
    expected = ["equal", "model", "step", "end-only", "a-native", "b-native", "c-orphan"][:limit]
    ids = set(expected)
    expected = [value for value in expected if value != "c-orphan" and (not value.endswith("native") or "model" in ids)]
    assert [span.span_id for span in detail.spans] == expected
    assert detail.truncated == (limit < len(spans))
