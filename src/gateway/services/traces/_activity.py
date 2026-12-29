"""Folds the model calls of a window's sessions into the quarters of an hour they began in."""

import uuid
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from gateway.services.traces._reading import counted_once, price_requests
from gateway.types.trace_activity import (
    ACTIVITY_QUARTER_MS,
    ActivityModel,
    ActivitySession,
    ActivitySessions,
    ActivityTask,
    ActivityTool,
    ActivityToolRuns,
    ActivityToolSessions,
    ActivityWork,
    SessionTask,
    StoredCall,
    StoredToolRun,
    TraceActivity,
    TraceActivityTools,
)
from gateway.types.traces import TraceKey

_NONE = -1
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECOND = timedelta(milliseconds=1)


def _millis(moment: datetime) -> int:
    return (moment - _EPOCH) // _MILLISECOND


@dataclass(slots=True)
class _Call:
    span: StoredCall
    at: datetime
    ended: datetime
    cost: Decimal


@dataclass(slots=True)
class _Quarter:
    """What one session did in a quarter with one model on one branch."""

    at: int
    until: int
    model: int
    task: int
    took: list[int] = field(default_factory=list)
    failed: int = 0
    ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read: int = 0
    cost: Decimal = Decimal(0)

    def add(self, call: _Call, at: int, ended: int) -> None:
        span, ms = call.span, max(0, ended - at)
        self.at = min(self.at, at)
        self.until = max(self.until, ended)
        self.ms += ms
        if span.outcome == "error":
            # What a recovered attempt cost counts, but the call is the one that answered.
            self.failed += not span.recovered
        else:
            self.took.append((ms + 50) // 100)
        self.tokens_in += span.input_tokens or 0
        self.tokens_out += span.output_tokens or 0
        self.cache_read += span.cache_read_tokens or 0
        self.cost += call.cost


class ActivityFold:
    """Takes the sessions one at a time, so a long window is never held in memory call by call."""

    def __init__(self, sessions: Sequence[ActivitySession], tasks: Sequence[SessionTask]) -> None:
        """``tasks`` come oldest first."""
        self._sessions = {(one.workspace_id, one.trace_id): one for one in sessions}
        self._said: defaultdict[TraceKey, list[SessionTask]] = defaultdict(list)
        for task in tasks:
            self._said[(task.workspace_id, task.trace_id)].append(task)
        self._models: dict[ActivityModel, int] = {}
        self._tasks: dict[ActivityTask, int] = {}
        self._work: dict[TraceKey, list[_Quarter]] = {}

    def add(self, key: TraceKey, spans: Sequence[StoredCall]) -> None:
        """Every model call of one session, in any order. A session the fold was not made with is left out."""
        session = self._sessions.get(key)
        if session is None:
            return
        quarters: dict[tuple[int, int, int], _Quarter] = {}
        for call in _calls(session, spans):
            # A fallback recovered this attempt, and it came to nothing.
            if call.span.recovered and not (call.cost or call.span.input_tokens or call.span.output_tokens):
                continue
            at, ended = _millis(call.at), _millis(call.ended)
            place = (at // ACTIVITY_QUARTER_MS, self._model(call.span), self._task(key, call.ended))
            if place not in quarters:
                quarters[place] = _Quarter(at, ended, *place[1:])
            quarters[place].add(call, at, ended)
        if quarters:
            self._work[key] = list(quarters.values())

    def result(self, start: datetime, end: datetime) -> TraceActivity:
        """The sessions that called a model by start, and what they did by time."""
        sessions, work = ActivitySessions(), ActivityWork()
        rows: list[tuple[int, _Quarter]] = []
        ordered = sorted(self._work, key=lambda key: (self._sessions[key].started_at, key))
        for number, key in enumerate(ordered):
            session = self._sessions[key]
            sessions.id.append(session.trace_id)
            sessions.workspace_id.append(session.workspace_id)
            sessions.name.append(session.name)
            sessions.harness.append(session.harness)
            rows.extend((number, quarter) for quarter in self._work[key])
        rows.sort(key=lambda row: (row[1].at, row[0], row[1].model, row[1].task))
        for number, quarter in rows:
            work.session.append(number)
            work.at.append(quarter.at)
            work.until.append(quarter.until)
            work.model.append(quarter.model)
            work.task.append(quarter.task)
            work.took.append(quarter.took)
            work.failed.append(quarter.failed)
            work.ms.append(quarter.ms)
            work.tokens_in.append(quarter.tokens_in)
            work.tokens_out.append(quarter.tokens_out)
            work.cache_read.append(quarter.cache_read)
            work.cost.append(round(float(quarter.cost), 6))
        return TraceActivity(
            start=_millis(start),
            end=_millis(end),
            models=tuple(self._models),
            tasks=tuple(self._tasks),
            sessions=sessions,
            work=work,
        )

    def _model(self, span: StoredCall) -> int:
        if span.model is None:
            return _NONE
        return self._models.setdefault(ActivityModel(span.model, span.provider), len(self._models))

    def _task(self, key: TraceKey, moment: datetime) -> int:
        """The branch last reported by then, else the session's first, since a session's first report comes
        after the requests that open it.
        """
        said = self._said.get(key)
        if not said:
            return _NONE
        position = bisect_right(said, moment, key=lambda one: one.observed_at)
        return self._tasks.setdefault(said[max(0, position - 1)].task, len(self._tasks))


class ToolFold:
    """Counts the tool calls of a window by session and tool in each quarter of an hour."""

    def __init__(self, refused: Collection[tuple[uuid.UUID, str, str]]) -> None:
        self._refused = refused
        self._sessions: dict[TraceKey, int] = {}
        self._tools: dict[ActivityTool, int] = {}
        self._runs: Counter[tuple[int, int, int]] = Counter()

    def add(self, runs: Sequence[StoredToolRun]) -> None:
        for run in runs:
            if (run.workspace_id, run.trace_id, run.span_id) in self._refused:
                continue
            session = self._sessions.setdefault((run.workspace_id, run.trace_id), len(self._sessions))
            tool = self._tools.setdefault(_tool(run), len(self._tools))
            self._runs[(_millis(run.at) // ACTIVITY_QUARTER_MS, session, tool)] += 1

    def result(self, start: datetime, end: datetime) -> TraceActivityTools:
        sessions, runs = ActivityToolSessions(), ActivityToolRuns()
        for workspace_id, trace_id in self._sessions:
            sessions.id.append(trace_id)
            sessions.workspace_id.append(workspace_id)
        for (quarter, session, tool), count in sorted(self._runs.items()):
            runs.session.append(session)
            runs.at.append(quarter * ACTIVITY_QUARTER_MS)
            runs.tool.append(tool)
            runs.count.append(count)
        return TraceActivityTools(
            start=_millis(start), end=_millis(end), tools=tuple(self._tools), sessions=sessions, runs=runs
        )


def _tool(run: StoredToolRun) -> ActivityTool:
    """A client names an MCP tool ``mcp__server__tool``; one the gateway ran has its server beside it."""
    name = run.name or ""
    parts = name.split("__")
    is_named = name.startswith("mcp__") and len(parts) > 2
    return ActivityTool(name, parts[1] if is_named else run.server)


def _calls(session: ActivitySession, spans: Sequence[StoredCall]) -> list[_Call]:
    """The session's calls as Traces counts them, costing together what the session did."""
    priced = price_requests(list(spans))
    counted = counted_once(priced)
    calls = {
        span.span_id: _Call(
            span=span,
            at=span.start_time or span.end_time or session.started_at,
            ended=span.end_time or span.start_time or session.started_at,
            cost=span.cost_snapshot or Decimal(0),
        )
        for span in counted
    }
    kept = {span.request_id or "": span.span_id for span in counted if span.origin == "otlp"}
    for span in priced:
        # A second instrumentation's copy of a call: its cost still belongs to the session.
        if span.span_id not in calls:
            calls[kept[span.request_id or ""]].cost += span.cost_snapshot or Decimal(0)
    # What the session cost beside its calls, such as a rule's judge, goes on the last one.
    beside = session.cost - sum((call.cost for call in calls.values()), Decimal(0))
    if calls and beside > 0:
        max(calls.values(), key=lambda call: (call.ended, call.at, call.span.span_id)).cost += beside
    return list(calls.values())
