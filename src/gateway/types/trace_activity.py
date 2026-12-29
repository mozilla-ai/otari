"""What the model calls of a window came to, a quarter of an hour at a time.

Every UTC offset is a whole number of quarters, so a reader anywhere can add them up to its own hours and days.
"""

import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

ACTIVITY_QUARTER_MS = 15 * 60 * 1000


@dataclass(frozen=True, slots=True)
class ActivitySession:
    workspace_id: uuid.UUID
    trace_id: str
    name: str | None
    harness: str | None
    started_at: datetime
    last_activity_at: datetime
    span_count: int
    cost: Decimal


@dataclass(frozen=True, slots=True)
class StoredCall:
    """One stored model call, without what a ``SpanRecord`` checks on its way in: a window holds many thousands."""

    span_id: str
    kind: str
    origin: str
    outcome: str
    operation: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    model: str | None = None
    provider: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    cost_snapshot: Decimal | None = None
    request_id: str | None = None
    otel_span_id: str | None = None
    recovered: bool = False
    attributes: Mapping[str, str | int | float | bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ActivityModel:
    id: str
    provider: str | None


@dataclass(frozen=True, slots=True)
class ActivityTask:
    repo: str
    branch: str


@dataclass(frozen=True, slots=True)
class SessionTask:
    """The repository and branch a session said it was on, and when."""

    workspace_id: uuid.UUID
    trace_id: str
    observed_at: datetime
    task: ActivityTask


@dataclass(frozen=True, slots=True)
class StoredToolRun:
    """One stored tool call, and when it began, or the nearest to it that is known."""

    workspace_id: uuid.UUID
    trace_id: str
    span_id: str
    name: str | None
    server: str | None
    at: datetime


# Asked with the workspaces and the ids of the sessions, and answered oldest first.
SessionTasksOf = Callable[[Collection[uuid.UUID], Collection[str]], Awaitable[Sequence[SessionTask]]]


@dataclass
class ActivitySessions:
    id: list[str] = field(default_factory=list)
    workspace_id: list[uuid.UUID] = field(default_factory=list)
    name: list[str | None] = field(default_factory=list)
    harness: list[str | None] = field(default_factory=list)


@dataclass
class ActivityWork:
    """A column that indexes another list holds -1 for none. Times are epoch milliseconds."""

    session: list[int] = field(default_factory=list)
    at: list[int] = field(default_factory=list)
    until: list[int] = field(default_factory=list)
    model: list[int] = field(default_factory=list)
    task: list[int] = field(default_factory=list)
    took: list[list[int]] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    ms: list[int] = field(default_factory=list)
    tokens_in: list[int] = field(default_factory=list)
    tokens_out: list[int] = field(default_factory=list)
    cache_read: list[int] = field(default_factory=list)
    cost: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ActivityTool:
    name: str
    server: str | None


@dataclass
class ActivityToolSessions:
    id: list[str] = field(default_factory=list)
    workspace_id: list[uuid.UUID] = field(default_factory=list)


@dataclass
class ActivityToolRuns:
    session: list[int] = field(default_factory=list)
    at: list[int] = field(default_factory=list)
    tool: list[int] = field(default_factory=list)
    count: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class TraceActivityTools:
    start: int
    end: int
    tools: tuple[ActivityTool, ...]
    sessions: ActivityToolSessions
    runs: ActivityToolRuns
    organization_id: uuid.UUID | None = None


@dataclass(frozen=True)
class TraceActivity:
    start: int
    end: int
    models: tuple[ActivityModel, ...]
    tasks: tuple[ActivityTask, ...]
    sessions: ActivitySessions
    work: ActivityWork
    organization_id: uuid.UUID | None = None
