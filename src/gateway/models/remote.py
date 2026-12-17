"""The closed vocabularies of Otari Remote, ahead of the tables that will store them."""

from enum import StrEnum


class RemoteSessionState(StrEnum):
    """Where a session stands, as its events leave it.

    ``unknown`` means the runner was lost while a turn was in flight, so nobody can say whether the
    agent is still working until the runner reports again.
    """

    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    UNKNOWN = "unknown"
    FAILED = "failed"
    CLOSED = "closed"


class RunnerReachability(StrEnum):
    """Whether the runner a session is bound to is reporting, kept apart from the session's state."""

    ONLINE = "online"
    STALE = "stale"
    OFFLINE = "offline"


class RemoteEventType(StrEnum):
    SESSION_CREATED = "session.created"
    SESSION_READY = "session.ready"
    SESSION_RUNNER_LOST = "session.runner_lost"
    SESSION_FAILED = "session.failed"
    SESSION_CLOSED = "session.closed"
    TURN_STARTED = "turn.started"
    TURN_COMPLETED = "turn.completed"
    TURN_INTERRUPTED = "turn.interrupted"
    TURN_FAILED = "turn.failed"
    APPROVAL_REQUESTED = "approval.requested"
    APPROVAL_RESOLVED = "approval.resolved"
    AGENT_MESSAGE_DELTA = "agent.message.delta"
    AGENT_MESSAGE = "agent.message"
    TOOL_STARTED = "tool.started"
    TOOL_COMPLETED = "tool.completed"


class RemoteCommandKind(StrEnum):
    MESSAGE = "message"
    INTERRUPT = "interrupt"
    CLOSE = "close"


class ApprovalOutcome(StrEnum):
    """``expired`` covers every way a request went unanswered, and the agent treats it as a denial."""

    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
