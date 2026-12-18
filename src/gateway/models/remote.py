"""Otari Remote's runners, sessions, their ordered events, the commands queued for runners and the
approvals their agents asked for.

An event's payload and a message's text are stored only sealed, under a data key of their own
session, so the database alone shows no prompt or agent output.
"""

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime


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


class RemoteSessionMode(StrEnum):
    """What a session's agent may do without asking. The runner enforces it, not the client.

    ``approval`` holds each tool call that changes something until its user decides, ``plan`` refuses
    those calls, and ``auto`` runs them. Reading tools run in every mode.
    """

    APPROVAL = "approval"
    PLAN = "plan"
    AUTO = "auto"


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
    SESSION_MODE_CHANGED = "session.mode_changed"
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
    WORKSPACE_REVIEWED = "workspace.reviewed"


class RemoteCommandKind(StrEnum):
    MESSAGE = "message"
    INTERRUPT = "interrupt"
    CLOSE = "close"
    APPROVE = "approve"
    DENY = "deny"
    SET_MODE = "set_mode"
    REVIEW = "review"


class RunnerCommandKind(StrEnum):
    """What a runner is told to do: a client's commands, and ``start``, which the gateway queues
    when a session is created.
    """

    START = "start"
    MESSAGE = "message"
    INTERRUPT = "interrupt"
    CLOSE = "close"
    APPROVE = "approve"
    DENY = "deny"
    SET_MODE = "set_mode"
    REVIEW = "review"


class RemoteCommandStatus(StrEnum):
    """``done`` means the runner carried the command out; what followed shows in the session's events."""

    QUEUED = "queued"
    CLAIMED = "claimed"
    DONE = "done"
    FAILED = "failed"


class ApprovalOutcome(StrEnum):
    """``expired`` covers every way a request went unanswered, and the agent treats it as a denial."""

    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"


def new_remote_runner_id() -> str:
    return f"rn_{uuid.uuid4().hex}"


def new_remote_session_id() -> str:
    return f"rs_{uuid.uuid4().hex}"


def _now() -> datetime:
    return datetime.now(UTC)


class RemoteRunner(Base):
    """A runner belongs to one user, who alone may bind sessions to it."""

    __tablename__ = "remote_runners"
    __table_args__ = (Index("ix_remote_runners_user_id", "user_id"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_remote_runner_id)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False
    )
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    agents: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list, server_default="[]")
    projects: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list, server_default="[]")
    last_seen_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())


_STATES = ", ".join(f"'{state}'" for state in RemoteSessionState)
_MODES = ", ".join(f"'{mode}'" for mode in RemoteSessionMode)


class RemoteSession(Base):
    """``state`` and ``last_sequence`` change only together with the event that moves them."""

    __tablename__ = "remote_sessions"
    __table_args__ = (
        Index("ix_remote_sessions_user_updated", "user_id", "updated_at"),
        Index("ix_remote_sessions_runner_id", "runner_id"),
        Index("ix_remote_sessions_updated_at", "updated_at"),
        CheckConstraint(f"state IN ({_STATES})", name="ck_remote_sessions_state"),
        CheckConstraint("last_sequence >= 0", name="ck_remote_sessions_last_sequence"),
        CheckConstraint(f"mode IN ({_MODES})", name="ck_remote_sessions_mode"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_remote_session_id)
    user_id: Mapped[str] = mapped_column(String, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False
    )
    runner_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("remote_runners.id", ondelete="CASCADE"), nullable=False
    )
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    agent: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str | None] = mapped_column(String(256), default=None)
    state: Mapped[str] = mapped_column(String(32), nullable=False)
    mode: Mapped[str] = mapped_column(String(16), nullable=False, server_default=RemoteSessionMode.AUTO.value)
    last_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    content_key_wrapper: Mapped[str] = mapped_column(String(64), nullable=False)
    content_key_wrapped: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())


class RemoteSessionEvent(Base):
    """``sealed_payload`` is the nonce then the AES-GCM ciphertext of the payload's JSON."""

    __tablename__ = "remote_session_events"
    __table_args__ = (UniqueConstraint("session_id", "event_id", name="uq_remote_session_events_event_id"),)

    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("remote_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False)
    type: Mapped[str] = mapped_column(String(32), nullable=False)
    turn_id: Mapped[str | None] = mapped_column(String(64), default=None)
    occurred_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    sealed_payload: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)


_COMMAND_KINDS = ", ".join(f"'{kind}'" for kind in RunnerCommandKind)
_COMMAND_STATUSES = ", ".join(f"'{status}'" for status in RemoteCommandStatus)


class RemoteCommand(Base):
    """``ordinal`` counts a session's commands from 1, so its runner takes them in the order sent.

    ``sealed_text`` is set only for a message, sealed like an event payload. ``approval_id`` names
    the approval an ``approve`` or ``deny`` decides, and ``mode`` the mode a ``set_mode`` asks for.
    """

    __tablename__ = "remote_commands"
    __table_args__ = (
        UniqueConstraint("session_id", "ordinal", name="uq_remote_commands_ordinal"),
        CheckConstraint(f"kind IN ({_COMMAND_KINDS})", name="ck_remote_commands_kind"),
        CheckConstraint(f"status IN ({_COMMAND_STATUSES})", name="ck_remote_commands_status"),
    )

    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("remote_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    command_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    sealed_text: Mapped[bytes | None] = mapped_column(LargeBinary, default=None)
    approval_id: Mapped[str | None] = mapped_column(String(64), default=None)
    mode: Mapped[str | None] = mapped_column(String(16), default=None)
    error: Mapped[str | None] = mapped_column(String(64), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    claimed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)


class ApprovalDecision(StrEnum):
    APPROVED = "approved"
    DENIED = "denied"


_DECISIONS = ", ".join(f"'{decision}'" for decision in ApprovalDecision)
_OUTCOMES = ", ".join(f"'{outcome}'" for outcome in ApprovalOutcome)


class RemoteApproval(Base):
    """A tool call an agent holds until its user decides.

    ``decision`` is what the user answered, taken once and only before ``expires_at``; ``outcome`` is
    what the runner did, which can differ when the decision reached it too late.
    """

    __tablename__ = "remote_approvals"
    __table_args__ = (
        CheckConstraint(f"decision IN ({_DECISIONS})", name="ck_remote_approvals_decision"),
        CheckConstraint(f"outcome IN ({_OUTCOMES})", name="ck_remote_approvals_outcome"),
    )

    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("remote_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    approval_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    turn_id: Mapped[str] = mapped_column(String(64), nullable=False)
    tool: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False)
    decision: Mapped[str | None] = mapped_column(String(16), default=None)
    decided_by: Mapped[str | None] = mapped_column(String, default=None)
    decided_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    command_id: Mapped[str | None] = mapped_column(String(64), default=None)
    outcome: Mapped[str | None] = mapped_column(String(16), default=None)
    resolved_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
