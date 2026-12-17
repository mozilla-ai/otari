"""Otari Remote's runners, sessions and their ordered events.

An event's payload is stored only sealed, under a data key of its own session, so the database
alone shows no prompt or agent output.
"""

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, LargeBinary, String, UniqueConstraint, Uuid, func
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
    last_seen_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())


_STATES = ", ".join(f"'{state}'" for state in RemoteSessionState)


class RemoteSession(Base):
    """``state`` and ``last_sequence`` change only together with the event that moves them."""

    __tablename__ = "remote_sessions"
    __table_args__ = (
        Index("ix_remote_sessions_user_updated", "user_id", "updated_at"),
        Index("ix_remote_sessions_runner_id", "runner_id"),
        Index("ix_remote_sessions_updated_at", "updated_at"),
        CheckConstraint(f"state IN ({_STATES})", name="ck_remote_sessions_state"),
        CheckConstraint("last_sequence >= 0", name="ck_remote_sessions_last_sequence"),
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
