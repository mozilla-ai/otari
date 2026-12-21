import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import JSON, BigInteger, Index, Integer, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime

# How the change was authenticated. ``system`` is a write no request made: a worker, or the
# config.yml sync at startup.
ActorKind = Literal["session", "master_key", "api_key", "system"]
ACTOR_SESSION: ActorKind = "session"
ACTOR_MASTER_KEY: ActorKind = "master_key"
ACTOR_API_KEY: ActorKind = "api_key"


class AuditEvent(Base):
    """No foreign keys, so an event outlives the organization, person and row it names until
    retention removes it. The actor's email is read from the user row when listed, never copied.
    """

    __tablename__ = "audit_events"
    __table_args__ = (
        Index("ix_audit_events_organization_id_id", "organization_id", "id"),
        Index("ix_audit_events_occurred_at", "occurred_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer(), "sqlite"), primary_key=True)
    occurred_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    # NULL for a deployment-wide row, such as a budget no organization owns.
    organization_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(), default=None)
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(), default=None)
    actor_kind: Mapped[str] = mapped_column(String(16))
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(), default=None)
    actor_key_id: Mapped[str | None] = mapped_column(String(64), default=None)
    resource_type: Mapped[str] = mapped_column(String(64))
    resource_id: Mapped[str] = mapped_column(String(255))
    action: Mapped[str] = mapped_column(String(16))
    # {column: {"old": value, "new": value}}; a secret column's values are never stored.
    changes: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    trace_id: Mapped[str | None] = mapped_column(String(32), default=None)
