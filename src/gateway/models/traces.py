"""Spans are a best-effort projection, not a billing source (``usage_logs`` is authoritative); every
key starts with the workspace.
"""

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    Uuid,
    false,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime
from gateway.models.money import UsdCost
from gateway.types.traces import (
    BREAK_GLASS_REASON_MAX_LENGTH,
    BREAK_GLASS_REFERENCE_MAX_LENGTH,
    SHARE_NOTE_MAX_LENGTH,
    TRACE_ID_MAX_LENGTH,
)


class Trace(Base):
    """The totals grow only by spans whose insert actually inserted, so a replayed batch cannot
    count twice.
    """

    __tablename__ = "traces"
    __table_args__ = (
        Index("ix_traces_workspace_last_activity", "workspace_id", "last_activity_at"),
        Index("ix_traces_last_activity", "last_activity_at"),
        Index("ix_traces_started_at", "started_at"),
        # A pattern-ops index serves a prefix ``LIKE`` whatever the database's collation.
        Index(
            "ix_traces_workspace_trace_id_pattern",
            "workspace_id",
            "trace_id",
            postgresql_ops={"trace_id": "text_pattern_ops"},
        ),
        Index("ix_traces_workspace_name", "workspace_id", "name", postgresql_ops={"name": "text_pattern_ops"}),
    )

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    trace_id: Mapped[str] = mapped_column(String(TRACE_ID_MAX_LENGTH), primary_key=True)
    # The user whose span created it. Session ids hash the user in, so a second user's spans never
    # land here.
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    session_source: Mapped[str] = mapped_column(String)
    harness: Mapped[str | None] = mapped_column(String)
    # Set by the session's first request, as harness is; a later request never changes them.
    client_language: Mapped[str | None] = mapped_column(String)
    client_version: Mapped[str | None] = mapped_column(String)
    name: Mapped[str | None] = mapped_column(String)
    started_at: Mapped[datetime] = mapped_column(UtcDateTime())
    last_activity_at: Mapped[datetime] = mapped_column(UtcDateTime())
    step_count: Mapped[int] = mapped_column(default=0, server_default="0")
    span_count: Mapped[int] = mapped_column(default=0, server_default="0")
    error_count: Mapped[int] = mapped_column(default=0, server_default="0")
    failing_error_count: Mapped[int] = mapped_column(default=0, server_default="0")
    # A long session's sum outgrows int32; one span's count does not.
    input_tokens: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    output_tokens: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    cost_snapshot: Mapped[Decimal] = mapped_column(UsdCost(), default=Decimal(0), server_default="0")
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class TraceSpan(Base):
    __tablename__ = "trace_spans"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "trace_id"],
            ["traces.workspace_id", "traces.trace_id"],
            ondelete="CASCADE",
            name="fk_trace_spans_trace",
        ),
        Index("ix_trace_spans_trace_start", "workspace_id", "trace_id", "start_time"),
        Index("ix_trace_spans_trace_tool_call", "workspace_id", "trace_id", "tool_call_id"),
        Index("ix_trace_spans_request_id", "request_id"),
        # Partial so a cleared span leaves it; otherwise each batch steps over every span it has
        # already cleared.
        Index(
            "ix_trace_spans_workspace_sealed",
            "workspace_id",
            postgresql_where=text("content_sealed IS NOT NULL"),
            sqlite_where=text("content_sealed IS NOT NULL"),
        ),
    )

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    trace_id: Mapped[str] = mapped_column(String(TRACE_ID_MAX_LENGTH), primary_key=True)
    span_id: Mapped[str] = mapped_column(String(TRACE_ID_MAX_LENGTH), primary_key=True)
    parent_span_id: Mapped[str | None] = mapped_column(String(TRACE_ID_MAX_LENGTH))
    kind: Mapped[str] = mapped_column(String)
    origin: Mapped[str] = mapped_column(String)
    name: Mapped[str] = mapped_column(String)
    operation: Mapped[str | None] = mapped_column(String)
    # Null for a client-run tool, whose start the requesting step's end stands in for.
    start_time: Mapped[datetime | None] = mapped_column(UtcDateTime())
    end_time: Mapped[datetime | None] = mapped_column(UtcDateTime())
    duration_ms: Mapped[int | None] = mapped_column()
    outcome: Mapped[str] = mapped_column(String)
    recovered: Mapped[bool] = mapped_column(default=False, server_default=false())
    error_class: Mapped[str | None] = mapped_column(String)
    error_code: Mapped[str | None] = mapped_column(String)
    error_reason: Mapped[str | None] = mapped_column(String)
    routing_attributes: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    cancelled: Mapped[bool | None] = mapped_column()
    opens_turn: Mapped[bool] = mapped_column(default=False, server_default=false())
    model: Mapped[str | None] = mapped_column(String)
    provider: Mapped[str | None] = mapped_column(String)
    input_tokens: Mapped[int | None] = mapped_column()
    output_tokens: Mapped[int | None] = mapped_column()
    cache_read_tokens: Mapped[int | None] = mapped_column()
    cache_write_tokens: Mapped[int | None] = mapped_column()
    reasoning_tokens: Mapped[int | None] = mapped_column()
    cost_snapshot: Mapped[Decimal | None] = mapped_column(UsdCost())
    tool_name: Mapped[str | None] = mapped_column(String)
    tool_type: Mapped[str | None] = mapped_column(String)
    tool_call_id: Mapped[str | None] = mapped_column(String)
    # The gateway's ``Otari-Request-ID``, the join to ``usage_logs.request_group_id``.
    request_id: Mapped[str | None] = mapped_column(String(TRACE_ID_MAX_LENGTH))
    otel_trace_id: Mapped[str | None] = mapped_column(String(TRACE_ID_MAX_LENGTH))
    otel_span_id: Mapped[str | None] = mapped_column(String(TRACE_ID_MAX_LENGTH))
    attributes: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    # Sealed under a per-session data key by ``services.traces._content`` (or an older bare
    # OTARI_SECRET_KEY token); kept only where both deployment and workspace keep content.
    content_sealed: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class TraceGuardrailDefinition(Base):
    """A gate span names the version it was checked against by fingerprint, recomputed from the
    gates on store and never changed after.
    """

    __tablename__ = "trace_guardrail_definitions"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    gates: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class TraceContentShare(Base):
    """Without one, a session's content opens only for its owner. The audience is a role, never a
    person: the organization's owners and admins, or the deployment's operator.
    """

    __tablename__ = "trace_content_shares"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "trace_id"],
            ["traces.workspace_id", "traces.trace_id"],
            ondelete="CASCADE",
            name="fk_trace_content_shares_trace",
        ),
        CheckConstraint(
            "audience IN ('organization_admins', 'deployment_operator')", name="check_trace_content_shares_audience"
        ),
        Index("ix_trace_content_shares_trace", "workspace_id", "trace_id"),
        # At most one running share per audience; the index is partial so ended shares keep their
        # read history, and the owner's barrier row serializes staging.
        Index(
            "uq_trace_content_shares_running",
            "workspace_id",
            "trace_id",
            "audience",
            unique=True,
            postgresql_where=text("revoked_at IS NULL"),
            sqlite_where=text("revoked_at IS NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    trace_id: Mapped[str] = mapped_column(String(TRACE_ID_MAX_LENGTH))
    audience: Mapped[str] = mapped_column(String(32))
    note: Mapped[str | None] = mapped_column(String(SHARE_NOTE_MAX_LENGTH))
    # Null once that account is gone; reading through it then stops because a gone account is no
    # workspace member.
    shared_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="SET NULL"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
    revoked_at: Mapped[datetime | None] = mapped_column(UtcDateTime())


class TraceContentRead(Base):
    """Names the session with no foreign key, so the record outlives the session and its share; an
    erasure clears whose session it was.
    """

    __tablename__ = "trace_content_reads"
    __table_args__ = (
        Index("ix_trace_content_reads_share_read_at", "share_id", "read_at"),
        Index("ix_trace_content_reads_session_user_id", "session_user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # Cleared when the share goes with its session. No index of its own: the composite above starts
    # with this column and serves the foreign key's checks.
    share_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("trace_content_shares.id", ondelete="SET NULL"))
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    trace_id: Mapped[str] = mapped_column(String(TRACE_ID_MAX_LENGTH))
    session_user_id: Mapped[str | None] = mapped_column(String)
    audience: Mapped[str] = mapped_column(String(32))
    reader_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="SET NULL"), index=True
    )
    # Kept as it was at the read, so the record still says who read once they are gone.
    reader_email: Mapped[str] = mapped_column(String(320))
    read_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class TraceContentBarrier(Base):
    """Turning content off and deleting it both advance the generation, and a write stores content
    only on the current one.
    """

    __tablename__ = "trace_content_barriers"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    generation: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")


class TraceUserBarrier(Base):
    """Erasure sets ``erased_at`` and deletes in one transaction; each write locks the row of every
    user it stores for.
    """

    __tablename__ = "trace_user_barriers"
    # A write makes a row for every user it stores for, so the table grows with traffic between
    # sweeps and a scan of it would too.
    __table_args__ = (Index("ix_trace_user_barriers_erased_at", "erased_at"),)

    user_id: Mapped[str] = mapped_column(String, primary_key=True)
    erased_at: Mapped[datetime | None] = mapped_column(UtcDateTime())


class TraceBreakGlassRead(Base):
    """Written before the content is opened, with no foreign key to the session or organization, so
    an organization cannot delete the record of the deployment's access.
    """

    __tablename__ = "trace_break_glass_reads"
    __table_args__ = (
        CheckConstraint("kind IN ('organization', 'deployment')", name="check_trace_break_glass_reads_kind"),
        Index("ix_trace_break_glass_reads_organization_read_at", "organization_id", "read_at"),
        Index("ix_trace_break_glass_reads_read_at", "read_at"),
        Index("ix_trace_break_glass_reads_session_user_id", "session_user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # ``organization`` for an organization owner, ``deployment`` for the deployment's operator.
    kind: Mapped[str] = mapped_column(String(16))
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    trace_id: Mapped[str] = mapped_column(String(TRACE_ID_MAX_LENGTH))
    session_user_id: Mapped[str | None] = mapped_column(String)
    reader_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="SET NULL"), index=True
    )
    reader_email: Mapped[str] = mapped_column(String(320))
    reason: Mapped[str] = mapped_column(String(BREAK_GLASS_REASON_MAX_LENGTH))
    reference: Mapped[str | None] = mapped_column(String(BREAK_GLASS_REFERENCE_MAX_LENGTH))
    read_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
