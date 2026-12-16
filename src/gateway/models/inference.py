import uuid
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    Uuid,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime
from gateway.models.money import UsdCost

# SQLite sorts NULLs first and refuses NULLS FIRST in an index; PostgreSQL sorts them last unless
# told.
SWEEP_ORDER_OPS = {"settle_attempted_at": "NULLS FIRST"}
# The jobs the sweeps settle: those the deployment paid for. A locally funded job is accounted when
# it is read.
SWEPT_BATCHES = (
    "results_accounted_at IS NULL AND ended_at IS NULL"
    " AND (deployment_paid IS TRUE OR (deployment_paid IS NULL AND (held > 0 OR estimate IS NOT NULL)))"
)
SWEPT_VIDEO_JOBS = (
    "accounted_at IS NULL AND ended_at IS NULL AND (deployment_paid IS TRUE OR (deployment_paid IS NULL AND held > 0))"
)


class BatchRecord(Base):
    __tablename__ = "batches"

    id: Mapped[str] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column()
    # Non-null: this record is the ownership anchor. CASCADE: ``usage_logs`` remain the billing
    # history.
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    # NULL on older batches (master key only); SET NULL so an in-flight batch does not block a
    # workspace delete.
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="SET NULL"), index=True
    )
    model: Mapped[str] = mapped_column()
    # As declared at submission; result usage rows record this. NULL where the deployment did not
    # serve the batch, nothing was declared, or the row predates the column.
    data_location: Mapped[str | None] = mapped_column(String(16), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    # The atomic NULL -> now transition is the idempotency gate for billing and logging.
    results_accounted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Claimed on the organization's funds from creation until results are charged or the batch ends
    # without them.
    held: Mapped[Decimal | None] = mapped_column(UsdCost())
    hold_id: Mapped[str | None] = mapped_column(String(64))
    # Kept apart from the hold, which a plan-funded batch never places: a batch the provider stops
    # part way is charged its finished share of this.
    estimate: Mapped[Decimal | None] = mapped_column(UsdCost())
    # Settlement charges as creation was funded, whatever the provider's config says later. NULL for
    # a batch recorded before this column, which settles by the current config.
    deployment_paid: Mapped[bool | None] = mapped_column(Boolean)
    # Ended without results to account (failed, cancelled or expired), so the sweep stops asking.
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The sweep asks about the least recently tried first, so one that keeps failing holds back no
    # other.
    settle_attempted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index(
            "ix_batches_unsettled",
            "settle_attempted_at",
            "created_at",
            "id",
            postgresql_ops=SWEEP_ORDER_OPS,
            postgresql_where=text(SWEPT_BATCHES),
            sqlite_where=text(SWEPT_BATCHES),
        ),
    )


VIDEO_JOBS_TABLE = "video_jobs"


class VideoJobRecord(Base):
    """``accounted_at`` is NULL until the first retrieval that finds the job completed bills it;
    that atomic transition bills a job once.
    """

    __tablename__ = VIDEO_JOBS_TABLE

    id: Mapped[str] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column()
    model: Mapped[str] = mapped_column()
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    # The workspace the job was created in; its organization's credentials and rates are used by
    # every later call.
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="SET NULL"), index=True
    )
    # The length the request asked for, which prices the job when the provider reports none.
    seconds: Mapped[int | None] = mapped_column(Integer)
    # What the request asked for that a price's rules may name, stored because the job is billed
    # when it completes, after the request is gone. None where it did not say.
    resolution: Mapped[str | None] = mapped_column(String(64))
    aspect_ratio: Mapped[str | None] = mapped_column(String(64))
    input_video: Mapped[bool | None] = mapped_column(Boolean)
    generate_audio: Mapped[bool | None] = mapped_column(Boolean)
    # Decided when the job starts, so a key revoked since cannot change it.
    counts_toward_budget: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    # NULL for a job started before this was recorded.
    on_tenant_credential: Mapped[bool | None] = mapped_column(Boolean, default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    accounted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # A provider that renders inside the start call has no job to look up later, so its length,
    # charge and video location are kept here.
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_seconds: Mapped[int | None] = mapped_column(Integer)
    completed_cost: Mapped[Decimal | None] = mapped_column(UsdCost())
    output_url: Mapped[str | None] = mapped_column(Text)
    output_mime_type: Mapped[str | None] = mapped_column(String(255))
    # Claimed on the organization's funds from the job's start until it is charged or ends
    # uncharged.
    held: Mapped[Decimal | None] = mapped_column(UsdCost())
    hold_id: Mapped[str | None] = mapped_column(String(64))
    # Settlement charges as the start was funded, whatever the provider's config says later. NULL
    # for a job recorded before this column, which settles by the current config.
    deployment_paid: Mapped[bool | None] = mapped_column(Boolean)
    # Ended without a charge (it failed, or the sweep gave up), so the sweep stops asking.
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The sweep asks about the least recently tried first, so one that keeps failing holds back no
    # other.
    settle_attempted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index(
            "ix_video_jobs_unsettled",
            "settle_attempted_at",
            "created_at",
            "id",
            postgresql_ops=SWEEP_ORDER_OPS,
            postgresql_where=text(SWEPT_VIDEO_JOBS),
            sqlite_where=text(SWEPT_VIDEO_JOBS),
        ),
    )


IDEMPOTENCY_TABLE = "idempotency_keys"


class IdempotencyState(StrEnum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class IdempotencyRecord(Base):
    """Claimed ``in_progress`` before the provider call and ``completed`` on success; a failed
    request deletes its claim so a retry runs again, without double billing.
    """

    __tablename__ = IDEMPOTENCY_TABLE

    # ``key:<api key id>``, or ``master:<user id>`` for the master key, so two callers never see
    # each other's responses.
    scope: Mapped[str] = mapped_column(String(255), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), primary_key=True)
    # SHA-256 of the endpoint and canonical request body, so a key reused for a different request is
    # refused.
    request_hash: Mapped[str] = mapped_column(String(64))
    # Changes on every claim, so a request whose claim was taken over cannot complete or delete the
    # claim that replaced it.
    claim_token: Mapped[str] = mapped_column(String(36))
    state: Mapped[str] = mapped_column(String(16))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="CASCADE"), index=True)
    status_code: Mapped[int | None] = mapped_column(Integer)
    response_body: Mapped[str | None] = mapped_column(Text)
    response_headers: Mapped[dict[str, str] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    # Past this, an ``in_progress`` claim is presumed abandoned and a retry may take it over.
    locked_until: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


COUNTRY_DATABASE_TABLE = "country_database"


class StoredCountryDatabase(Base):
    """One row at most, held to ``id = 1``. A table of its own keeps the file's bytes out of every
    other query.
    """

    __tablename__ = COUNTRY_DATABASE_TABLE
    __table_args__ = (CheckConstraint("id = 1", name="ck_country_database_one_row"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False, default=1)
    content: Mapped[bytes] = mapped_column(LargeBinary)
    database_type: Mapped[str] = mapped_column(String(255))
    built_at: Mapped[datetime] = mapped_column(UtcDateTime())
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    uploaded_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
