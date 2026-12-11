"""ORM tables for importing an account from another gateway: each plan, and the ledger of what imports created."""

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import JSON, CheckConstraint, ForeignKey, Index, String, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime

RunStatus = Literal["planned", "applying", "applied", "partially_applied", "failed"]
RUN_PLANNED: RunStatus = "planned"
RUN_APPLYING: RunStatus = "applying"
RUN_APPLIED: RunStatus = "applied"
RUN_PARTIALLY_APPLIED: RunStatus = "partially_applied"
# An apply that ended in an error before its keys committed; the plan may be applied again until it expires.
RUN_FAILED: RunStatus = "failed"


class AccountImportRun(Base):
    """One plan of an import and, once applied, its outcome.

    ``plan`` is the plan as the caller saw it, with no secret in it, dropped once
    the run finishes. The source credential is never stored: ``token_sha256`` is
    its one-way digest, enough to tell that a key sent again at apply is the one
    the plan was read with.
    """

    __tablename__ = "account_import_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('planned', 'applying', 'applied', 'partially_applied', 'failed')",
            name="ck_account_import_runs_status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(), ForeignKey("organization.id", ondelete="CASCADE"), index=True
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid(), ForeignKey("workspace.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(String(32))
    token_sha256: Mapped[str] = mapped_column(String(64))
    plan: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    status: Mapped[str] = mapped_column(String(24), default=RUN_PLANNED, server_default=RUN_PLANNED)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(), ForeignKey("user.id", ondelete="SET NULL"), index=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
    # Indexed: expired plans of every organization are purged by it.
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    applied_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)


class AccountImportItem(Base):
    """What an import created from one item of the source account.

    The unique index lets each source item be created once per organization, which
    is what keeps a second import from creating it again. The row outlives its run:
    a purged plan or a deleted workspace leaves ``run_id`` null, never the target
    unrecorded.
    """

    __tablename__ = "account_import_items"
    __table_args__ = (
        Index("uq_account_import_items_source", "organization_id", "source", "source_kind", "source_id", unique=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(), ForeignKey("account_import_runs.id", ondelete="SET NULL"), index=True, default=None
    )
    # Indexed by the unique index, which leads with it.
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid(), ForeignKey("organization.id", ondelete="CASCADE"))
    source: Mapped[str] = mapped_column(String(32))
    source_kind: Mapped[str] = mapped_column(String(32))
    source_id: Mapped[str] = mapped_column(String(128))
    target_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
