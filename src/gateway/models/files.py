import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, CheckConstraint, DateTime, ForeignKey, Index, Uuid, false, text
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime


def new_file_id() -> str:
    return f"file-{uuid.uuid4().hex}"


class FileObject(Base):
    """``workspace_id`` is independent of ``user_id`` so a workspace-confined key never reaches
    another workspace's files.
    """

    __tablename__ = "file_objects"
    __table_args__ = (
        # The listing's shape: the tenant predicates, then the keyset sort the cursor pages on. The
        # second serves a master-key listing that names no workspace.
        Index(
            "ix_file_objects_user_workspace_created",
            "user_id",
            "workspace_id",
            "created_at",
            "id",
        ),
        Index("ix_file_objects_user_created", "user_id", "created_at", "id"),
        Index(
            "ix_file_objects_pending_since",
            "pending_since",
            postgresql_where=text("pending_since IS NOT NULL"),
            sqlite_where=text("pending_since IS NOT NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=new_file_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    # Existing rows were backfilled onto the deployment's default workspace, where a master-key
    # upload also lands.
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    filename: Mapped[str] = mapped_column()
    mime_type: Mapped[str] = mapped_column()
    bytes: Mapped[int] = mapped_column()
    purpose: Mapped[str] = mapped_column(default="user_data")
    storage_ref: Mapped[str | None] = mapped_column(nullable=True)
    provider: Mapped[str | None] = mapped_column(nullable=True)
    provider_instance: Mapped[str | None] = mapped_column(nullable=True)
    provider_container_id: Mapped[str | None] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True)
    pending_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None, index=True)
    # Set when the upload was admitted on its owner's own allowance (a plan the
    # billing port grants), so the row counts against that owner rather than
    # against its workspace. It stays set if the plan lapses.
    owner_allowance: Mapped[bool] = mapped_column(default=False, server_default=false())

    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)


class FileProviderCopy(Base):
    """Otari's store is the source of truth; the copy is a cache the provider expires at
    ``expires_at``.
    """

    __tablename__ = "file_provider_copies"
    __table_args__ = (
        CheckConstraint(
            "(pending_since IS NULL AND provider_file_id IS NOT NULL AND expires_at IS NOT NULL)"
            " OR (pending_since IS NOT NULL AND provider_file_id IS NULL)",
            name="ck_file_provider_copies_pending_or_confirmed",
        ),
        Index("ix_file_provider_copies_file_account", "file_id", "account_identity"),
        Index("ix_file_provider_copies_credential_workspace_id", "credential_workspace_id"),
        Index(
            "ix_file_provider_copies_pending_since",
            "pending_since",
            postgresql_where=text("pending_since IS NOT NULL"),
            sqlite_where=text("pending_since IS NOT NULL"),
        ),
        Index(
            "ix_file_provider_copies_expires_at",
            "expires_at",
            postgresql_where=text("pending_since IS NULL"),
            sqlite_where=text("pending_since IS NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    file_id: Mapped[str] = mapped_column(ForeignKey("file_objects.id", ondelete="CASCADE"))
    account_identity: Mapped[str] = mapped_column()
    provider: Mapped[str] = mapped_column()
    provider_instance: Mapped[str] = mapped_column()
    # CASCADE rather than the RESTRICT a file uses: a copy is a cache and should not hold up a
    # workspace deletion.
    credential_workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspace.id", ondelete="CASCADE"))
    provider_file_id: Mapped[str | None] = mapped_column(default=None)
    expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime, default=None)
    pending_since: Mapped[datetime | None] = mapped_column(UtcDateTime, default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=lambda: datetime.now(UTC))
