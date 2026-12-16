import uuid
from datetime import UTC, datetime

from sqlalchemy import Boolean, CheckConstraint, Float, Integer, LargeBinary, String, Text, Uuid, false, func
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime

SYNC_STATE_ROW_ID = 1

SOURCE_REGISTRY = "registry"
SOURCE_CURATED = "curated"

OUTCOME_COMPLETE = "complete"
OUTCOME_PARTIAL = "partial"
OUTCOME_FAILED = "failed"


class McpCatalogServer(Base):
    """Deployment-wide and owned by the sync, which rewrites seen rows, deletes unseen ones and
    restores the bundled list each start; nothing a person decided lives here.
    """

    __tablename__ = "mcp_catalog_servers"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String, unique=True)
    title: Mapped[str] = mapped_column(String)
    description: Mapped[str | None] = mapped_column(Text, default=None)
    url: Mapped[str] = mapped_column(String, index=True)
    # The source says a call needs an Authorization header. False is "not declared", not "open".
    requires_token: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    website_url: Mapped[str | None] = mapped_column(String, default=None)
    icon_url: Mapped[str | None] = mapped_column(String, default=None)
    version: Mapped[str | None] = mapped_column(String, default=None)
    source: Mapped[str] = mapped_column(String, default=SOURCE_REGISTRY, server_default=SOURCE_REGISTRY)
    # As the sync that stored it judged; kept only so a search can list these first.
    is_official: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # The start of the sync that last listed this server, which is how a finished sync finds the ones it did not.
    last_seen_at: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))


class McpCatalogSyncState(Base):
    """Also the claim: a sync starts only for the replica whose conditional update set ``running``."""

    __tablename__ = "mcp_catalog_sync_state"
    __table_args__ = (CheckConstraint(f"id = {SYNC_STATE_ROW_ID}", name="ck_mcp_catalog_sync_state_one_row"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=SYNC_STATE_ROW_ID)
    sync_requested: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    running: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # Moved by every page a running sync stores. A running row whose heartbeat stopped belongs to a replica that died.
    heartbeat_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    next_sync_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    # When the crawl these counters describe began. A resumed crawl keeps it, so its rows share one ``last_seen_at``.
    crawl_started_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    # How many servers the catalog held when that crawl began, kept by a resumed crawl. A crawl that reaches the
    # last page removes nothing when it did not list most of these, however many new ones it added.
    servers_at_start: Mapped[int | None] = mapped_column(Integer, default=None)
    cursor: Mapped[str | None] = mapped_column(String, default=None)
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    last_completed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    outcome: Mapped[str | None] = mapped_column(String, default=None)
    error: Mapped[str | None] = mapped_column(String, default=None)
    pages: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    fetched: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    kept: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    removed: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


LOGO_OK = "ok"
LOGO_MISSING = "missing"


class McpLogo(Base):
    """Keyed by ``catalog:<name>`` or, for a server added by URL, ``host:<host>``. Deployment-wide;
    an admin's own logo for a workspace's server is stored beside that server.
    """

    __tablename__ = "mcp_logos"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    status: Mapped[str] = mapped_column(String)
    content: Mapped[bytes | None] = mapped_column(LargeBinary, default=None)
    content_type: Mapped[str | None] = mapped_column(String, default=None)
    # A digest of ``content``; the served URL carries it, so a changed logo is a new URL.
    etag: Mapped[str | None] = mapped_column(String, default=None)
    # 0 to 1; null when it could not be told or the logo carries its own background.
    luminance: Mapped[float | None] = mapped_column(Float, default=None)
    source_url: Mapped[str | None] = mapped_column(String, default=None)
    fetched_at: Mapped[datetime] = mapped_column(UtcDateTime())
    retry_at: Mapped[datetime] = mapped_column(UtcDateTime())
