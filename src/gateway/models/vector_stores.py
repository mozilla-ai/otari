"""No table holds document text or vectors; those go to the customer's vector database via any-
vector.
"""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime
from gateway.models.money import UsdCost


def new_vector_store_id() -> str:
    return f"vs_{uuid.uuid4().hex}"


def new_vector_store_reindex_id() -> str:
    return f"vsri_{uuid.uuid4().hex}"


def collection_name_for(vector_store_id: str, index_version: int) -> str:
    """The version is in the name so a re-index can build the next collection beside the one still
    being searched.
    """
    return f"otari_{vector_store_id}_v{index_version}"


def collection_beside(collection: str, vector_store_id: str, index_version: int, other_version: int) -> str:
    """The store's collection for ``other_version``, given the one for ``index_version``. What a store that changed its
    collection's name added to it is in the names of all its versions: names change only before the first is recorded.
    """
    base = collection_name_for(vector_store_id, index_version)
    added = collection.removeprefix(base) if collection.startswith(base) else ""
    return collection_name_for(vector_store_id, other_version) + added


class VectorStoreFileStatus(StrEnum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RemovalGivenUp(StrEnum):
    """Why a removal from a vector database was given up and listed with the forgotten stores."""

    # The connection was gone with nothing kept of it, as for a removal written before it was kept.
    CONNECTION_REMOVED = "connection_removed"
    # The deployment's database is not configured, or is another one now.
    DATABASE_CHANGED = "database_changed"
    # The deployment does not allow workspaces a database of this kind, so it was not contacted.
    DATABASE_NOT_ALLOWED = "database_not_allowed"
    UNREACHABLE = "unreachable"


class VectorStoreVisibility(StrEnum):
    """Who in a store's workspace reaches it: its creator's keys alone, or every key of the workspace."""

    PRIVATE = "private"
    WORKSPACE = "workspace"


class VectorStoreJobStatus(StrEnum):
    """``queued`` is the only status a worker claims."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VectorStoreJobKind(StrEnum):
    INGEST_FILE = "ingest_file"
    # One per run: it prepares the next index, queues the files, moves the store and drops the old index.
    REINDEX_STORE = "reindex_store"
    REINDEX_FILE = "reindex_file"


class VectorStoreReindexStatus(StrEnum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    # Waits for somebody to resume or cancel it, with everything done so far kept.
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VectorStoreReindexReason(StrEnum):
    """Why a run is paused or failed."""

    API_KEY = "api_key"
    BUDGET = "budget"
    ACCESS = "access"
    EMBEDDING_MODEL = "embedding_model"
    EMBEDDING_DIMENSION = "embedding_dimension"
    VECTOR_DATABASE = "vector_database"
    FILES_FAILED = "files_failed"
    NOTHING_TO_CHANGE = "nothing_to_change"
    UNEXPECTED = "unexpected"


# How long uploads to a store wait, at most, for the last files of a run.
LONGEST_CLOSING = timedelta(minutes=5)
ACTIVE_REINDEX = (
    VectorStoreReindexStatus.QUEUED,
    VectorStoreReindexStatus.IN_PROGRESS,
    VectorStoreReindexStatus.PAUSED,
)


def _now() -> datetime:
    return datetime.now(UTC)


class VectorDatabaseConnection(Base):
    """``api_base`` is a tenant's, held to public addresses on write; ``last_probe_error`` is an
    any-vector error tag, never database text.
    """

    __tablename__ = "vector_database_connections"
    __table_args__ = (UniqueConstraint("workspace_id", name="uq_vector_database_connections_workspace_id"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    api_base: Mapped[str] = mapped_column(String(1024), nullable=False)
    region: Mapped[str | None] = mapped_column(String(64), default=None)
    encrypted_api_key: Mapped[str | None] = mapped_column(Text, default=None)
    ca_certificate: Mapped[str | None] = mapped_column(Text, default=None)
    last4: Mapped[str | None] = mapped_column(String(8), default=None)
    default_embedding_model: Mapped[str | None] = mapped_column(String(255), default=None)
    default_embedding_dimension: Mapped[int | None] = mapped_column(Integer, default=None)
    last_probe_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    last_probe_ok: Mapped[bool | None] = mapped_column(default=None)
    last_probe_error: Mapped[str | None] = mapped_column(String(64), default=None)
    capabilities: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    # Bumped whenever the last test is forgotten, so a test that started before cannot record its answer after.
    revision: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, onupdate=_now, server_default=func.now())


# Named, so a workspace delete it refuses can say that vector stores are what holds the workspace.
VECTOR_STORE_WORKSPACE_FK = "fk_vector_stores_workspace"


class VectorStore(Base):
    """``embedding_target`` pins the ``instance:model`` the first ingestion resolved, so a later alias or
    routing change never mixes two models' vectors. ``operator_database`` names the operator's database
    by provider and address digest, never its key, so a store is never looked for on another.

    ``created_by`` is None for a store made before it was recorded, and once the creator's account is
    deleted: no key then reaches a private store, only a workspace manager's delete or forget.
    """

    __tablename__ = "vector_stores"
    __table_args__ = (
        Index("ix_vector_stores_workspace_created", "workspace_id", "created_at", "id"),
        Index("ix_vector_stores_connection_id", "connection_id"),
        Index("ix_vector_stores_created_by", "created_by"),
        CheckConstraint("visibility IN ('private', 'workspace')", name="ck_vector_stores_visibility"),
        CheckConstraint("index_version >= 1", name="ck_vector_stores_index_version"),
        CheckConstraint(
            "next_index_version IS NULL OR next_index_version <> index_version",
            name="ck_vector_stores_next_index_version",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_vector_store_id)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="RESTRICT", name=VECTOR_STORE_WORKSPACE_FK), nullable=False
    )
    connection_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("vector_database_connections.id", ondelete="RESTRICT"), default=None
    )
    operator_database: Mapped[str | None] = mapped_column(String(128), default=None)
    created_by: Mapped[str | None] = mapped_column(
        String, ForeignKey("users.user_id", ondelete="SET NULL", name="fk_vector_stores_created_by"), default=None
    )
    visibility: Mapped[str] = mapped_column(
        String(16), nullable=False, default=VectorStoreVisibility.PRIVATE, server_default=VectorStoreVisibility.PRIVATE
    )
    name: Mapped[str | None] = mapped_column(String(512), default=None)
    metadata_: Mapped[dict[str, str]] = mapped_column("metadata", JSON, default=dict)
    # OpenAI's ``expires_after``: ``{"anchor": "last_active_at", "days": N}``.
    expires_after: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    last_active_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)
    collection_created: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    # Where ingestion makes the collection, at a provider with regions.
    collection_region: Mapped[str | None] = mapped_column(String(64), default=None)
    # The connection's ``revision`` that ``collection_name`` was chosen under, at a hosted provider. Under another,
    # maybe another account's, a collection not recorded yet gets a new name.
    collection_revision: Mapped[int | None] = mapped_column(Integer, default=None)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_target: Mapped[str | None] = mapped_column(String(), default=None)
    # Set when a delete of the store starts. From then on no worker sends it anything; the row goes once its
    # collections are dropped, and stays, marked, when that fails, so the same delete can be made again.
    removing_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    embedding_dimension: Mapped[int | None] = mapped_column(Integer, default=None)
    embedding_dimension_requested: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    # The most tokens the model takes in one text, where Otari knows it: some models ignore the rest silently.
    embedding_text_limit: Mapped[int | None] = mapped_column(Integer, default=None)
    index_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    next_index_version: Mapped[int | None] = mapped_column(Integer, default=None)
    next_embedding_model: Mapped[str | None] = mapped_column(String(255), default=None)
    next_embedding_dimension: Mapped[int | None] = mapped_column(Integer, default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, onupdate=_now, server_default=func.now())


class VectorStoreFile(Base):
    """No foreign key to ``file_objects`` because this row must outlive the file to find its chunks
    for deletion. A search counts a chunk only when its ``ingestion_id`` is the file's
    ``published_generation``, so a late write under an abandoned generation is never found.

    ``attached_by`` is kept here because the file's own row is swept once the file is deleted. None is
    read as somebody other than the store's creator.
    """

    __tablename__ = "vector_store_files"
    __table_args__ = (
        CheckConstraint(
            "status IN ('in_progress', 'completed', 'failed', 'cancelled')", name="ck_vector_store_files_status"
        ),
        Index("ix_vector_store_files_store_created", "vector_store_id", "created_at", "file_id"),
        # A user's deletion sets their attachments' user to null, which finds them through this.
        Index("ix_vector_store_files_attached_by", "attached_by"),
    )

    vector_store_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("vector_stores.id", ondelete="CASCADE"), primary_key=True
    )
    file_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    attached_by: Mapped[str | None] = mapped_column(
        String, ForeignKey("users.user_id", ondelete="SET NULL", name="fk_vector_store_files_attached_by"), default=None
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=VectorStoreFileStatus.IN_PROGRESS)
    last_error_code: Mapped[str | None] = mapped_column(String(64), default=None)
    last_error_message: Mapped[str | None] = mapped_column(String(1024), default=None)
    attributes: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    chunking_strategy: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # At most about 32 MiB: extraction stops at 16 MiB of text, and overlap repeats no more than half of a chunk.
    usage_bytes: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    index_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    published_generation: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    # Set when the attachment's removal starts, as the store's ``removing_at`` is for a store's deletion.
    removing_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, onupdate=_now, server_default=func.now())


class VectorStoreFilePublication(Base):
    """The generation of a file that one index of its store serves, so a file can be ready in the next index
    while the current one still serves it.

    The file's own ``index_version`` and ``published_generation`` count first for the index they name: an instance
    of the version before this table writes only those.
    """

    __tablename__ = "vector_store_file_publications"
    __table_args__ = (
        ForeignKeyConstraint(
            ["vector_store_id", "file_id"],
            ["vector_store_files.vector_store_id", "vector_store_files.file_id"],
            ondelete="CASCADE",
            name="fk_vector_store_file_publications_file",
        ),
    )

    vector_store_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    file_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    index_version: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    generation: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    usage_bytes: Mapped[int] = mapped_column(Integer, nullable=False)


class VectorStoreChunk(Base):
    """Recorded before the chunks are written, so every id that can reach the tenant's database is on
    record first.
    """

    __tablename__ = "vector_store_chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["vector_store_id", "file_id"],
            ["vector_store_files.vector_store_id", "vector_store_files.file_id"],
            ondelete="CASCADE",
            name="fk_vector_store_chunks_file",
        ),
    )

    vector_store_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    file_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    index_version: Mapped[int] = mapped_column(Integer, primary_key=True)
    chunk_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    generation: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)


class VectorStoreJob(Base):
    """``attempts`` is the claim's fence: a worker writes only while the row still holds the attempt it
    claimed. Attempts share a ``generation`` until the file would be cut or embedded otherwise, so a late
    write can only repeat a chunk, never change one.
    """

    __tablename__ = "vector_store_jobs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["vector_store_id", "file_id"],
            ["vector_store_files.vector_store_id", "vector_store_files.file_id"],
            ondelete="CASCADE",
            name="fk_vector_store_jobs_file",
        ),
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name="ck_vector_store_jobs_status",
        ),
        ForeignKeyConstraint(
            ["vector_store_id"], ["vector_stores.id"], ondelete="CASCADE", name="fk_vector_store_jobs_store"
        ),
        CheckConstraint(
            "(kind = 'ingest_file' AND file_id IS NOT NULL AND reindex_id IS NULL) "
            "OR (kind = 'reindex_file' AND file_id IS NOT NULL AND reindex_id IS NOT NULL) "
            "OR (kind = 'reindex_store' AND file_id IS NULL AND reindex_id IS NOT NULL)",
            name="ck_vector_store_jobs_kind",
        ),
        ForeignKeyConstraint(
            ["reindex_id"], ["vector_store_reindexes.id"], ondelete="CASCADE", name="fk_vector_store_jobs_reindex"
        ),
        Index("ix_vector_store_jobs_file", "vector_store_id", "file_id"),
        Index("ix_vector_store_jobs_reindex", "reindex_id", "status"),
        Index("ix_vector_store_jobs_api_key", "api_key_id"),
        Index("ix_vector_store_jobs_user", "user_id"),
        Index(
            "ix_vector_store_jobs_queued",
            "run_after",
            postgresql_where=text("status = 'queued'"),
            sqlite_where=text("status = 'queued'"),
        ),
        # The lease reclaim's shape: running jobs by how long since they last reported.
        Index(
            "ix_vector_store_jobs_running",
            "heartbeat_at",
            postgresql_where=text("status = 'running'"),
            sqlite_where=text("status = 'running'"),
        ),
        # The retention sweep's shape: failed jobs whose kept chunks are due to go.
        Index(
            "ix_vector_store_jobs_kept",
            "kept_until",
            postgresql_where=text("kept_until IS NOT NULL"),
            sqlite_where=text("kept_until IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    vector_store_id: Mapped[str] = mapped_column(String(64), nullable=False)
    generation: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    file_id: Mapped[str | None] = mapped_column(String(255), default=None)
    kind: Mapped[str] = mapped_column(String(32), nullable=False, default=VectorStoreJobKind.INGEST_FILE)
    reindex_id: Mapped[str | None] = mapped_column(String(64), default=None)
    # The run's ``pauses`` as the file failed: before which pause that was, whatever the workers' clocks say.
    failed_after_pauses: Mapped[int | None] = mapped_column(Integer, default=None)
    # Whoever resumed the re-index agreed to leave this failed file out.
    waived: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL", name="fk_vector_store_jobs_api_key"), default=None
    )
    user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL", name="fk_vector_store_jobs_user"), default=None
    )
    client_country: Mapped[str | None] = mapped_column(String(2), default=None)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=VectorStoreJobStatus.QUEUED)
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    uncounted_attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    run_after: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    claimed_by: Mapped[str | None] = mapped_column(String(255), default=None)
    claimed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    heartbeat_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    checkpoint: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # Of a re-index's file that failed; an upload's is on the file itself.
    last_error_code: Mapped[str | None] = mapped_column(String(64), default=None)
    last_error: Mapped[str | None] = mapped_column(String(1024), default=None)
    kept_until: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, onupdate=_now, server_default=func.now())


class VectorStoreReindex(Base):
    """One run moving a store to another embedding model: the next index is built beside the one searched, then the
    store's row names it. ``api_key_id`` is the key that pays, and acts for every file.

    ``wait_until`` holds the run's files back after a rate limit. While ``closing_since`` is set, uploads to the store
    wait so the last files can catch up; ``close_after`` is the earliest it may be set again. The old index stays
    until ``old_index_kept_until``.

    A run that takes the store back to the index another left names that run in ``rolls_back``. Once it completes,
    the other has no old index any more: its ``old_index_kept_until`` is None again.
    """

    __tablename__ = "vector_store_reindexes"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'in_progress', 'paused', 'completed', 'failed', 'cancelled')",
            name="ck_vector_store_reindexes_status",
        ),
        Index("ix_vector_store_reindexes_version", "vector_store_id", "to_index_version"),
        Index(
            "uq_vector_store_reindexes_active",
            "vector_store_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'in_progress', 'paused')"),
            sqlite_where=text("status IN ('queued', 'in_progress', 'paused')"),
        ),
        Index("ix_vector_store_reindexes_api_key", "api_key_id"),
        Index("ix_vector_store_reindexes_user", "user_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_vector_store_reindex_id)
    vector_store_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("vector_stores.id", ondelete="CASCADE", name="fk_vector_store_reindexes_store"),
        nullable=False,
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL", name="fk_vector_store_reindexes_api_key"), default=None
    )
    user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL", name="fk_vector_store_reindexes_user"), default=None
    )
    client_country: Mapped[str | None] = mapped_column(String(2), default=None)
    rolls_back: Mapped[str | None] = mapped_column(String(64), default=None)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=VectorStoreReindexStatus.QUEUED)
    reason: Mapped[str | None] = mapped_column(String(32), default=None)
    error: Mapped[str | None] = mapped_column(String(1024), default=None)
    from_index_version: Mapped[int] = mapped_column(Integer, nullable=False)
    from_collection: Mapped[str] = mapped_column(String(255), nullable=False)
    from_embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    from_embedding_target: Mapped[str | None] = mapped_column(String(), default=None)
    from_embedding_dimension: Mapped[int | None] = mapped_column(Integer, default=None)
    from_dimension_requested: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    from_text_limit: Mapped[int | None] = mapped_column(Integer, default=None)
    to_index_version: Mapped[int] = mapped_column(Integer, nullable=False)
    # Named once, when the run starts: a name built later could differ if the store's own changed meanwhile.
    to_collection: Mapped[str] = mapped_column(String(255), nullable=False)
    # Set before the call that makes it: from then on it may exist, in the account the key was for.
    to_collection_attempted: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    to_embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    to_embedding_target: Mapped[str | None] = mapped_column(String(), default=None)
    to_embedding_dimension: Mapped[int | None] = mapped_column(Integer, default=None)
    to_dimension_requested: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    to_text_limit: Mapped[int | None] = mapped_column(Integer, default=None)
    skip_failed_files: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    pauses: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    estimated_cost: Mapped[Decimal | None] = mapped_column(UsdCost(), default=None)
    # None until a call that had a price.
    cost: Mapped[Decimal | None] = mapped_column(UsdCost(), default=None)
    closing_since: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    wait_until: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    rate_limited_since: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    close_after: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    completed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    old_index_kept_until: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    old_index_removed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, onupdate=_now, server_default=func.now())


class ForgottenVectorStore(Base):
    """What Otari left in a tenant's database and no longer tries to delete: a store a workspace manager forgot,
    whose rows went without reaching the database, or a removal a worker gave up on (``reason``). A record with a
    ``file_id`` is of that file's chunks under ``generations`` in the listed collections; one without is of the
    collections whole.

    ``created_by`` has no foreign key because the record outlives the store's creator.
    """

    __tablename__ = "forgotten_vector_stores"
    __table_args__ = (
        Index("ix_forgotten_vector_stores_workspace", "workspace_id", "forgotten_at"),
        CheckConstraint("visibility IN ('private', 'workspace')", name="ck_forgotten_vector_stores_visibility"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    vector_store_id: Mapped[str] = mapped_column(String(64), nullable=False)
    vector_store_name: Mapped[str | None] = mapped_column(String(512), default=None)
    connection_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    api_base: Mapped[str | None] = mapped_column(String(1024), default=None)
    collection_names: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    forgotten_by: Mapped[str] = mapped_column(String(255), nullable=False)
    created_by: Mapped[str | None] = mapped_column(String(255), default=None)
    visibility: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default=VectorStoreVisibility.PRIVATE.value,
        server_default=VectorStoreVisibility.PRIVATE.value,
    )
    forgotten_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    # Set when the record is of one file's chunks rather than a whole store's collections.
    file_id: Mapped[str | None] = mapped_column(String(255), default=None)
    generations: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    # Why Otari stopped trying to delete it; None when a workspace manager forgot the store.
    reason: Mapped[str | None] = mapped_column(String(32), default=None)


class VectorStoreLeftover(Base):
    """What a removed store or attachment left in the tenant's database, for a worker to delete.

    A removal answers at once and writes one of these in the transaction that drops Otari's rows. For a file,
    ``file_id`` and ``generations`` name its chunks (every generation its attachment wrote under, never a later
    attachment's), and ``chunk_ids`` lists their recorded ids for a database that cannot delete by filter. For a
    store, ``file_id`` is None and ``collection_names`` lists the collections to drop. ``connection_id`` and
    ``operator_database`` say which database, as the store had them, and ``provider`` and ``api_base`` (without
    secrets) where it was, for the record a removal given up leaves once the connection is gone.

    A write a worker sent before the removal can land after the first delete, so a second one follows once
    ``late_writes_until`` has passed; the row goes after it. ``run_after`` is when a worker may take the row next,
    and is pushed past the attempt while one holds it. ``attempts`` counts claims and fences what each records;
    ``failures`` counts the failed tries since the last delete that worked, and sets the wait. No foreign keys:
    the record outlives the store, the attachment and the connection. ``kept_database_id`` names the
    :class:`VectorStoreRemovalDatabase` to reach once the connection was deleted or re-pointed.
    """

    __tablename__ = "vector_store_leftovers"
    __table_args__ = (
        Index("ix_vector_store_leftovers_removed", "removed_at"),
        Index("ix_vector_store_leftovers_due", "run_after"),
        Index("ix_vector_store_leftovers_connection", "connection_id"),
        Index("ix_vector_store_leftovers_kept_database", "kept_database_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    vector_store_id: Mapped[str] = mapped_column(String(64), nullable=False)
    file_id: Mapped[str | None] = mapped_column(String(255), default=None)
    connection_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    operator_database: Mapped[str | None] = mapped_column(String(128), default=None)
    provider: Mapped[str | None] = mapped_column(String(64), default=None)
    api_base: Mapped[str | None] = mapped_column(String(1024), default=None)
    collection_names: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    generations: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    chunk_ids: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    removed_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    failures: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    run_after: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    late_writes_until: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    deleted_once: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    # A salted digest of the deployment's key that delete used, at a hosted provider, where another key may be another
    # account's.
    deleted_account: Mapped[str | None] = mapped_column(String(64), default=None)
    # Whether the store's collection was known to exist, so that not finding it is no proof it was deleted.
    collection_created: Mapped[bool | None] = mapped_column(default=None)
    last_error: Mapped[str | None] = mapped_column(String(64), default=None)
    # The store's, as it was removed, for the record a removal given up leaves: who may read it.
    visibility: Mapped[str] = mapped_column(
        String(16), nullable=False, default=VectorStoreVisibility.PRIVATE, server_default=VectorStoreVisibility.PRIVATE
    )
    created_by: Mapped[str | None] = mapped_column(String(255), default=None)
    vector_store_name: Mapped[str | None] = mapped_column(String(512), default=None)
    kept_database_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)


class VectorStoreRemovalDatabase(Base):
    """A deleted or re-pointed connection's database as it was, kept only for the removals still waiting on it.

    Nothing but the removal workers reads it: it is not a connection, so no API path lists, tests or attaches to
    it. The key stays encrypted as the connection held it. The worker that finishes or gives up the last removal
    naming it deletes it in that transaction, within a day of the removal at most. No foreign keys: it outlives
    the connection and the workspace.
    """

    __tablename__ = "vector_store_removal_databases"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    # The workspace may be gone: an account erasure releasing the organization still finds the key by it.
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    connection_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    api_base: Mapped[str] = mapped_column(String(1024), nullable=False)
    encrypted_api_key: Mapped[str | None] = mapped_column(Text, default=None)
    ca_certificate: Mapped[str | None] = mapped_column(Text, default=None)
    capabilities: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    kept_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
