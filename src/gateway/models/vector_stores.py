"""ORM tables for vector stores: the bookkeeping Otari keeps about chunks that live in a tenant's own database.

No table here holds document text or a vector. Those are written to the
customer's vector database through any-vector; these rows say which database,
which collection, which files and which chunk ids, so a file or a store can be
deleted there and a later re-index knows what it is replacing.
"""

import uuid
from datetime import UTC, datetime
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


def new_vector_store_id() -> str:
    """Mint the ID of a new vector store, in the ``vs_<hex>`` shape OpenAI serves."""
    return f"vs_{uuid.uuid4().hex}"


def collection_name_for(vector_store_id: str, index_version: int) -> str:
    """The collection one index of a store lives in, in the customer's database.

    The version is in the name so a re-index can build the next collection beside the one still being searched.
    """
    return f"otari_{vector_store_id}_v{index_version}"


class VectorStoreFileStatus(StrEnum):
    """Where a file stands in its store, in OpenAI's words."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VectorStoreVisibility(StrEnum):
    """Who in a store's workspace reaches it: its creator's keys alone, or every key of the workspace."""

    PRIVATE = "private"
    WORKSPACE = "workspace"


class VectorStoreJobStatus(StrEnum):
    """Where an ingestion job stands. ``queued`` is the only status a worker claims."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VectorStoreJobKind(StrEnum):
    """What a job does: ingest one file, or rebuild a whole store's index (a job with no file)."""

    INGEST_FILE = "ingest_file"
    REINDEX_STORE = "reindex_store"


def _now() -> datetime:
    return datetime.now(UTC)


class VectorDatabaseConnection(Base):
    """The vector database a workspace's stores write to, which the tenant runs and Otari only calls.

    One per workspace. ``api_base`` is a tenant's, so it is held to public
    addresses when written and dialed through the pinned client. ``encrypted_api_key``
    is Fernet-encrypted with ``OTARI_SECRET_KEY`` (``services/secret_box.py``) and never
    serialized; ``last4`` is what a person tells keys apart by.

    The ``last_probe_*`` columns and ``capabilities`` record the last connection
    test: ``last_probe_error`` is an error tag from any-vector, never text the
    database sent, since that can quote a tenant's documents.

    ``default_embedding_model`` and ``default_embedding_dimension`` are what a
    store created without naming a model is pinned to.

    CASCADE: the connection means nothing once its workspace is gone, and a store
    that still names it holds that deletion up first (RESTRICT on the store).
    """

    __tablename__ = "vector_database_connections"
    __table_args__ = (UniqueConstraint("workspace_id", name="uq_vector_database_connections_workspace_id"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    api_base: Mapped[str] = mapped_column(String(1024), nullable=False)
    encrypted_api_key: Mapped[str | None] = mapped_column(Text, default=None)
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
    """A vector store, as OpenAI's API names one, whose chunks live in one collection of a tenant's database.

    ``connection_id`` is the workspace's connection, or None for the database the
    operator configured; ``operator_database`` then names which one it was
    (provider and a digest of its address, never its key), so a store is never
    looked for on a database the operator has since configured instead.
    ``collection_name`` is fixed at creation. The store is
    pinned to ``embedding_model``, the name its create request gave, and from
    its first ingestion to ``embedding_target``, the ``instance:model`` that name
    resolved to then, which every embedding call uses after it (a query's too),
    so an alias or routing policy changed later never mixes two models' vectors.
    ``embedding_dimension`` is None until it is
    known, and the collection exists only once it is (``collection_created``).
    ``embedding_dimension_requested`` marks a dimension the create request named,
    which every embedding call then asks the model for (``dimensions``); one taken
    from a default or from the first file's vectors is only checked against.
    ``index_version`` is the index being served, in ``collection_name``. While a
    re-index builds the next one beside it, ``next_index_version`` names it (its
    collection is ``collection_name_for(id, next_index_version)``) with the model
    and dimension it is built for; once built it becomes the served index and the
    ``next_*`` columns are cleared. Chunk ids record which index they belong to.

    Status and file counts are read from the store's files rather than stored.

    ``visibility`` says who in the workspace reaches the store: ``private``, only
    keys of ``created_by``, the billing user behind the key that created it; or
    ``workspace``, every key of the workspace. ``created_by`` is None for a store
    made before it was recorded (those are ``workspace``), one a key with no user
    made, and one whose creator's account was deleted (SET NULL), which leaves a
    private store reachable by no key until a workspace manager deletes it.

    RESTRICT on the workspace, as files do: a store names chunks in somebody's
    database, so it is deleted through the API that deletes them, not swept away.
    """

    __tablename__ = "vector_stores"
    __table_args__ = (
        # The listing's shape: the tenant predicate, then the keyset sort.
        Index("ix_vector_stores_workspace_created", "workspace_id", "created_at", "id"),
        Index("ix_vector_stores_connection_id", "connection_id"),
        Index("ix_vector_stores_created_by", "created_by"),
        CheckConstraint("visibility IN ('private', 'workspace')", name="ck_vector_stores_visibility"),
        CheckConstraint("index_version >= 1", name="ck_vector_stores_index_version"),
        CheckConstraint(
            "next_index_version IS NULL OR next_index_version > index_version",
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
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_target: Mapped[str | None] = mapped_column(String(), default=None)
    # Set when a delete of the store starts. From then on no worker sends it anything; the row goes once its
    # collections are dropped, and stays, marked, when that fails, so the same delete can be made again.
    removing_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    embedding_dimension: Mapped[int | None] = mapped_column(Integer, default=None)
    embedding_dimension_requested: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    index_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    next_index_version: Mapped[int | None] = mapped_column(Integer, default=None)
    next_embedding_model: Mapped[str | None] = mapped_column(String(255), default=None)
    next_embedding_dimension: Mapped[int | None] = mapped_column(Integer, default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, onupdate=_now, server_default=func.now())


class VectorStoreFile(Base):
    """A file attached to a store, keyed by the Files API's id.

    No foreign key to ``file_objects``: this row has to outlive the file, because
    it is how the file's chunks are found to be deleted from the tenant's database.

    ``status`` is never ``completed`` until ingestion has written every chunk.
    ``last_error_code`` is OpenAI's (``server_error``, ``unsupported_file``,
    ``invalid_file``) and ``last_error_message`` is Otari's own words, never text
    the database or the file carried. ``index_version`` is the store's index the
    chunks were written to. ``published_generation`` is the generation whose
    chunks stand for the file, set when it completes: a search counts a chunk only
    when its ``ingestion_id`` is the published generation of a completed file, so
    a late write by an attempt that was taken over is never found.
    ``attached_by`` is the billing user who attached the file, kept here because
    the file's own row is swept once the file is deleted. None when that user was
    deleted, or for a row older than the column whose file was already gone.
    """

    __tablename__ = "vector_store_files"
    __table_args__ = (
        CheckConstraint(
            "status IN ('in_progress', 'completed', 'failed', 'cancelled')", name="ck_vector_store_files_status"
        ),
        # The listing's shape inside one store.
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


class VectorStoreChunk(Base):
    """The id of one chunk written to the tenant's database, for one file and one index version.

    Kept so a file's chunks can be deleted where a database cannot delete by
    filter, and so a re-index knows which ids belong to the index it replaces.
    Recorded before the chunks are written, under the generation that writes
    them, so every id that can reach the database is on record first.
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
    """One unit of ingestion work, claimed by a worker inside a gateway process.

    A worker claims a ``queued`` row whose ``run_after`` has passed by setting it
    ``running`` with ``claimed_by`` and ``claimed_at`` in one conditional update,
    keeps ``heartbeat_at`` fresh while it works, and writes ``checkpoint`` after
    each batch so a job that dies resumes where it stopped. ``last_error`` is
    Otari's own words. An ``ingest_file`` job names its file; a ``reindex_store``
    job names none and goes with its store.

    ``workspace_id`` copies the store's, which never changes, so a claim counts a
    workspace's running jobs from this table alone. No foreign key: the store's
    already ties the job to it. Null only on a row made without one, which no
    workspace cap then counts.
    ``api_key_id`` is the key that queued the job, whose budget and workspace
    the job's embedding calls are charged to as that key's own calls would be.
    SET NULL: a job whose key is deleted fails rather than billing nobody.
    ``user_id`` is whose that key was then, which the job is held to: a key
    declared in the configuration can be given to another user under the same
    id. Null when that user is unknown (a job from before the column) or was
    deleted.
    ``client_country`` is the country the attaching request came from, which a
    provider's country list is checked against for the job's calls; null where
    no source knew it, which a list refuses. ``generation`` marks the chunks the
    job's current attempt writes: their ids derive from it and each carries it.
    It passes from one attempt to the next only when the earlier one ended with
    no write still in flight; a takeover after a lease ran out, or an attempt cut
    off mid-write, gets a new one, so nothing the earlier attempt sends, however
    late, can overwrite or delete the later one's chunks.
    Claiming a job increments ``attempts``, which is also the claim's fence: a
    worker writes only while the row still holds the attempt it claimed, and no
    two claims ever hold the same number. ``uncounted_attempts`` are the claims
    that do not count against the limit: handed back at shutdown, or spent
    before the file was attached again to resume. ``kept_until`` is set on a
    failed job whose chunks are kept for a resume, and says when they go.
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
            "(kind = 'ingest_file' AND file_id IS NOT NULL) OR (kind = 'reindex_store' AND file_id IS NULL)",
            name="ck_vector_store_jobs_kind",
        ),
        Index("ix_vector_store_jobs_file", "vector_store_id", "file_id"),
        # A key's deletion sets its jobs' key to null, which finds them through this.
        Index("ix_vector_store_jobs_api_key", "api_key_id"),
        # As for a key: a user's deletion sets their jobs' user to null.
        Index("ix_vector_store_jobs_user", "user_id"),
        # The claim's shape. Partial, so it holds only the rows waiting for a worker.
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
    last_error: Mapped[str | None] = mapped_column(String(1024), default=None)
    kept_until: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, onupdate=_now, server_default=func.now())


class ForgottenVectorStore(Base):
    """The record left when a workspace owner or admin forgets a store whose database is gone.

    Forgetting removes Otari's rows without reaching the database, so chunks may
    still sit in the collections named here. The row says where to look:
    ``connection_id``, ``provider`` and ``api_base`` copy the workspace's
    connection as it was (``api_base`` without a query, fragment or user info),
    and ``collection_names`` lists every collection the store had, a re-index's
    included. ``forgotten_by`` is the tenancy user id. A store on the operator's
    database is forgotten only once the operator has configured another one in
    its place; its record has no ``connection_id`` and no ``api_base``, since the
    operator's address is not shown to tenants, and the operator finds it by the
    collection names.

    ``created_by`` and ``visibility`` copy the store's: a private store's
    record is shown to its creator and the workspace's managers, a shared
    store's to every member.

    No foreign keys: the record has to outlive the store, the connection and the
    workspace it names, since forgetting is what lets those be deleted.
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


class VectorStoreLeftover(Base):
    """What a finished removal may have left in the tenant's database, for a later pass to delete again.

    A write a worker sent before the removal began can still land after the removal's delete: no fence in Otari
    reaches into the tenant's database. So every removal that succeeds leaves one of these. For a file,
    ``file_id`` and ``generations`` name the chunks that could land (every generation its attachment wrote
    under), and ``chunk_ids`` lists their recorded ids where the database cannot delete by filter. For a store,
    ``file_id`` is None and ``collection_names`` lists the collections a late creation could make again.
    ``connection_id`` and ``operator_database`` say which database, as the store had them.

    Nothing reads these yet. No foreign keys: the record outlives the store, the attachment and the connection.
    """

    __tablename__ = "vector_store_leftovers"
    __table_args__ = (Index("ix_vector_store_leftovers_removed", "removed_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    vector_store_id: Mapped[str] = mapped_column(String(64), nullable=False)
    file_id: Mapped[str | None] = mapped_column(String(255), default=None)
    connection_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    operator_database: Mapped[str | None] = mapped_column(String(128), default=None)
    collection_names: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    generations: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    chunk_ids: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    removed_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=_now, server_default=func.now())
