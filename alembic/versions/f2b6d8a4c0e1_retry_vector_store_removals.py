"""Retry the removal of vector store chunks, and list the removals given up.

Adds what a worker needs to carry out a ``vector_store_leftovers`` record:
``attempts`` fences a worker's claim, ``failures`` counts failed tries since the
last delete that worked and sets the wait, ``run_after`` says when the record is next
due, ``deleted_once`` and ``late_writes_until`` drive the second delete that
catches a write sent before the removal, and ``last_error`` is the failure's tag.
``visibility``, ``created_by`` and ``vector_store_name`` are the store's, and
``provider`` and ``api_base`` (without secrets) where its database is, for the
record a removal given up leaves.

Records that exist already were left by a delete that succeeded, so each gets
one more delete and goes. Their store's visibility and creator are copied where
the store still exists; otherwise they read as private, which shows them to the
workspace's managers alone. The provider and address are copied from the
connection, or the provider from the deployment database's recorded identity.
A record whose connection may have been moved or given a new key since it was
made may name a database the connection no longer reaches, so it is not
carried out: it is listed with the forgotten stores as ``database_changed``,
with no address.

``vector_store_removal_databases`` keeps, encrypted as the connection held it,
what reaching a deleted or re-pointed connection's database takes, while records
naming it in ``kept_database_id`` still wait; the last one to go erases it.

``forgotten_vector_stores`` also lists removals given up: ``reason`` says why,
and ``file_id`` with ``generations`` names one file's chunks rather than whole
collections. A downgrade is refused while such a file record exists, since the
earlier schema would read it as a whole store left behind, and while a removal
is still waiting, since nothing in the earlier version would carry it out.

Revision ID: f2b6d8a4c0e1
Revises: d3a7c9e1f5b2
Create Date: 2026-12-21
"""

import uuid
from collections.abc import Sequence
from urllib.parse import urlsplit, urlunsplit

import sqlalchemy as sa
from alembic import op

revision: str = "f2b6d8a4c0e1"
down_revision: str | Sequence[str] | None = "d3a7c9e1f5b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_LEFTOVERS = "vector_store_leftovers"
_FORGOTTEN = "forgotten_vector_stores"
_DUE = "ix_vector_store_leftovers_due"
_CONNECTION = "ix_vector_store_leftovers_connection"
_KEPT = "vector_store_removal_databases"
_KEPT_INDEX = "ix_vector_store_leftovers_kept_database"


def upgrade() -> None:
    if op.get_context().dialect.name == "sqlite":
        # The driver commits each schema change by itself until a row is written.
        op.execute("BEGIN IMMEDIATE")
    with op.batch_alter_table(_LEFTOVERS) as batch_op:
        batch_op.add_column(sa.Column("attempts", sa.Integer(), server_default="0", nullable=False))
        batch_op.add_column(sa.Column("failures", sa.Integer(), server_default="0", nullable=False))
        batch_op.add_column(sa.Column("provider", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("api_base", sa.String(length=1024), nullable=True))
        batch_op.add_column(
            sa.Column("run_after", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)
        )
        batch_op.add_column(sa.Column("late_writes_until", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("deleted_once", sa.Boolean(), server_default=sa.false(), nullable=False))
        batch_op.add_column(sa.Column("last_error", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("visibility", sa.String(length=16), server_default="private", nullable=False))
        batch_op.add_column(sa.Column("created_by", sa.String(length=255), nullable=True))
        batch_op.add_column(sa.Column("vector_store_name", sa.String(length=512), nullable=True))
        batch_op.add_column(sa.Column("kept_database_id", sa.Uuid(), nullable=True))
    op.create_table(
        _KEPT,
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("connection_id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("api_base", sa.String(length=1024), nullable=False),
        sa.Column("encrypted_api_key", sa.Text(), nullable=True),
        sa.Column("capabilities", sa.JSON(), nullable=True),
        sa.Column("kept_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(_KEPT_INDEX, _LEFTOVERS, ["kept_database_id"], unique=False)
    op.create_index(_DUE, _LEFTOVERS, ["run_after"], unique=False)
    op.create_index(_CONNECTION, _LEFTOVERS, ["connection_id"], unique=False)
    op.execute(
        "UPDATE vector_store_leftovers SET "
        "visibility = (SELECT vector_stores.visibility FROM vector_stores "
        "WHERE vector_stores.id = vector_store_leftovers.vector_store_id), "
        "created_by = (SELECT vector_stores.created_by FROM vector_stores "
        "WHERE vector_stores.id = vector_store_leftovers.vector_store_id), "
        "vector_store_name = (SELECT vector_stores.name FROM vector_stores "
        "WHERE vector_stores.id = vector_store_leftovers.vector_store_id AND vector_stores.visibility = 'workspace') "
        "WHERE EXISTS (SELECT 1 FROM vector_stores WHERE vector_stores.id = vector_store_leftovers.vector_store_id)"
    )
    bind = op.get_bind()
    addresses = bind.execute(
        sa.text(
            "SELECT vector_store_leftovers.id, vector_database_connections.provider, "
            "vector_database_connections.api_base FROM vector_store_leftovers "
            "JOIN vector_database_connections "
            "ON vector_database_connections.id = vector_store_leftovers.connection_id"
        )
    ).all()
    for leftover_id, provider, api_base in addresses:
        bind.execute(
            sa.text("UPDATE vector_store_leftovers SET provider = :provider, api_base = :api_base WHERE id = :id"),
            {"provider": provider, "api_base": _without_secrets(api_base), "id": leftover_id},
        )
    operators = bind.execute(
        sa.text(
            "SELECT id, operator_database FROM vector_store_leftovers "
            "WHERE connection_id IS NULL AND operator_database IS NOT NULL"
        )
    ).all()
    for leftover_id, identity in operators:
        bind.execute(
            sa.text("UPDATE vector_store_leftovers SET provider = :provider WHERE id = :id"),
            {"provider": identity.partition(":")[0], "id": leftover_id},
        )
    with op.batch_alter_table(_FORGOTTEN) as batch_op:
        batch_op.add_column(sa.Column("file_id", sa.String(length=255), nullable=True))
        batch_op.add_column(sa.Column("generations", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("reason", sa.String(length=32), nullable=True))
    _give_up_records_older_than_their_connection(bind)


def _give_up_records_older_than_their_connection(bind: sa.Connection) -> None:
    # A move or a new key bumps ``revision`` and clears ``last_probe_at``; a test or a model change does neither.
    if bind.dialect.name == "sqlite":
        changed, probed = (
            "julianday(c.updated_at) > julianday(l.removed_at)",
            "julianday(c.last_probe_at) > julianday(l.removed_at)",
        )
    else:
        changed, probed = "c.updated_at > l.removed_at", "c.last_probe_at > l.removed_at"
    stale = (
        bind.execute(
            sa.text(
                "SELECT l.id FROM vector_store_leftovers l JOIN vector_database_connections c "
                f"ON c.id = l.connection_id WHERE c.revision > 0 AND {changed} "
                f"AND (c.last_probe_at IS NULL OR {probed})"
            )
        )
        .scalars()
        .all()
    )
    given_up = sa.text(
        "INSERT INTO forgotten_vector_stores (id, workspace_id, vector_store_id, vector_store_name, connection_id, "
        "provider, api_base, collection_names, forgotten_by, created_by, visibility, file_id, generations, reason) "
        "SELECT :new_id, workspace_id, vector_store_id, vector_store_name, connection_id, 'unknown', NULL, "
        "collection_names, 'otari', created_by, visibility, file_id, "
        "CASE WHEN file_id IS NULL THEN NULL ELSE generations END, 'database_changed' "
        "FROM vector_store_leftovers WHERE id = :id"
    ).bindparams(sa.bindparam("new_id", type_=sa.Uuid()))
    for leftover_id in stale:
        bind.execute(given_up, {"new_id": uuid.uuid4(), "id": leftover_id})
        bind.execute(sa.text("DELETE FROM vector_store_leftovers WHERE id = :id"), {"id": leftover_id})


def downgrade() -> None:
    """Downgrade schema, refused before any change while a removal waits or a record names one file's chunks."""
    if op.get_bind().dialect.name == "sqlite":
        op.execute("BEGIN IMMEDIATE")
    elif op.get_bind().dialect.name == "postgresql":
        # Held from before the check, so an instance still running writes no such record between it and the drops.
        op.execute("LOCK TABLE forgotten_vector_stores, vector_store_leftovers IN ACCESS EXCLUSIVE MODE")
    if op.get_bind().execute(sa.text("SELECT 1 FROM vector_store_leftovers LIMIT 1")).first():
        raise RuntimeError(
            "Downgrading below f2b6d8a4c0e1 is refused while vector_store_leftovers holds a removal still waiting: "
            "the earlier version would never carry it out. Let the ingestion workers empty the table "
            "(vector_store_ingestion_enabled on in at least one process), or empty it by hand once you have "
            "deleted what its records name, and downgrade."
        )
    if (
        op.get_bind()
        .execute(sa.text("SELECT 1 FROM forgotten_vector_stores WHERE file_id IS NOT NULL LIMIT 1"))
        .first()
    ):
        raise RuntimeError(
            "Downgrading below f2b6d8a4c0e1 is refused while forgotten_vector_stores holds a record of one file's "
            "chunks: the earlier schema would read it as a whole store left behind. Delete those chunks from the "
            "vector database (filter on file_id and ingestion_id in the record's generations), then delete the "
            "records with file_id set, and downgrade."
        )
    with op.batch_alter_table(_FORGOTTEN) as batch_op:
        batch_op.drop_column("reason")
        batch_op.drop_column("generations")
        batch_op.drop_column("file_id")
    op.drop_index(_KEPT_INDEX, table_name=_LEFTOVERS)
    op.drop_table(_KEPT)
    op.drop_index(_CONNECTION, table_name=_LEFTOVERS)
    op.drop_index(_DUE, table_name=_LEFTOVERS)
    with op.batch_alter_table(_LEFTOVERS) as batch_op:
        batch_op.drop_column("kept_database_id")
        batch_op.drop_column("api_base")
        batch_op.drop_column("provider")
        batch_op.drop_column("failures")
        batch_op.drop_column("vector_store_name")
        batch_op.drop_column("created_by")
        batch_op.drop_column("visibility")
        batch_op.drop_column("last_error")
        batch_op.drop_column("deleted_once")
        batch_op.drop_column("late_writes_until")
        batch_op.drop_column("run_after")
        batch_op.drop_column("attempts")


def _without_secrets(api_base: str) -> str:
    """The address without user info, query or fragment, as the gateway records it."""
    parts = urlsplit(api_base)
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, "", ""))
