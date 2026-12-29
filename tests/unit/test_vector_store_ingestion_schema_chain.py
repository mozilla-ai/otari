"""The ingestion revision's Alembic chain on SQLite, over a store, a file and a job made before it.

Adding the job's foreign key rebuilds its table there, and a rebuild from reflection silently drops what it
cannot see, the CHECK constraints first. Every integration run migrates PostgreSQL, so this is the only coverage
of that path.
"""

import re
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from _alembic_support import parent_of
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "c5e7a9b1d3f2"
_PREVIOUS = parent_of(_REVISION, alembic_dir=_ALEMBIC_DIR)
_TABLES = ("vector_stores", "vector_store_files", "vector_store_chunks", "vector_store_jobs")


def _shape(engine: Engine) -> dict[str, object]:
    """What a rebuild could lose from each table: its columns, constraints and indexes, partial conditions
    included, whatever order a rebuild wrote the constraints in."""
    inspector = inspect(engine)
    shape: dict[str, object] = {}
    for table in _TABLES:
        with engine.connect() as connection:
            indexes = {
                re.sub(r"\s+", " ", sql)
                for sql in connection.execute(
                    text("SELECT sql FROM sqlite_master WHERE type = 'index' AND tbl_name = :t AND sql IS NOT NULL"),
                    {"t": table},
                ).scalars()
            }
        shape[table] = (
            {(c["name"], str(c["type"]), c["nullable"], c["default"]) for c in inspector.get_columns(table)},
            tuple(inspector.get_pk_constraint(table)["constrained_columns"]),
            {
                (tuple(fk["constrained_columns"]), fk["referred_table"], str(fk["options"]))
                for fk in inspector.get_foreign_keys(table)
            },
            {check["name"] for check in inspector.get_check_constraints(table)},
            indexes,
        )
    return shape


@pytest.fixture
def before(tmp_path: Path) -> Iterator[tuple[Config, Engine]]:
    """A SQLite database just below the revision, holding a store with one file waiting in the queue."""
    url = f"sqlite:///{tmp_path / 'ingestion.db'}"
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", url)
    config.attributes["configure_logger"] = False
    command.upgrade(config, _PREVIOUS)
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO vector_stores (id, workspace_id, name, metadata, collection_name, embedding_model) "
                "VALUES ('vs_1', :workspace, 'n', '{}', 'c', 'm')"
            ),
            {"workspace": uuid.uuid4().hex},
        )
        connection.execute(
            text(
                "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy) "
                "VALUES ('vs_1', 'file-1', 'in_progress', '{}')"
            )
        )
        connection.execute(
            text(
                "INSERT INTO vector_store_jobs (id, vector_store_id, file_id, kind, status) "
                "VALUES (:id, 'vs_1', 'file-1', 'ingest_file', 'queued')"
            ),
            {"id": uuid.uuid4().hex},
        )
    try:
        yield config, engine
    finally:
        engine.dispose()


def test_the_revision_keeps_the_constraints_and_rows_it_found_both_ways(before: tuple[Config, Engine]) -> None:
    config, engine = before
    old = _shape(engine)

    command.upgrade(config, _REVISION)

    new = _shape(engine)
    for table in _TABLES:
        for was, now in zip(old[table], new[table], strict=True):  # type: ignore[call-overload]
            assert set(was) <= set(now), table
    with engine.begin() as connection:
        store, file_id, generation, job_id, workspace, store_workspace = connection.execute(
            text(
                "SELECT j.vector_store_id, j.file_id, j.generation, j.id, j.workspace_id, s.workspace_id "
                "FROM vector_store_jobs j JOIN vector_stores s ON s.id = j.vector_store_id"
            )
        ).one()
        assert (store, file_id, generation, workspace) == ("vs_1", "file-1", job_id, store_workspace)
        # No key to bill: it says why, rather than that a key was deleted.
        assert connection.execute(text("SELECT status FROM vector_store_jobs")).scalar_one() == "failed"
        status, code, message = connection.execute(
            text("SELECT status, last_error_code, last_error_message FROM vector_store_files")
        ).one()
        assert (status, code) == ("failed", "server_error")
        assert "before Otari ingested files" in message
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(text("UPDATE vector_store_jobs SET status = 'nonsense'"))

    with engine.begin() as connection:
        connection.execute(text("DELETE FROM vector_store_jobs"))
        connection.execute(text("DELETE FROM vector_store_files"))
    command.downgrade(config, _PREVIOUS)
    assert _shape(engine) == old
    with engine.connect() as connection:
        assert connection.execute(text("SELECT id, name FROM vector_stores")).one() == ("vs_1", "n")

    command.upgrade(config, _REVISION)
    assert _shape(engine) == new


def test_a_half_done_store_deletion_holds_the_downgrade(before: tuple[Config, Engine]) -> None:
    """Its files may be gone and it leaves no record until it finishes, so nothing else would stop it coming
    back as a live store."""
    config, engine = before
    command.upgrade(config, _REVISION)
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM vector_store_jobs"))
        connection.execute(text("DELETE FROM vector_store_files"))
        connection.execute(text("UPDATE vector_stores SET removing_at = '2026-12-15'"))

    with pytest.raises(RuntimeError, match="being deleted"):
        command.downgrade(config, _PREVIOUS)

    assert "removing_at" in {column["name"] for column in inspect(engine).get_columns("vector_stores")}
