"""``a8c3e5f7b1d4`` on SQLite: files already searchable are recorded for the index they are in, others are not."""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from _alembic_support import parent_of
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "a8c3e5f7b1d4"
_PREVIOUS = parent_of(_REVISION, alembic_dir=_ALEMBIC_DIR)
_PUBLISHED = uuid.uuid4().hex


@pytest.fixture
def before(tmp_path: Path) -> Iterator[tuple[Config, Engine]]:
    """A database just below the revision: a store with one file searchable, one being ingested and one failed."""
    url = f"sqlite:///{tmp_path / 'publications.db'}"
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", url)
    config.attributes["configure_logger"] = False
    command.upgrade(config, _PREVIOUS)
    engine = create_engine(url)
    # The app turns foreign keys on for every SQLite connection; the cascade below needs it too.
    event.listen(engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys=ON"))
    organization, workspace = uuid.uuid4().hex, uuid.uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO organization (id, name, slug) VALUES (:id, 'Org', 'org')"), {"id": organization}
        )
        connection.execute(
            text(
                "INSERT INTO workspace (id, organization_id, name, activation_classification) "
                "VALUES (:id, :organization, 'Main', 'eligible')"
            ),
            {"id": workspace, "organization": organization},
        )
        connection.execute(
            text(
                "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model) "
                "VALUES ('vs_1', :workspace, '{}', 'c', 'm')"
            ),
            {"workspace": workspace},
        )
        for file_id, status, generation in (
            ("done", "completed", _PUBLISHED),
            ("busy", "in_progress", None),
            ("bad", "failed", None),
        ):
            connection.execute(
                text(
                    "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy, "
                    "published_generation, chunk_count, usage_bytes) "
                    "VALUES ('vs_1', :file, :status, '{}', :generation, 3, 90)"
                ),
                {"file": file_id, "status": status, "generation": generation},
            )
    try:
        yield config, engine
    finally:
        engine.dispose()


def test_only_searchable_files_are_recorded_and_go_with_their_file(before: tuple[Config, Engine]) -> None:
    config, engine = before
    command.upgrade(config, _REVISION)

    every = text(
        "SELECT vector_store_id, file_id, index_version, generation, chunk_count, usage_bytes "
        "FROM vector_store_file_publications"
    )
    with engine.begin() as connection:
        assert connection.execute(every).all() == [("vs_1", "done", 1, _PUBLISHED, 3, 90)]
        connection.execute(text("DELETE FROM vector_store_files WHERE file_id = 'done'"))
        assert connection.execute(every).all() == []


def test_the_files_are_untouched_both_ways(before: tuple[Config, Engine]) -> None:
    config, engine = before
    files = text("SELECT * FROM vector_store_files ORDER BY file_id")
    with engine.connect() as connection:
        old = connection.execute(files).all()

    command.upgrade(config, _REVISION)
    command.downgrade(config, _PREVIOUS)

    assert "vector_store_file_publications" not in inspect(engine).get_table_names()
    with engine.connect() as connection:
        assert connection.execute(files).all() == old
    command.upgrade(config, _REVISION)


def test_a_downgrade_cut_short_keeps_the_table_and_can_be_run_again(before: tuple[Config, Engine]) -> None:
    config, engine = before
    command.upgrade(config, _REVISION)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TRIGGER cut_short BEFORE UPDATE ON alembic_version BEGIN SELECT RAISE(ABORT, 'cut short'); END"
            )
        )
    with pytest.raises(IntegrityError, match="cut short"):
        command.downgrade(config, _PREVIOUS)

    assert "vector_store_file_publications" in inspect(engine).get_table_names()
    with engine.begin() as connection:
        connection.execute(text("DROP TRIGGER cut_short"))
    command.downgrade(config, _PREVIOUS)
    assert "vector_store_file_publications" not in inspect(engine).get_table_names()
