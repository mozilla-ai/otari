"""``ea33948b600a`` on SQLite: what a re-index served is written back to the files, and an unfinished one refuses."""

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
_REVISION = "ea33948b600a"
_PREVIOUS = parent_of(_REVISION, alembic_dir=_ALEMBIC_DIR)
_FIRST, _SECOND = uuid.uuid4().hex, uuid.uuid4().hex


@pytest.fixture
def moved(tmp_path: Path) -> Iterator[tuple[Config, Engine]]:
    """A store that moved to its second index, with one file brought over and one that was not."""
    url = f"sqlite:///{tmp_path / 'reindexes.db'}"
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", url)
    config.attributes["configure_logger"] = False
    command.upgrade(config, _REVISION)
    engine = create_engine(url)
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
                "INSERT INTO vector_stores (id, workspace_id, metadata, collection_name, embedding_model, "
                "index_version) VALUES ('vs_1', :workspace, '{}', 'otari_vs_1_v2', 'm2', 2)"
            ),
            {"workspace": workspace},
        )
        for file_id in ("brought", "missing"):
            connection.execute(
                text(
                    "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy, "
                    "index_version, published_generation, chunk_count, usage_bytes) "
                    "VALUES ('vs_1', :file, 'completed', '{}', 1, :generation, 3, 90)"
                ),
                {"file": file_id, "generation": _FIRST},
            )
        connection.execute(
            text(
                "INSERT INTO vector_store_file_publications (vector_store_id, file_id, index_version, generation, "
                "chunk_count, usage_bytes) VALUES ('vs_1', 'brought', 2, :generation, 4, 90)"
            ),
            {"generation": _SECOND},
        )
    try:
        yield config, engine
    finally:
        engine.dispose()


def _run(engine: Engine, status: str, *, removed: bool) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO vector_store_reindexes (id, vector_store_id, workspace_id, status, from_index_version, "
                "from_collection, from_embedding_model, to_index_version, to_collection, to_embedding_model, "
                "old_index_removed_at) "
                "VALUES ('vsri_1', 'vs_1', 'w', :status, 1, 'otari_vs_1_v1', 'm', 2, 'otari_vs_1_v2', 'm2', :removed)"
            ),
            {"status": status, "removed": "2026-12-28 00:00:00" if removed else None},
        )


@pytest.mark.parametrize(("status", "removed"), [("in_progress", False), ("paused", False), ("completed", False)])
def test_a_downgrade_is_refused_while_a_second_index_exists(
    moved: tuple[Config, Engine], status: str, removed: bool
) -> None:
    config, engine = moved
    _run(engine, status, removed=removed)
    with pytest.raises(RuntimeError, match="re-index"):
        command.downgrade(config, _PREVIOUS)
    assert "vector_store_reindexes" in inspect(engine).get_table_names()


def test_a_downgrade_writes_what_the_store_serves_back_to_its_files(moved: tuple[Config, Engine]) -> None:
    config, engine = moved
    _run(engine, "completed", removed=True)

    command.downgrade(config, _PREVIOUS)

    with engine.connect() as connection:
        files = connection.execute(
            text(
                "SELECT file_id, index_version, published_generation, chunk_count FROM vector_store_files "
                "ORDER BY file_id"
            )
        ).all()
    assert files == [("brought", 2, _SECOND, 4), ("missing", 1, _FIRST, 3)]
    command.upgrade(config, _REVISION)


def _cut_short(engine: Engine, *, on: bool) -> None:
    """While on, the last write of a migration fails: the one that moves the revision."""
    trigger = "CREATE TRIGGER cut_short BEFORE UPDATE ON alembic_version BEGIN SELECT RAISE(ABORT, 'cut short'); END"
    with engine.begin() as connection:
        connection.execute(text(trigger if on else "DROP TRIGGER cut_short"))


def test_a_migration_cut_short_changes_nothing_and_can_be_run_again(moved: tuple[Config, Engine]) -> None:
    config, engine = moved
    _cut_short(engine, on=True)
    with pytest.raises(IntegrityError, match="cut short"):
        command.downgrade(config, _PREVIOUS)
    assert "vector_store_reindexes" in inspect(engine).get_table_names()
    _cut_short(engine, on=False)
    command.downgrade(config, _PREVIOUS)

    _cut_short(engine, on=True)
    with pytest.raises(IntegrityError, match="cut short"):
        command.upgrade(config, _REVISION)
    assert "vector_store_reindexes" not in inspect(engine).get_table_names()
    _cut_short(engine, on=False)
    command.upgrade(config, _REVISION)
