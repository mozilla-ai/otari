"""``e6c8a0b2d4f7`` on SQLite: stores and forgotten-store records that existed stay shared, new rows are private.

The backfill is what is under test: a store made before its creator was recorded
was reachable by its whole workspace, and must stay so rather than become
reachable by no key at all.
"""

from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import OperationalError

import gateway.models  # noqa: F401  (registers every table on the shared metadata)

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "e6c8a0b2d4f7"
_BEFORE = "d4f7a2c9e1b5"


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


@pytest.fixture
def sqlite_before(tmp_path: Path) -> Iterator[tuple[Config, Engine]]:
    database_url = f"sqlite:///{tmp_path / 'visibility.db'}"
    config = _alembic_config(database_url)
    command.upgrade(config, _BEFORE)
    engine = create_engine(database_url)
    # The app turns foreign keys on for every SQLite connection; the SET NULL below needs it too.
    event.listen(engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys=ON"))
    try:
        yield config, engine
    finally:
        engine.dispose()


def _workspace(engine: Engine) -> str:
    organization_id, workspace_id = uuid4().hex, uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO organization (id, name, slug) VALUES (:id, 'Org', :slug)"),
            {"id": organization_id, "slug": f"org-{organization_id[:8]}"},
        )
        connection.execute(
            text(
                "INSERT INTO workspace (id, organization_id, name, activation_classification) "
                "VALUES (:id, :organization_id, 'Main', 'eligible')"
            ),
            {"id": workspace_id, "organization_id": organization_id},
        )
    return workspace_id


def _store(engine: Engine, workspace_id: str, **extra: str) -> str:
    store_id = f"vs_{uuid4().hex}"
    columns = ", ".join(["id", "workspace_id", "metadata", "collection_name", "embedding_model", *extra])
    values = ", ".join([":id", ":workspace_id", "'{}'", "'c'", "'m'", *(f":{name}" for name in extra)])
    with engine.begin() as connection:
        connection.execute(
            text(f"INSERT INTO vector_stores ({columns}) VALUES ({values})"),  # noqa: S608 - names are this test's
            {"id": store_id, "workspace_id": workspace_id, **extra},
        )
    return store_id


def _read(engine: Engine, store_id: str) -> tuple[object, object]:
    with engine.begin() as connection:
        row = connection.execute(
            text("SELECT visibility, created_by FROM vector_stores WHERE id = :id"), {"id": store_id}
        ).one()
    return row[0], row[1]


def test_existing_stores_stay_shared_and_new_rows_are_private(sqlite_before: tuple[Config, Engine]) -> None:
    config, engine = sqlite_before
    workspace_id = _workspace(engine)
    existing = _store(engine, workspace_id)

    command.upgrade(config, _REVISION)

    assert _read(engine, existing) == ("workspace", None)
    assert _read(engine, _store(engine, workspace_id)) == ("private", None)


def _forgotten(engine: Engine, workspace_id: str) -> str:
    record_id = uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO forgotten_vector_stores "
                "(id, workspace_id, vector_store_id, provider, collection_names, forgotten_by) "
                "VALUES (:id, :workspace_id, 'vs_gone', 'qdrant', '[]', 'someone')"
            ),
            {"id": record_id, "workspace_id": workspace_id},
        )
    return record_id


def test_existing_forgotten_records_stay_shown_to_the_workspace_and_new_ones_are_private(
    sqlite_before: tuple[Config, Engine],
) -> None:
    config, engine = sqlite_before
    workspace_id = _workspace(engine)
    existing = _forgotten(engine, workspace_id)

    command.upgrade(config, _REVISION)
    fresh = _forgotten(engine, workspace_id)

    with engine.begin() as connection:
        rows = {
            row[0]: row[1] for row in connection.execute(text("SELECT id, visibility FROM forgotten_vector_stores"))
        }
    assert rows == {existing: "workspace", fresh: "private"}


def test_a_deleted_creator_leaves_the_store_private_with_no_creator(sqlite_before: tuple[Config, Engine]) -> None:
    config, engine = sqlite_before
    command.upgrade(config, _REVISION)
    workspace_id = _workspace(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (user_id, spend, blocked, created_at, updated_at, metadata) "
                "VALUES ('creator', 0, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, '{}')"
            )
        )
    store_id = _store(engine, workspace_id, created_by="creator")

    with engine.begin() as connection:
        connection.execute(text("DELETE FROM users WHERE user_id = 'creator'"))

    assert _read(engine, store_id) == ("private", None)


def test_an_unknown_visibility_is_refused(sqlite_before: tuple[Config, Engine]) -> None:
    config, engine = sqlite_before
    command.upgrade(config, _REVISION)
    workspace_id = _workspace(engine)
    with pytest.raises(Exception, match="CHECK constraint failed"):
        _store(engine, workspace_id, visibility="public")


def test_the_revision_downgrades_and_upgrades_again(sqlite_before: tuple[Config, Engine]) -> None:
    config, engine = sqlite_before
    command.upgrade(config, _REVISION)
    workspace_id = _workspace(engine)
    store_id = _store(engine, workspace_id, visibility="workspace")

    command.downgrade(config, _BEFORE)
    for table in ("vector_stores", "forgotten_vector_stores"):
        with engine.begin() as connection:
            columns = {row[1] for row in connection.execute(text(f"PRAGMA table_info('{table}')"))}
        assert {"visibility", "created_by"}.isdisjoint(columns), table

    command.upgrade(config, _REVISION)
    assert _read(engine, store_id) == ("workspace", None)


def test_attached_files_are_given_their_owner_or_else_their_jobs_user(sqlite_before: tuple[Config, Engine]) -> None:
    config, engine = sqlite_before
    workspace_id = _workspace(engine)
    store_id = _store(engine, workspace_id)
    with engine.begin() as connection:
        for user_id in ("owner", "queued"):
            connection.execute(
                text(
                    "INSERT INTO users (user_id, spend, blocked, created_at, updated_at, metadata) "
                    "VALUES (:id, 0, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, '{}')"
                ),
                {"id": user_id},
            )
        for file_id in ("file-owned", "file-swept", "file-unknown"):
            connection.execute(
                text(
                    "INSERT INTO vector_store_files (vector_store_id, file_id, status, chunking_strategy) "
                    "VALUES (:store, :file, 'completed', '{}')"
                ),
                {"store": store_id, "file": file_id},
            )
        connection.execute(
            text(
                "INSERT INTO file_objects "
                "(id, user_id, workspace_id, filename, mime_type, bytes, purpose, metadata, created_at) "
                "VALUES ('file-owned', 'owner', :workspace, 'a.txt', 'text/plain', 1, 'assistants', '{}', "
                "CURRENT_TIMESTAMP)"
            ),
            {"workspace": workspace_id},
        )
        connection.execute(
            text(
                "INSERT INTO vector_store_jobs (id, vector_store_id, file_id, kind, status, generation, user_id) "
                "VALUES (:id, :store, 'file-swept', 'ingest_file', 'succeeded', :id, 'queued')"
            ),
            {"id": uuid4().hex, "store": store_id},
        )

    command.upgrade(config, _REVISION)

    with engine.begin() as connection:
        rows = connection.execute(text("SELECT file_id, attached_by FROM vector_store_files"))
        attached_by = {row[0]: row[1] for row in rows}
        assert attached_by == {"file-owned": "owner", "file-swept": "queued", "file-unknown": None}
        connection.execute(text("DELETE FROM users WHERE user_id = 'queued'"))
        left = connection.execute(text("SELECT attached_by FROM vector_store_files WHERE file_id = 'file-swept'"))
        assert left.scalar_one() is None


def test_a_private_forgotten_record_holds_the_downgrade_until_it_is_shared(
    sqlite_before: tuple[Config, Engine],
) -> None:
    config, engine = sqlite_before
    command.upgrade(config, _REVISION)
    _forgotten(engine, _workspace(engine))

    with pytest.raises(RuntimeError, match="while a forgotten vector store's record is private"):
        command.downgrade(config, _BEFORE)

    with engine.begin() as connection:
        connection.execute(text("UPDATE forgotten_vector_stores SET visibility = 'workspace'"))
    command.downgrade(config, _BEFORE)


@pytest.mark.parametrize("target", [_BEFORE, "b8e2d4f6a1c3"])
def test_a_private_store_holds_the_downgrade(sqlite_before: tuple[Config, Engine], target: str) -> None:
    """The earlier schema would share it with its whole workspace. SQLite commits each revision by itself, so a
    downgrade an earlier revision goes on to refuse would share it too, and for good."""
    config, engine = sqlite_before
    command.upgrade(config, _REVISION)
    store_id = _store(engine, _workspace(engine))

    with pytest.raises(RuntimeError, match="while a vector store is private"):
        command.downgrade(config, target)

    assert _read(engine, store_id) == ("private", None)


def test_no_store_is_written_between_the_downgrades_check_and_its_changes(
    sqlite_before: tuple[Config, Engine],
) -> None:
    """The driver opens a transaction at the first row written, so the check alone would hold nothing."""
    config, engine = sqlite_before
    command.upgrade(config, _REVISION)
    workspace_id = _workspace(engine)
    attempts: list[str] = []

    def write_a_private_store(_conn: object, _cursor: object, statement: str, *_: object) -> None:
        if attempts or not statement.lstrip().startswith("DROP INDEX"):
            return
        attempts.append("written")
        late = create_engine(engine.url, connect_args={"timeout": 0})
        try:
            _store(late, workspace_id)
        except OperationalError as exc:
            attempts[0] = str(exc.orig)
        finally:
            late.dispose()

    event.listen(Engine, "before_cursor_execute", write_a_private_store)
    try:
        command.downgrade(config, _BEFORE)
    finally:
        event.remove(Engine, "before_cursor_execute", write_a_private_store)

    assert attempts == ["database is locked"]


def test_an_upgrade_interrupted_at_its_last_step_can_be_run_again(sqlite_before: tuple[Config, Engine]) -> None:
    """The driver commits a schema change by itself outside a transaction, so columns would outlive the interruption."""
    config, engine = sqlite_before
    existing = _store(engine, _workspace(engine))

    def stop(_conn: object, _cursor: object, statement: str, *_: object) -> None:
        if statement.startswith("UPDATE vector_store_files"):
            raise KeyboardInterrupt

    event.listen(Engine, "before_cursor_execute", stop)
    try:
        with pytest.raises(KeyboardInterrupt):
            command.upgrade(config, _REVISION)
    finally:
        event.remove(Engine, "before_cursor_execute", stop)

    command.upgrade(config, _REVISION)

    assert _read(engine, existing) == ("workspace", None)
