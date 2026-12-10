"""``c011c1568412``: a batch's workspace recovered from the key that created it, on PostgreSQL.

Batch authorization now treats a record with no ``workspace_id`` as master-key-only
(otari#787), so the revision fills the column in wherever the creating key still
exists. The SQLite half of the chain runs in the OSS edition smoke gate.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "c011c1568412"
_BEFORE = "d5b8e1f3a7c2"
_NOW = datetime(2026, 12, 10, tzinfo=UTC)


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


class _Seed:
    """Rows as the app writes them, every id dashed: PostgreSQL stores ``Uuid`` natively."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.organization_id = self._organization()
        self.user_id = self._user()

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        columns = ", ".join(f'"{name}"' for name in row)
        values = ", ".join(f":{name}" for name in row)
        with self.engine.begin() as connection:
            connection.execute(text(f'INSERT INTO "{table}" ({columns}) VALUES ({values})'), row)

    def _organization(self) -> uuid.UUID:
        organization_id = uuid.uuid4()
        self._insert("organization", {"id": str(organization_id), "name": "Alpha", "slug": "alpha"})
        return organization_id

    def _user(self) -> str:
        user_id = str(uuid.uuid4())
        self._insert(
            "users",
            {
                "user_id": user_id,
                "spend": 0,
                "blocked": False,
                "created_at": _NOW,
                "updated_at": _NOW,
                "metadata": "{}",
            },
        )
        return user_id

    def workspace(self) -> uuid.UUID:
        workspace_id = uuid.uuid4()
        self._insert(
            "workspace",
            {
                "id": str(workspace_id),
                "organization_id": str(self.organization_id),
                "name": f"Workspace {workspace_id.hex[:8]}",
                "activation_classification": "eligible",
            },
        )
        return workspace_id

    def key(self, workspace_id: uuid.UUID) -> str:
        key_id = str(uuid.uuid4())
        self._insert(
            "api_keys",
            {
                "id": key_id,
                "key_hash": uuid.uuid4().hex,
                "workspace_id": str(workspace_id),
                "user_id": self.user_id,
                "is_active": True,
                "created_at": _NOW,
                "metadata": "{}",
            },
        )
        return key_id

    def batch(self, batch_id: str, *, api_key_id: str | None, workspace_id: uuid.UUID | None) -> None:
        self._insert(
            "batches",
            {
                "id": batch_id,
                "provider": "openai",
                "user_id": self.user_id,
                "api_key_id": api_key_id,
                "model": "gpt-4o-mini",
                "created_at": _NOW,
                "workspace_id": None if workspace_id is None else str(workspace_id),
            },
        )

    def workspace_of(self, batch_id: str) -> uuid.UUID | None:
        with self.engine.connect() as connection:
            value = connection.execute(
                text("SELECT workspace_id FROM batches WHERE id = :id"), {"id": batch_id}
            ).scalar_one()
        return None if value is None else uuid.UUID(str(value))


def test_the_revision_backfills_a_batchs_workspace_from_its_key_on_postgresql(
    test_db: Session, postgres_url: str
) -> None:
    engine = test_db.get_bind()
    assert isinstance(engine, Engine)
    # Released before the migration: an idle transaction would block it.
    test_db.close()
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _BEFORE)

        seed = _Seed(engine)
        creating_workspace = seed.workspace()
        key_id = seed.key(creating_workspace)
        second_workspace = seed.workspace()
        # A row from before the column, with its creating key still present.
        seed.batch("batch_from_key", api_key_id=key_id, workspace_id=None)
        # The key was revoked, so nothing records a workspace to recover.
        seed.batch("batch_without_key", api_key_id=None, workspace_id=None)
        # A stamped row keeps the workspace it names, not the key's.
        seed.batch("batch_already_stamped", api_key_id=key_id, workspace_id=second_workspace)

        command.upgrade(config, _REVISION)

        assert seed.workspace_of("batch_from_key") == creating_workspace
        assert seed.workspace_of("batch_without_key") is None
        assert seed.workspace_of("batch_already_stamped") == second_workspace
    finally:
        # Back at head whatever happened, or every later test on this worker gets a schema its models do not match.
        test_db.close()
        command.upgrade(config, "head")
