"""``b6d2e8f4a1c7``: the Playground's past sessions shown under ``otari-playground``."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "b6d2e8f4a1c7"
_BEFORE = "f9c5e1b74a03"
_NOW = datetime(2026, 12, 16, tzinfo=UTC)


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


def _seed(engine: Engine) -> None:
    organization_id, workspace_id = uuid.uuid4(), uuid.uuid4()
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO organization (id, name, slug) VALUES (:id, 'Alpha', 'alpha')"),
            {"id": str(organization_id)},
        )
        connection.execute(
            text(
                "INSERT INTO workspace (id, organization_id, name, activation_classification)"
                " VALUES (:id, :organization_id, 'Alpha', 'eligible')"
            ),
            {"id": str(workspace_id), "organization_id": str(organization_id)},
        )
        for trace_id, name, harness in (
            ("playground", "playground-6d27c58a", "mozilla"),
            ("web-app", "checkout-flow", "mozilla"),
            ("named-alike", "playground-notes", "python-httpx"),
            ("unnamed", None, "mozilla"),
        ):
            connection.execute(
                text(
                    "INSERT INTO traces (workspace_id, trace_id, session_source, harness, name, started_at,"
                    " last_activity_at) VALUES (:workspace_id, :trace_id, 'client', :harness, :name, :now, :now)"
                ),
                {
                    "workspace_id": str(workspace_id),
                    "trace_id": trace_id,
                    "harness": harness,
                    "name": name,
                    "now": _NOW,
                },
            )


def _harnesses(engine: Engine) -> dict[str, str | None]:
    with engine.connect() as connection:
        return {
            trace_id: harness for trace_id, harness in connection.execute(text("SELECT trace_id, harness FROM traces"))
        }


def test_only_the_playgrounds_browser_sessions_move_and_a_downgrade_puts_them_back(
    test_db: Session, postgres_url: str
) -> None:
    engine = test_db.get_bind()
    assert isinstance(engine, Engine)
    test_db.close()
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _BEFORE)
        _seed(engine)

        command.upgrade(config, _REVISION)
        assert _harnesses(engine) == {
            "playground": "otari-playground",
            "web-app": "mozilla",
            "named-alike": "python-httpx",
            "unnamed": "mozilla",
        }

        command.downgrade(config, _BEFORE)
        assert _harnesses(engine)["playground"] == "mozilla"
    finally:
        test_db.close()
        command.upgrade(config, "head")
