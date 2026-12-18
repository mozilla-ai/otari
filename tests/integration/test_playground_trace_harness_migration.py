"""``b6d2e8f4a1c7``: the Playground's past sessions shown under ``otari-playground``."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, text
from sqlalchemy.orm import Session

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "b6d2e8f4a1c7"
_BEFORE = "c5e7a9b1d3f2"
_NOW = datetime(2026, 12, 16, tzinfo=UTC)


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


_PLAYGROUND = "/v1/playground/chat/completions"
_CHAT = "/v1/chat/completions"


def _insert(connection: Connection, table: str, row: dict[str, Any]) -> None:
    columns = ", ".join(row)
    values = ", ".join(f":{name}" for name in row)
    connection.execute(text(f"INSERT INTO {table} ({columns}) VALUES ({values})"), row)


def _seed(engine: Engine) -> None:
    """Each session: its name, its harness, and the endpoint its one request settled on, if any."""
    organization_id, workspace_id = uuid.uuid4(), uuid.uuid4()
    with engine.begin() as connection:
        _insert(connection, "organization", {"id": str(organization_id), "name": "Alpha", "slug": "alpha"})
        _insert(
            connection,
            "workspace",
            {
                "id": str(workspace_id),
                "organization_id": str(organization_id),
                "name": "Alpha",
                "activation_classification": "eligible",
            },
        )
        for trace_id, name, harness, endpoint in (
            # The Playground's own: its generated name, and a Playground completion behind it.
            ("playground", f"playground-{uuid.uuid4()}", "mozilla", _PLAYGROUND),
            # A web app that named its session like the Playground's, on its own completions.
            ("lookalike", "playground-notes", "mozilla", _CHAT),
            ("lookalike-uuid", f"playground-{uuid.uuid4()}", "mozilla", _CHAT),
            # A Playground-shaped name with nothing settled behind it.
            ("unsettled", f"playground-{uuid.uuid4()}", "mozilla", None),
            # Not the browser's label, or not the Playground's name: left as they are.
            ("other-client", f"playground-{uuid.uuid4()}", "python-httpx", _PLAYGROUND),
            ("web-app", "checkout-flow", "mozilla", _CHAT),
        ):
            _insert(
                connection,
                "traces",
                {
                    "workspace_id": str(workspace_id),
                    "trace_id": trace_id,
                    "session_source": "client",
                    "harness": harness,
                    "name": name,
                    "started_at": _NOW,
                    "last_activity_at": _NOW,
                },
            )
            if endpoint is None:
                continue
            request_id = f"req-{trace_id}"
            _insert(
                connection,
                "trace_spans",
                {
                    "workspace_id": str(workspace_id),
                    "trace_id": trace_id,
                    "span_id": request_id,
                    "kind": "request",
                    "origin": "gateway",
                    "name": "chat",
                    "outcome": "ok",
                    "request_id": request_id,
                },
            )
            _insert(
                connection,
                "usage_logs",
                {
                    "id": str(uuid.uuid4()),
                    "timestamp": _NOW,
                    "model": "gpt-test",
                    "endpoint": endpoint,
                    "status": "success",
                    "request_group_id": request_id,
                },
            )


def _harnesses(engine: Engine) -> dict[str, str | None]:
    with engine.connect() as connection:
        return {
            trace_id: harness for trace_id, harness in connection.execute(text("SELECT trace_id, harness FROM traces"))
        }


def test_only_sessions_a_playground_completion_proves_move_and_a_downgrade_leaves_them(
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
        moved = {
            "playground": "otari-playground",
            "lookalike": "mozilla",
            "lookalike-uuid": "mozilla",
            "unsettled": "mozilla",
            "other-client": "python-httpx",
            "web-app": "mozilla",
        }
        assert _harnesses(engine) == moved

        command.downgrade(config, _BEFORE)
        assert _harnesses(engine) == moved
    finally:
        test_db.close()
        command.upgrade(config, "head")
