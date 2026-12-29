"""The MCP server governance revision on PostgreSQL: which empty read labels it keeps, down and up again."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.orm import Session

from conftest import seed_workspace_id

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "c7e2a4f9d1b8"
_BEFORE = "b3d6f8a2c5e1"

_SERVERS = sa.table(
    "workspace_mcp_servers",
    sa.column("id", sa.Uuid()),
    sa.column("workspace_id", sa.Uuid()),
    sa.column("name", sa.String()),
    sa.column("url", sa.String()),
    sa.column("enabled", sa.Boolean()),
    sa.column("everyone_tools", sa.JSON()),
    sa.column("read_tools", sa.JSON()),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)
_GRANTS = sa.table(
    "workspace_mcp_server_grants",
    sa.column("id", sa.Uuid()),
    sa.column("server_id", sa.Uuid()),
    sa.column("user_id", sa.String()),
    sa.column("tools", sa.JSON()),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)
_USERS = sa.table(
    "users",
    sa.column("user_id", sa.String()),
    sa.column("spend", sa.Numeric()),
    sa.column("blocked", sa.Boolean()),
    sa.column("metadata", sa.JSON()),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)

# Each server's name, its everyone_tools and read_tools, and its one grant's tools (None: no grant).
_CASES: list[tuple[str, list[str], list[str], list[str] | None]] = [
    ("everyone-reads", ["@read"], [], None),
    ("granted-reads", ["*"], [], ["@read", "list_issues"]),
    ("granted-other", ["*"], [], ["list_*"]),
    ("no-rules", ["*"], [], None),
    ("labeled", ["@read"], ["list_issues"], None),
]

# Only a server no rule reaches through '@read' starts following the server's own read-only marks.
_EXPECTED_AFTER_UPGRADE: dict[str, list[str] | None] = {
    "everyone-reads": [],
    "granted-reads": [],
    "granted-other": None,
    "no-rules": None,
    "labeled": ["list_issues"],
}


def _seed_servers(connection: sa.Connection, workspace_id: uuid.UUID) -> None:
    """Store ``_CASES`` as the schema before the revision holds them."""
    now = datetime.now(UTC)
    connection.execute(
        sa.insert(_USERS).values(user_id="grantee", spend=0, blocked=False, metadata={}, created_at=now, updated_at=now)
    )
    for name, everyone, read, granted in _CASES:
        server_id = uuid.uuid4()
        connection.execute(
            sa.insert(_SERVERS).values(
                id=server_id,
                workspace_id=workspace_id,
                name=name,
                url=f"https://93.184.216.34/{name}",
                enabled=True,
                everyone_tools=everyone,
                read_tools=read,
                created_at=now,
                updated_at=now,
            )
        )
        if granted is not None:
            connection.execute(
                sa.insert(_GRANTS).values(
                    id=uuid.uuid4(),
                    server_id=server_id,
                    user_id="grantee",
                    tools=granted,
                    created_at=now,
                    updated_at=now,
                )
            )


def _read_labels(connection: sa.Connection) -> dict[str, list[str] | None]:
    rows = connection.execute(sa.select(_SERVERS.c.name, _SERVERS.c.read_tools)).all()
    return {name: read for name, read in rows if name in {case[0] for case in _CASES}}


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


def test_empty_read_labels_stay_empty_where_a_rule_uses_read_on_postgresql(test_db: Session, postgres_url: str) -> None:
    workspace_id = seed_workspace_id(test_db)
    test_db.commit()
    # Released before the ALTER: an idle transaction would block it.
    test_db.close()
    bind = test_db.bind
    assert isinstance(bind, sa.Engine)
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _BEFORE)
        with bind.begin() as connection:
            _seed_servers(connection, uuid.UUID(str(workspace_id)))

        command.upgrade(config, _REVISION)
        with bind.connect() as connection:
            assert _read_labels(connection) == _EXPECTED_AFTER_UPGRADE

        command.downgrade(config, _BEFORE)
        with bind.connect() as connection:
            assert all(labels is not None for labels in _read_labels(connection).values())

        command.upgrade(config, _REVISION)
        with bind.connect() as connection:
            assert _read_labels(connection) == _EXPECTED_AFTER_UPGRADE
    finally:
        # Back at head whatever happened, or every later test on this worker gets a schema its models do not match.
        test_db.close()
        command.upgrade(config, "head")
