"""Unit tests for accepting an async database URL.

README tells SQLite users to set ``sqlite+aiosqlite:///./otari.db``. The app
engine has always accepted that, but migrations run on a *sync* engine, so with
``auto_migrate`` on (the documented default path) startup died in
``_run_migrations`` with MissingGreenlet before serving anything. Both URL forms
must reach a working schema.
"""

from pathlib import Path

import pytest
from sqlalchemy import text

from gateway.core.config import GatewayConfig
from gateway.core.database import create_session, init_db, redact_database_url, reset_db, to_sync_url


@pytest.mark.parametrize(
    ("database_url", "expected"),
    [
        ("sqlite+aiosqlite:///./otari.db", "sqlite:///./otari.db"),
        ("postgresql+asyncpg://u:p@host:5432/db", "postgresql+psycopg2://u:p@host:5432/db"),
        # SQLAlchemy 2.1 resolves a bare postgresql:// to psycopg 3, which is not installed.
        ("postgresql://u:p@host:5432/db", "postgresql+psycopg2://u:p@host:5432/db"),
        # Already sync, or a driver with no async counterpart: left alone.
        ("sqlite:///./otari.db", "sqlite:///./otari.db"),
        ("postgresql+psycopg2://u:p@host:5432/db", "postgresql+psycopg2://u:p@host:5432/db"),
    ],
)
def test_to_sync_url(database_url: str, expected: str) -> None:
    assert to_sync_url(database_url) == expected


def test_to_sync_url_keeps_password_and_query() -> None:
    # render_as_string masks the password by default, which would turn a real
    # URL into one that cannot connect.
    url = to_sync_url("postgresql+asyncpg://user:s3cret@host:5432/db?ssl=require")
    assert "s3cret" in url
    # libpq spells asyncpg's ssl mode as sslmode.
    assert "sslmode=require" in url


def test_to_sync_url_drops_options_only_asyncpg_understands() -> None:
    # psycopg2 hands every query key to libpq, which rejects the connection on
    # one it does not know, so an asyncpg-only option cannot reach it.
    url = to_sync_url(
        "postgresql+asyncpg://user:s3cret@host:5432/db?prepared_statement_cache_size=0&application_name=otari"
    )
    assert "prepared_statement_cache_size" not in url
    assert "application_name=otari" in url


def test_to_sync_url_normalizes_bare_postgresql_asyncpg_options() -> None:
    url = to_sync_url(
        "postgresql://user:s3cret@host:5432/db"
        "?prepared_statement_cache_size=0&ssl=require&timeout=5&application_name=otari"
    )
    assert url.startswith("postgresql+psycopg2://")
    assert "prepared_statement_cache_size" not in url
    assert "sslmode=require" in url
    assert "connect_timeout=5" in url
    assert "application_name=otari" in url

    preserved = to_sync_url("postgresql://user:s3cret@host:5432/db?sslmode=verify-full&ssl=require")
    assert "sslmode=verify-full" in preserved
    assert "ssl=require" not in preserved


@pytest.mark.parametrize(
    ("database_url", "expected"),
    [
        # urlsplit reads the "#" as a fragment, leaving the rest of the password in clear.
        ("postgresql://user:fake#pass@db/otari", "postgresql://user:***@db/otari"),
        (
            "postgresql+asyncpg://u:s3cret@host:5432/db?sslmode=require",
            "postgresql+asyncpg://u:***@host:5432/db?sslmode=***",
        ),
        ("sqlite:////data/otari.db", "sqlite:////data/otari.db"),
        # A port SQLAlchemy cannot read keeps the host for the diagnostic; urlsplit still masks it.
        ("postgresql://user:pw@db:notaport/otari", "postgresql://user:***@db:notaport/otari"),
        # Unparseable URL with "#" or "?" fails closed because urlsplit truncates before the credentials.
        ("postgresql://user:fake#pass@db:notaport/otari", "***"),
        ("postgresql://user:fake?pass@db:notaport/otari", "***"),
    ],
)
def test_redact_database_url(database_url: str, expected: str) -> None:
    assert redact_database_url(database_url) == expected


@pytest.mark.asyncio
async def test_auto_migrate_accepts_async_sqlite_url(tmp_path: Path) -> None:
    """The URL README documents must survive startup with auto_migrate on."""
    db_path = tmp_path / "async-url.db"
    config = GatewayConfig(database_url=f"sqlite+aiosqlite:///{db_path}", auto_migrate=True)

    init_db(config)
    try:
        # Migrations ran against the same database the app engine is pointed at,
        # so a table the schema defines is queryable rather than missing.
        async with create_session() as db:
            assert (await db.execute(text("SELECT COUNT(*) FROM users"))).scalar_one() == 0
    finally:
        reset_db()
    assert db_path.exists()
