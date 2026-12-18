"""``d7c4e9a2b613``'s cutover deletions, on SQLite, over the populations it must tell apart.

The revision deletes rows, so a test that is too permissive loses an account somebody
uses. SQLite because the OSS edition ships it by default, and because the identity
tests join on a column it stores as CHAR(32) rather than a native UUID.
"""

from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text

import gateway.models  # noqa: F401  (registers every table on the shared metadata)

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "d7c4e9a2b613"
_BEFORE = "a8e4c2b7d1f6"
_NOW = "2026-12-16 00:00:00"
_LATER = "2026-12-23 00:00:00"


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


@pytest.fixture
def sqlite_before(tmp_path: Path) -> Iterator[tuple[Config, Engine]]:
    database_url = f"sqlite:///{tmp_path / 'invitation-cutover.db'}"
    config = _alembic_config(database_url)
    command.upgrade(config, _BEFORE)
    engine = create_engine(database_url)
    try:
        yield config, engine
    finally:
        engine.dispose()


def _organization(engine: Engine, *, slug: str) -> str:
    # `uuid4().hex`, not `str(uuid4())`: SQLAlchemy's `Uuid` stores as CHAR(32) on
    # SQLite, so a dashed string would join to nothing the app wrote.
    organization_id = uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO organization (id, name, slug, created_at, updated_at) "
                "VALUES (:id, :slug, :slug, :now, :now)"
            ),
            {"id": organization_id, "slug": slug, "now": _NOW},
        )
    return organization_id


def _identity(engine: Engine, *, email: str, organization_id: str, password: str | None = None) -> str:
    identity_id = uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "user" (id, email, is_active, is_superuser, hashed_password, created_at, updated_at, '
                "active_organization_id, default_organization_id) "
                "VALUES (:id, :email, 1, 0, :password, :now, :now, :organization, :organization)"
            ),
            {
                "id": identity_id,
                "email": email,
                "password": password,
                "now": _NOW,
                "organization": organization_id,
            },
        )
    return identity_id


def _membership(engine: Engine, *, identity_id: str, organization_id: str, status: str) -> str:
    membership_id = uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO organization_member (id, organization_id, user_id, role, status, granted_through, "
                "created_at, updated_at) "
                "VALUES (:id, :organization, :identity, 'member', :status, 'invitation', :now, :now)"
            ),
            {
                "id": membership_id,
                "organization": organization_id,
                "identity": identity_id,
                "status": status,
                "now": _NOW,
            },
        )
    return membership_id


def _invitation(engine: Engine, *, email: str, organization_id: str, membership_id: str, status: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO invitation (id, email, organization_id, organization_member_id, token_hash, "
                "workspace_assignments, status, expires_at, created_at, updated_at) "
                "VALUES (:id, :email, :organization, :membership, :token, '[]', :status, :expires, :now, :now)"
            ),
            {
                "id": uuid4().hex,
                "email": email,
                "organization": organization_id,
                "membership": membership_id,
                "token": f"{email}-{status}",
                "status": status,
                "expires": _LATER,
                "now": _NOW,
            },
        )


def _addresses(engine: Engine) -> set[str]:
    with engine.begin() as connection:
        return {address for (address,) in connection.execute(text('SELECT email FROM "user"'))}


def test_an_identity_nobody_used_goes_and_one_with_a_password_stays(
    sqlite_before: tuple[Config, Engine],
) -> None:
    config, engine = sqlite_before
    organization_id = _organization(engine, slug="alpha")
    placeholder = _identity(engine, email="placeholder@example.com", organization_id=organization_id)
    with_password = _identity(
        engine, email="haspassword@example.com", organization_id=organization_id, password="argon2-stand-in"
    )
    _invitation(
        engine,
        email="placeholder@example.com",
        organization_id=organization_id,
        membership_id=_membership(engine, identity_id=placeholder, organization_id=organization_id, status="invited"),
        status="pending",
    )
    _membership(engine, identity_id=with_password, organization_id=organization_id, status="invited")

    command.upgrade(config, _REVISION)

    assert _addresses(engine) == {"haspassword@example.com"}


def test_a_suspended_membership_and_the_identity_behind_it_stay(sqlite_before: tuple[Config, Engine]) -> None:
    config, engine = sqlite_before
    organization_id = _organization(engine, slug="alpha")
    suspended = _identity(engine, email="suspended@example.com", organization_id=organization_id)
    _membership(engine, identity_id=suspended, organization_id=organization_id, status="suspended")

    command.upgrade(config, _REVISION)

    with engine.begin() as connection:
        statuses = {status for (status,) in connection.execute(text("SELECT status FROM organization_member"))}
    assert statuses == {"suspended"}
    assert _addresses(engine) == {"suspended@example.com"}
