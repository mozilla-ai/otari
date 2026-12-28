"""``d7c4e9a2b613``: the rows the old invitation flow left, and the ones it did not."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, text
from sqlalchemy.orm import Session

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "d7c4e9a2b613"
_BEFORE = "a8e4c2b7d1f6"
_NOW = datetime(2026, 12, 16, tzinfo=UTC)


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


def _insert(connection: Connection, table: str, row: dict[str, Any]) -> None:
    columns = ", ".join(row)
    values = ", ".join(f":{name}" for name in row)
    connection.execute(text(f'INSERT INTO "{table}" ({columns}) VALUES ({values})'), row)


# Each identity by the state it is in, against what the cutover should leave.
_PLACEHOLDER = "placeholder@example.com"
_WITH_PASSWORD = "haspassword@example.com"
_WITH_SESSION = "hassession@example.com"
_WITH_OTHER_MEMBERSHIP = "elsewhere@example.com"
_ACTIVE_MEMBER = "member@example.com"
_SUSPENDED_MEMBER = "suspended@example.com"
_SUPERUSER = "operator@example.com"


def _seed(engine: Engine) -> dict[str, uuid.UUID]:
    """One identity per state, each with the membership and invitation that state implies."""
    organization_id, other_organization_id = uuid.uuid4(), uuid.uuid4()
    identities = {
        address: uuid.uuid4()
        for address in (
            _PLACEHOLDER,
            _WITH_PASSWORD,
            _WITH_SESSION,
            _WITH_OTHER_MEMBERSHIP,
            _ACTIVE_MEMBER,
            _SUSPENDED_MEMBER,
            _SUPERUSER,
        )
    }
    with engine.begin() as connection:
        for name, slug, identifier in (
            ("Alpha", "alpha", organization_id),
            ("Beta", "beta", other_organization_id),
        ):
            _insert(
                connection,
                "organization",
                {"id": str(identifier), "name": name, "slug": slug, "created_at": _NOW, "updated_at": _NOW},
            )

        for address, identifier in identities.items():
            _insert(
                connection,
                "user",
                {
                    "id": str(identifier),
                    "email": address,
                    "is_active": True,
                    "is_superuser": address == _SUPERUSER,
                    "created_at": _NOW,
                    "updated_at": _NOW,
                    "active_organization_id": str(organization_id),
                    "default_organization_id": str(organization_id),
                    "hashed_password": "argon2-stand-in" if address == _WITH_PASSWORD else None,
                },
            )

        _insert(
            connection,
            "dashboard_sessions",
            {
                "token_hash": "a" * 64,
                "user_id": str(identities[_WITH_SESSION]),
                "created_at": _NOW,
                "expires_at": _NOW + timedelta(days=1),
            },
        )

        memberships: dict[str, uuid.UUID] = {}
        for address, status, organization in (
            (_PLACEHOLDER, "invited", organization_id),
            (_WITH_PASSWORD, "invited", organization_id),
            (_WITH_SESSION, "invited", organization_id),
            (_WITH_OTHER_MEMBERSHIP, "invited", organization_id),
            (_WITH_OTHER_MEMBERSHIP, "active", other_organization_id),
            (_ACTIVE_MEMBER, "active", organization_id),
            (_SUSPENDED_MEMBER, "suspended", organization_id),
            (_SUPERUSER, "invited", organization_id),
        ):
            membership_id = uuid.uuid4()
            memberships[f"{address}:{status}"] = membership_id
            _insert(
                connection,
                "organization_member",
                {
                    "id": str(membership_id),
                    "organization_id": str(organization),
                    "user_id": str(identities[address]),
                    "role": "member",
                    "status": status,
                    "granted_through": "invitation",
                    "created_at": _NOW,
                    "updated_at": _NOW,
                },
            )

        for address, status, membership_key in (
            (_PLACEHOLDER, "pending", f"{_PLACEHOLDER}:invited"),
            (_WITH_PASSWORD, "expired", f"{_WITH_PASSWORD}:invited"),
            (_ACTIVE_MEMBER, "accepted", f"{_ACTIVE_MEMBER}:active"),
            (_SUSPENDED_MEMBER, "pending", f"{_SUSPENDED_MEMBER}:suspended"),
        ):
            _insert(
                connection,
                "invitation",
                {
                    "id": str(uuid.uuid4()),
                    "email": address,
                    "organization_id": str(organization_id),
                    "organization_member_id": str(memberships[membership_key]),
                    "token_hash": f"{address}-{status}",
                    "workspace_assignments": "[]",
                    "status": status,
                    "expires_at": _NOW + timedelta(days=7),
                    "created_at": _NOW,
                    "updated_at": _NOW,
                },
            )
    return identities


def _addresses(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        return {address for (address,) in connection.execute(text('SELECT email FROM "user"'))}


def _membership_states(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        return {
            f"{address}:{status}"
            for address, status in connection.execute(
                text('SELECT u.email, m.status FROM organization_member m JOIN "user" u ON u.id = m.user_id')
            )
        }


def _invitation_states(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        return {
            f"{address}:{status}"
            for address, status in connection.execute(text("SELECT email, status FROM invitation"))
        }


def test_the_cutover_clears_only_what_nobody_answered_and_nobody_used(test_db: Session, postgres_url: str) -> None:
    engine = test_db.get_bind()
    assert isinstance(engine, Engine)
    test_db.close()
    config = _alembic_config(postgres_url)
    try:
        command.downgrade(config, _BEFORE)
        _seed(engine)

        command.upgrade(config, _REVISION)

        assert _addresses(engine) == {
            _WITH_PASSWORD,
            _WITH_SESSION,
            _WITH_OTHER_MEMBERSHIP,
            _ACTIVE_MEMBER,
            _SUSPENDED_MEMBER,
            _SUPERUSER,
        }
        assert _membership_states(engine) == {
            f"{_WITH_OTHER_MEMBERSHIP}:active",
            f"{_ACTIVE_MEMBER}:active",
            f"{_SUSPENDED_MEMBER}:suspended",
        }
        # The accepted one is a closed record. The suspended member's own membership
        # survives, so only the invitation to it goes.
        assert _invitation_states(engine) == {f"{_ACTIVE_MEMBER}:accepted"}
    finally:
        test_db.close()
        command.upgrade(config, "head")
