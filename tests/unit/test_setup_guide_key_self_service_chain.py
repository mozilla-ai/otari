"""``64867fdb472d``: the setup guide's keys recorded as their holders', on SQLite, over each population.

The revision decides two things for keys already issued: that the guide's key is one its
holder made, and which of those are switched off because their holder is already a viewer or
deactivated. Getting the second wrong in one direction leaves a demoted admin's key working;
in the other it switches off a key nobody demoted. Each population below is one of those
decisions. The PostgreSQL half is ``tests/integration/test_setup_guide_key_self_service_migration.py``.

SQLite because the OSS edition ships it by default, and its ``Uuid`` columns are CHAR(32), which
the revision has to match against the dashed id ``api_keys.user_id`` holds.
"""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text

import gateway.models  # noqa: F401  (registers every table on the shared metadata)

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_REVISION = "64867fdb472d"
_BEFORE = "d7e2a9c4b6f1"
_NOW = datetime(2026, 11, 26, tzinfo=UTC)


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


@pytest.fixture
def sqlite_before(tmp_path: Path) -> Iterator[tuple[Config, Engine]]:
    database_url = f"sqlite:///{tmp_path / 'setup-keys.db'}"
    config = _alembic_config(database_url)
    command.upgrade(config, _BEFORE)
    engine = create_engine(database_url)
    try:
        yield config, engine
    finally:
        engine.dispose()


# ``(is_active, self_service, disabled_reason)``.
_State = tuple[bool, bool | None, str | None]
_ON = (True, True, None)
_OFF = (False, True, None)
_OUT_OF_REACH = (False, True, "operator")


class _Seed:
    """Rows as the app writes them: ``Uuid`` columns as CHAR(32), ``api_keys.user_id`` dashed."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.organization = self._organization("alpha")
        self.other_organization = self._organization("beta")

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        columns = ", ".join(f'"{name}"' for name in row)
        values = ", ".join(f":{name}" for name in row)
        with self.engine.begin() as connection:
            connection.execute(text(f'INSERT INTO "{table}" ({columns}) VALUES ({values})'), row)

    def _organization(self, slug: str) -> uuid.UUID:
        organization_id = uuid.uuid4()
        self._insert("organization", {"id": organization_id.hex, "name": slug.title(), "slug": slug})
        return organization_id

    def workspace(self, organization_id: uuid.UUID | None = None) -> uuid.UUID:
        workspace_id = uuid.uuid4()
        self._insert(
            "workspace",
            {
                "id": workspace_id.hex,
                "organization_id": (organization_id or self.organization).hex,
                "name": f"Workspace {workspace_id.hex[:8]}",
                "activation_classification": "eligible",
            },
        )
        return workspace_id

    def account(self, *, is_active: bool = True) -> uuid.UUID:
        account_id = uuid.uuid4()
        self._insert("user", {"id": account_id.hex, "is_active": is_active, "is_superuser": False})
        self._insert(
            "users",
            {
                "user_id": str(account_id),
                "spend": 0,
                "blocked": False,
                "created_at": _NOW,
                "updated_at": _NOW,
                "metadata": "{}",
            },
        )
        return account_id

    def organization_role(
        self, account_id: uuid.UUID, role: str, organization_id: uuid.UUID | None = None, *, status: str = "active"
    ) -> None:
        self._insert(
            "organization_member",
            {
                "id": uuid.uuid4().hex,
                "organization_id": (organization_id or self.organization).hex,
                "user_id": account_id.hex,
                "role": role,
                "status": status,
            },
        )

    def workspace_role(
        self, account_id: uuid.UUID, workspace_id: uuid.UUID, role: str, *, status: str = "active"
    ) -> None:
        self._insert(
            "workspace_member",
            {
                "id": uuid.uuid4().hex,
                "workspace_id": workspace_id.hex,
                "user_id": account_id.hex,
                "role": role,
                "status": status,
            },
        )

    def key(
        self,
        workspace_id: uuid.UUID,
        user_id: str,
        *,
        setup: bool,
        is_active: bool = True,
        self_service: bool | None = None,
        disabled_reason: str | None = None,
        is_service_key: bool = False,
    ) -> str:
        key_id = str(uuid.uuid4())
        self._insert(
            "api_keys",
            {
                "id": key_id,
                "key_hash": uuid.uuid4().hex,
                "workspace_id": workspace_id.hex,
                "user_id": user_id,
                "is_active": is_active,
                "self_service": self_service,
                "disabled_reason": disabled_reason,
                "is_service_key": is_service_key,
                "created_at": _NOW,
                "metadata": "{}",
            },
        )
        if setup:
            self._insert(
                "workspace_activation_state",
                {"workspace_id": workspace_id.hex, "api_key_id": key_id, "created_at": _NOW, "updated_at": _NOW},
            )
        return key_id

    def read(self, key_id: str) -> _State:
        with self.engine.connect() as connection:
            row = connection.execute(
                text("SELECT is_active, self_service, disabled_reason FROM api_keys WHERE id = :id"), {"id": key_id}
            ).one()
        return bool(row[0]), None if row[1] is None else bool(row[1]), row[2]

    def holder_in(
        self, workspace: uuid.UUID, *, organization: str | None = "member", workspace_role: str | None = "admin"
    ) -> uuid.UUID:
        """An account with these roles: an active membership of each one named, none where it is None."""
        holder = self.account()
        if organization is not None:
            self.organization_role(holder, organization)
        if workspace_role is not None:
            self.workspace_role(holder, workspace, workspace_role)
        return holder


def _populations(seed: _Seed) -> dict[str, tuple[str, _State]]:
    """Each key, and the state the revision must leave it in."""
    cases: dict[str, tuple[str, _State]] = {}

    def guide_key(name: str, holder: uuid.UUID, workspace: uuid.UUID, expected: _State, **key: Any) -> None:
        cases[name] = (seed.key(workspace, str(holder), setup=True, **key), expected)

    # Made a viewer of the key's workspace: switched off, with no reason.
    workspace = seed.workspace()
    holder = seed.holder_in(workspace, workspace_role="viewer")
    guide_key("workspace viewer", holder, workspace, _OFF)
    # Their key the guide did not issue is of unrecorded origin, and left as it is.
    cases["not the guide's"] = (seed.key(workspace, str(holder), setup=False), (True, None, None))

    # Made a viewer of the organization, still an admin of the workspace: switched off.
    workspace = seed.workspace()
    guide_key("organization viewer", seed.holder_in(workspace, organization="viewer"), workspace, _OFF)

    # Deactivated: switched off.
    workspace = seed.workspace()
    holder = seed.account(is_active=False)
    seed.organization_role(holder, "member")
    seed.workspace_role(holder, workspace, "admin")
    guide_key("deactivated", holder, workspace, _OFF)

    # Still an admin of both: recorded, left on.
    workspace = seed.workspace()
    guide_key("admin", seed.holder_in(workspace, organization="admin"), workspace, _ON)

    # An organization admin reaches a workspace they are no member of: left on.
    workspace = seed.workspace()
    guide_key(
        "organization admin outside the workspace",
        seed.holder_in(workspace, organization="admin", workspace_role=None),
        workspace,
        _ON,
    )

    # A viewer of another workspace and of another organization only: left on.
    workspace = seed.workspace()
    elsewhere = seed.workspace()
    holder = seed.holder_in(workspace)
    seed.organization_role(holder, "viewer", seed.other_organization)
    seed.workspace_role(holder, elsewhere, "viewer")
    guide_key("viewer elsewhere", holder, workspace, _ON)

    # No longer reaching the workspace: switched off with the reason a removal records.
    workspace = seed.workspace()
    guide_key(
        "organization member outside the workspace",
        seed.holder_in(workspace, workspace_role=None),
        workspace,
        _OUT_OF_REACH,
    )
    workspace = seed.workspace()
    holder = seed.holder_in(workspace, workspace_role=None)
    seed.workspace_role(holder, workspace, "admin", status="suspended")
    guide_key("suspended in the workspace", holder, workspace, _OUT_OF_REACH)
    # Took it as an organization admin, then made a viewer of the organization: out of reach too.
    workspace = seed.workspace()
    guide_key(
        "organization viewer outside the workspace",
        seed.holder_in(workspace, organization="viewer", workspace_role=None),
        workspace,
        _OUT_OF_REACH,
    )
    workspace = seed.workspace()
    holder = seed.account(is_active=False)
    seed.organization_role(holder, "member")
    guide_key("deactivated outside the workspace", holder, workspace, _OUT_OF_REACH)

    # A removal or suspension from the organization switched off every key they held there, the
    # guide's too, so one still on was switched on again by an operator: left on.
    workspace = seed.workspace()
    guide_key("removed from the organization", seed.holder_in(workspace, organization=None), workspace, _ON)
    workspace = seed.workspace()
    holder = seed.holder_in(workspace, organization=None)
    seed.organization_role(holder, "viewer", status="suspended")
    guide_key("suspended in the organization", holder, workspace, _ON)

    # Left on with a reason by an earlier guide's rotation: switched off, keeping it.
    workspace = seed.workspace()
    guide_key(
        "on with a reason",
        seed.holder_in(workspace, organization="admin"),
        workspace,
        (False, True, "revoked"),
        disabled_reason="revoked",
    )

    # Already off: recorded, stays off.
    workspace = seed.workspace()
    guide_key("already off", seed.holder_in(workspace, workspace_role="viewer"), workspace, _OFF, is_active=False)

    # An origin already recorded is not rewritten, and an operator's key is not a member's to switch off.
    workspace = seed.workspace()
    guide_key(
        "recorded already",
        seed.holder_in(workspace, workspace_role="viewer"),
        workspace,
        (True, False, None),
        self_service=False,
    )

    # A key an operator made a service key is the organization's: not recorded as a member's, nor switched off.
    workspace = seed.workspace()
    guide_key(
        "service key",
        seed.holder_in(workspace, workspace_role="viewer"),
        workspace,
        (True, None, None),
        is_service_key=True,
    )

    # An organization admin who is a viewer of the workspace may still write keys there: left on.
    workspace = seed.workspace()
    guide_key(
        "organization admin who views the workspace",
        seed.holder_in(workspace, organization="admin", workspace_role="viewer"),
        workspace,
        _ON,
    )

    # Keys a member made elsewhere than the guide, the ones a demotion from organization owner or
    # admin left on: out of reach, or where they are now only a viewer.
    def member_key(name: str, holder: uuid.UUID, workspace: uuid.UUID, expected: _State) -> None:
        cases[name] = (seed.key(workspace, str(holder), setup=False, self_service=True), expected)

    workspace = seed.workspace()
    member_key("member's key out of reach", seed.holder_in(workspace, workspace_role=None), workspace, _OUT_OF_REACH)
    workspace = seed.workspace()
    member_key("member's key where they view", seed.holder_in(workspace, workspace_role="viewer"), workspace, _OFF)
    # The listeners switched these off when the change happened, so one still on was an operator's choice.
    workspace = seed.workspace()
    member_key("organization viewer's key", seed.holder_in(workspace, organization="viewer"), workspace, _ON)
    workspace = seed.workspace()
    holder = seed.account(is_active=False)
    seed.organization_role(holder, "member")
    seed.workspace_role(holder, workspace, "admin")
    member_key("deactivated account's key", holder, workspace, _ON)
    workspace = seed.workspace()
    member_key(
        "organization admin's key where they view",
        seed.holder_in(workspace, organization="admin", workspace_role="viewer"),
        workspace,
        _ON,
    )
    workspace = seed.workspace()
    member_key(
        "organization viewer's key outside the workspace",
        seed.holder_in(workspace, organization="viewer", workspace_role=None),
        workspace,
        _ON,
    )
    workspace = seed.workspace()
    holder = seed.account(is_active=False)
    seed.organization_role(holder, "member")
    member_key("deactivated account's key outside the workspace", holder, workspace, _ON)
    workspace = seed.workspace()
    holder = seed.holder_in(workspace, organization=None)
    seed.organization_role(holder, "member", status="suspended")
    member_key("suspended member's key", holder, workspace, _ON)
    # A member removed from the workspace, or made a viewer there, whose key an operator switched on
    # again looks the same as "member's key out of reach" and "member's key where they view": off too.

    # A holder whose id is not an account's: recorded, and nothing to compare, so left on.
    workspace = seed.workspace()
    with seed.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (user_id, spend, blocked, created_at, updated_at, metadata) "
                "VALUES ('default', 0, 0, :now, :now, '{}')"
            ),
            {"now": _NOW},
        )
    cases["not an account"] = (seed.key(workspace, "default", setup=True), _ON)
    return cases


def test_the_revision_records_the_guides_keys_and_switches_off_those_a_role_change_missed(
    sqlite_before: tuple[Config, Engine],
) -> None:
    config, engine = sqlite_before
    seed = _Seed(engine)
    cases = _populations(seed)

    command.upgrade(config, _REVISION)

    assert {name: seed.read(key_id) for name, (key_id, _) in cases.items()} == {
        name: expected for name, (_, expected) in cases.items()
    }


def test_the_revision_round_trips(sqlite_before: tuple[Config, Engine]) -> None:
    config, engine = sqlite_before
    seed = _Seed(engine)
    cases = _populations(seed)
    command.upgrade(config, _REVISION)

    command.downgrade(config, _BEFORE)
    command.upgrade(config, _REVISION)

    # Nothing it switched off comes back on, and a second pass changes nothing.
    assert {name: seed.read(key_id) for name, (key_id, _) in cases.items()} == {
        name: expected for name, (_, expected) in cases.items()
    }
