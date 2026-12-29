"""Tenancy identities own request-plane rows, so a member can hold an API key.

Keys, budgets, and usage hang off the gateway's string-keyed ``users`` table;
members are UUID-keyed ``user`` rows. Nothing joins them, so before this a member
could be admitted and then not be given a key. These cover the bridge:
that admitting a member mints the owner row, that the ID the members list
reports is one ``POST /api/v1/keys`` actually accepts, and that re-admitting
someone reuses their row rather than minting a second or resurrecting a clean
one.
"""

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

from _mail_support import RecordingTransport, configure_mail
from _roster_support import operator_organization_id, session_from_an_invitation, write_invitation_row
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.api_keys import APIKey
from gateway.models.users import User as GatewayUser
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.repositories.users_repository import ensure_attribution_user, get_or_create_attribution_user
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME
from gateway.services.tenancy import OrganizationService

from .conftest import _to_async_url
from .tenancy_helpers import create_organization, membership_writes
from .test_organization_invitation_repository import _backend_pid, _wait_until_one_backend_blocks_another


def _roster_row(client: TestClient, headers: dict[str, str], email: str) -> dict[str, Any]:
    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=headers).json()
    return next(row for row in roster["data"] if row["email"] == email)


PASSWORD = "a-real-password"  # pragma: allowlist secret


@pytest.fixture
def admit_member(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> Callable[[str], dict[str, Any]]:
    """Admit a member at an address, and answer with their listed row.

    The members list is what carries ``attribution_user_id``. Neither the
    invitation result nor the acceptance result reports it.

    The account is made on the first admission of an address and reused after, so a test can
    re-admit someone the way a second invitation does.
    """
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    organization_id = operator_organization_id(client, master_key_header)
    sessions: dict[str, str] = {}

    def _admit(email: str) -> dict[str, Any]:
        token = write_invitation_row(db_session, organization_id=organization_id, email=email)
        if email not in sessions:
            sessions[email] = session_from_an_invitation(client, email=email, password=PASSWORD, token=token)
        accepted = client.post(
            f"{API_ROOT}/invitations/accept", json={"token": token}, cookies={SESSION_COOKIE_NAME: sessions[email]}
        )
        assert accepted.status_code == 200, accepted.text
        return _roster_row(client, master_key_header, email)

    return _admit


def _gateway_user(session_factory: Callable[[], Session], user_id: str) -> GatewayUser | None:
    session = session_factory()
    try:
        return session.get(GatewayUser, user_id)
    finally:
        session.close()


def test_admitting_a_member_mints_the_row_a_key_can_be_billed_to(
    client: TestClient,
    master_key_header: dict[str, str],
    admit_member: Callable[[str], dict[str, Any]],
    db_session_factory: Callable[[], Session],
) -> None:
    """The billing row's id follows the identity's, and its alias is the address."""
    created = admit_member("ada@example.com")

    attribution_user_id = created["attribution_user_id"]
    assert attribution_user_id == str(uuid.UUID(created["user_id"]))

    row = _gateway_user(db_session_factory, attribution_user_id)
    assert row is not None
    assert row.alias == "ada@example.com"
    assert row.deleted_at is None

    # The ID is reported to be used, so the endpoint that spends it is what says it is one.
    keyed = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "ada", "user_id": attribution_user_id},
        headers=master_key_header,
    )
    assert keyed.status_code == 200, keyed.text


def test_first_boot_gives_the_operator_one_too(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    operator_row = next(row for row in roster["data"] if row["full_name"] == "Operator")

    # The operator identity has no email, so the roster is the only place its id
    # is reported; the point of the assertion is that it is reported at all.
    assert operator_row["attribution_user_id"] == operator_row["user_id"]

    row = _gateway_user(db_session_factory, operator_row["attribution_user_id"])
    assert row is not None
    assert row.alias == "Operator"


def test_re_admitting_a_removed_member_reuses_the_same_row(
    client: TestClient,
    master_key_header: dict[str, str],
    admit_member: Callable[[str], dict[str, Any]],
    db_session_factory: Callable[[], Session],
) -> None:
    created = admit_member("ada@example.com")
    attribution_user_id = created["attribution_user_id"]

    member_id = _roster_row(client, master_key_header, "ada@example.com")["organization_member_id"]
    removed = client.delete(f"{API_ROOT}/organizations/me/members/{member_id}", headers=master_key_header)
    assert removed.status_code == 200, removed.text

    re_admitted = admit_member("ada@example.com")

    assert re_admitted["attribution_user_id"] == attribution_user_id
    session = db_session_factory()
    try:
        rows = session.query(GatewayUser).filter(GatewayUser.alias == "ada@example.com").all()
        assert len(rows) == 1
    finally:
        session.close()


def test_re_admitting_preserves_spend_identity_revocation(
    client: TestClient,
    master_key_header: dict[str, str],
    admit_member: Callable[[str], dict[str, Any]],
    db_session_factory: Callable[[], Session],
) -> None:
    """Re-admission cannot restore spend, clear counters, or reactivate existing keys."""
    created = admit_member("ada@example.com")
    attribution_user_id = created["attribution_user_id"]
    budget = client.post(
        f"{API_ROOT}/budgets",
        json={"max_budget": 100.0, "budget_duration_sec": 60},
        headers=master_key_header,
    )
    assert budget.status_code == 200, budget.text
    budget_id = budget.json()["budget_id"]
    keyed = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "ada-original", "user_id": attribution_user_id},
        headers=master_key_header,
    )
    assert keyed.status_code == 200, keyed.text
    key_id = keyed.json()["id"]

    session = db_session_factory()
    try:
        row = session.get(GatewayUser, attribution_user_id)
        assert row is not None
        row.spend = Decimal("12.5")
        row.budget_id = budget_id
        session.commit()
    finally:
        session.close()

    deleted = client.delete(f"{API_ROOT}/users/{attribution_user_id}", headers=master_key_header)
    assert deleted.status_code == 204, deleted.text
    revoked = _gateway_user(db_session_factory, attribution_user_id)
    assert revoked is not None and revoked.deleted_at is not None
    assert _roster_row(client, master_key_header, "ada@example.com")["attribution_user_id"] is None

    member_id = _roster_row(client, master_key_header, "ada@example.com")["organization_member_id"]
    removed = client.delete(f"{API_ROOT}/organizations/me/members/{member_id}", headers=master_key_header)
    assert removed.status_code == 200, removed.text
    re_admitted = admit_member("ada@example.com")

    assert re_admitted["user_id"] == created["user_id"]
    assert re_admitted["attribution_user_id"] is None
    row = _gateway_user(db_session_factory, attribution_user_id)
    assert row is not None
    assert row.deleted_at == revoked.deleted_at
    assert row.spend == Decimal("12.5")
    assert row.budget_id == budget_id
    session = db_session_factory()
    try:
        key = session.get(APIKey, key_id)
        assert key is not None
        assert key.is_active is False
    finally:
        session.close()

    refused = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "ada-again", "user_id": attribution_user_id},
        headers=master_key_header,
    )
    assert refused.status_code == 404, refused.text


@pytest.mark.asyncio
async def test_claiming_an_address_cannot_restore_revoked_spend_by_founding_an_organization(
    async_db: AsyncSession,
) -> None:
    original = await create_organization(async_db, slug="original")
    identity = await UserRepository(async_db).create_local_identity(
        full_name="Invitee", active_organization_id=original.id, email="ada@example.com"
    )
    owner_id = str(identity.id)
    revoked_at = datetime.now(UTC)
    async_db.add(GatewayUser(user_id=owner_id, deleted_at=revoked_at, spend=Decimal("12.5")))
    await async_db.commit()
    service = OrganizationService(async_db, **membership_writes(async_db))

    assert await service.provision_tenancy_for_claim(identity, open_signup=True, full_name="Ada")

    assert identity.active_organization_id is not None
    assert identity.active_organization_id != original.id
    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(
        identity.active_organization_id, identity.id
    )
    assert membership is not None and membership.status == "active"
    async_db.expire_all()
    owner = await async_db.get(GatewayUser, owner_id)
    assert owner is not None
    assert owner.deleted_at == revoked_at
    assert owner.spend == Decimal("12.5")


@pytest.mark.asyncio
async def test_intentional_owner_restoration_still_preserves_spend(async_db: AsyncSession) -> None:
    async_db.add(GatewayUser(user_id="restorable", deleted_at=datetime.now(UTC), spend=Decimal("12.5")))
    await async_db.commit()

    await get_or_create_attribution_user(async_db, user_id="restorable", alias="Restored")
    await async_db.commit()

    async_db.expire_all()
    owner = await async_db.get(GatewayUser, "restorable")
    assert owner is not None
    assert owner.deleted_at is None
    assert owner.spend == Decimal("12.5")


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", [False, True])
async def test_provisioning_adopts_a_concurrent_insert_without_changing_it(postgres_url: str, revoked: bool) -> None:
    engine = create_async_engine(_to_async_url(postgres_url))
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    deleted_at = datetime.now(UTC) if revoked else None
    try:
        async with sessions() as inserting, sessions() as provisioning, sessions() as watcher:
            inserting.add(GatewayUser(user_id="raced", alias="Original", deleted_at=deleted_at, spend=Decimal("12.5")))
            await inserting.flush()
            holder = await _backend_pid(inserting)
            waiter = await _backend_pid(provisioning)
            pending = asyncio.create_task(ensure_attribution_user(provisioning, user_id="raced", alias="Replacement"))
            # Committing only once the insert is waiting is what puts the conflict inside the SAVEPOINT.
            await _wait_until_one_backend_blocks_another(watcher, blocked=waiter, by=holder)
            await inserting.commit()
            owner = await asyncio.wait_for(pending, timeout=10)
            assert owner.deleted_at == deleted_at
            assert owner.spend == Decimal("12.5")
            assert owner.alias == "Original"
            await provisioning.commit()
        async with sessions() as checking:
            stored = await checking.get(GatewayUser, "raced")
            assert stored is not None
            assert stored.deleted_at == deleted_at
    finally:
        await engine.dispose()


def test_the_membership_context_carries_the_callers_workspaces(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The shell picks a context and a default workspace from this one call."""
    context = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).json()

    memberships = context["workspace_memberships"]
    assert [m["name"] for m in memberships] == ["Default workspace"]
    assert memberships[0]["role"] == "owner"
    assert memberships[0]["workspace_id"]


def test_a_new_workspace_joins_the_callers_context(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    created = client.post(
        f"{API_ROOT}/workspaces",
        json={"name": "Platform team"},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text

    context = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).json()

    assert sorted(m["name"] for m in context["workspace_memberships"]) == [
        "Default workspace",
        "Platform team",
    ]


def test_the_context_lists_only_workspaces_the_caller_joined(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """Not a directory: a workspace the caller is not a member of stays out.

    Listing the organization's workspaces is a separate, authorized read; this
    field exists to seed a switcher, so it carries only what the caller belongs
    to.
    """
    from gateway.models.tenancy import Workspace

    context = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).json()
    organization_id = uuid.UUID(context["organization"]["id"])

    session = db_session_factory()
    try:
        session.add(Workspace(name="Someone else's", organization_id=organization_id))
        session.commit()
    finally:
        session.close()

    after = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).json()
    assert [m["name"] for m in after["workspace_memberships"]] == ["Default workspace"]
