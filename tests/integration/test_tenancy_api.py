"""The organization and workspace endpoints, end to end.

Three things are under test here, in rough order of how badly they would hurt if
they broke: that a master-key-authenticated operator is resolved to a real
identity with a default organization and workspace on first use (otari-ai#1716
option A), that the response shapes the ported dashboard pages will be generated
from stay as they are, and that the authorization and tenant-scoping rules the
platform enforced survived the port.
"""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from sqlmodel import col

from _roster_support import SeededMember
from gateway.core.config import API_ROOT
from gateway.models.platform import RuntimeSetting
from gateway.models.tenancy import (
    MAX_WORKSPACE_ASSIGNMENTS,
    Organization,
    OrganizationMember,
    User,
    Workspace,
    WorkspaceMember,
)
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy.provisioning_service import (
    BOOTSTRAP_IDENTITY_KEY,
    DEFAULT_ORGANIZATION_NAME,
    DEFAULT_WORKSPACE_NAME,
)


def _context(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    response = client.get(f"{API_ROOT}/organizations/me", headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _add_identity(
    session_factory: Callable[[], Session],
    *,
    organization_id: uuid.UUID,
    full_name: str,
    email: str,
    role: str = "member",
    status: str = "active",
) -> uuid.UUID:
    """Insert a second identity with an organization membership.

    Written directly rather than through the API because this slice has no
    identity-creation endpoint: adding members arrives with the invitation flow.
    """
    session = session_factory()
    try:
        user = User(email=email, full_name=full_name, active_organization_id=organization_id)
        session.add(user)
        session.flush()
        session.add(
            OrganizationMember(
                organization_id=organization_id,
                user_id=user.id,
                role=role,
                status=status,
            )
        )
        session.commit()
        return user.id
    finally:
        session.close()


def _other_tenant(session_factory: Callable[[], Session]) -> tuple[uuid.UUID, uuid.UUID]:
    """Insert a second organization with a workspace, and return both ids.

    Written directly rather than through ``POST /api/v1/organizations``, which makes
    the caller its owner: these rows exist to be the organization the operator
    is *not* in, which is what every cross-tenant assertion here points at.
    """
    session = session_factory()
    try:
        organization = Organization(name="Elsewhere", slug=f"elsewhere-{uuid.uuid4().hex[:8]}")
        session.add(organization)
        session.flush()
        workspace = Workspace(name="Theirs", organization_id=organization.id)
        session.add(workspace)
        session.commit()
        return organization.id, workspace.id
    finally:
        session.close()


def _invite(
    client: TestClient,
    headers: dict[str, str],
    *,
    email: str,
    workspace_assignments: list[dict[str, Any]] | None = None,
) -> Any:
    """Issue an invitation, and answer with the response rather than its body.

    Several callers here assert a refusal, so the status is what they read.
    """
    body: dict[str, Any] = {"email": email, "role": "member"}
    if workspace_assignments is not None:
        body["workspace_assignments"] = workspace_assignments
    return client.post(f"{API_ROOT}/organizations/me/member-invitations", json=body, headers=headers)


# =============================================================================
# First boot
# =============================================================================


def test_first_request_provisions_the_default_organization(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The master key resolves to an owner identity in a default organization."""
    context = _context(client, master_key_header)

    assert context["organization"]["name"] == DEFAULT_ORGANIZATION_NAME
    assert context["organization"]["slug"] == "default"
    assert context["role"] == "owner"
    assert context["status"] == "active"
    assert "byo_provider_keys_allowed" not in context


@pytest.mark.parametrize("configured", [True, False])
def test_context_reports_whether_provider_keys_can_be_encrypted(
    client: TestClient,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    configured: bool,
) -> None:
    """The context carries the fact, so a tenant never has to read /api/v1/settings for it.

    ``GET /api/v1/settings`` reports the same thing as ``secret_key_configured`` and
    is operator-only, so the provider-key pages inferred it from a query that
    403s for every organization owner (#839).
    """
    if configured:
        monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    else:
        monkeypatch.delenv("OTARI_SECRET_KEY", raising=False)

    context = _context(client, master_key_header)

    assert context["provider_key_encryption_available"] is configured


def test_first_boot_also_provisions_a_default_workspace(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """An organization with no workspace has no usable surface, so one is created."""
    response = client.get(f"{API_ROOT}/workspaces", headers=master_key_header)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 1
    assert body["data"][0]["name"] == DEFAULT_WORKSPACE_NAME


def test_provisioning_is_idempotent(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """Repeated requests resolve the same identity instead of provisioning again."""
    first = _context(client, master_key_header)
    second = _context(client, master_key_header)

    assert first["organization_member_id"] == second["organization_member_id"]
    assert db_session.query(Organization).count() == 1
    assert db_session.query(User).count() == 1


def test_a_marker_that_no_longer_resolves_re_provisions(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """An unresolvable marker must self-heal, not wedge the deployment.

    The marker naming the operator identity is the only thing that makes
    provisioning idempotent, so a value that no longer resolves has to be
    replaced rather than inserted beside itself, which would collide on the
    primary key and leave every later request answering 500 forever.
    """
    _context(client, master_key_header)
    session = db_session_factory()
    try:
        marker = session.get(RuntimeSetting, BOOTSTRAP_IDENTITY_KEY)
        assert marker is not None
        marker.value = "not-a-uuid"
        session.commit()
    finally:
        session.close()

    recovered = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header)

    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["role"] == "owner"


def test_the_dashboard_session_cookie_also_authenticates(
    client: TestClient,
    test_config: Any,
    master_key_header: dict[str, str],
) -> None:
    """The tenancy routes accept what the rest of the management API accepts.

    And resolve the same identity from it: a session names the operator it was
    minted for (#647), so the cookie answers for the organization the master key
    answers for rather than for whatever provisioning happens to run next.
    """
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"master_key": test_config.master_key})
    assert signed_in.status_code == 200, signed_in.text

    response = client.get(f"{API_ROOT}/organizations/me")

    assert response.status_code == 200, response.text
    by_key = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header)
    assert signed_in.json()["active_organization_id"] == by_key.json()["organization"]["id"]
    assert response.json()["organization"]["id"] == by_key.json()["organization"]["id"]


@pytest.mark.parametrize(
    "path",
    [f"{API_ROOT}/organizations/me", f"{API_ROOT}/organizations/me/members", f"{API_ROOT}/workspaces"],
)
def test_tenancy_routes_require_a_credential(client: TestClient, path: str) -> None:
    response = client.get(path)

    assert response.status_code == 401


def test_an_api_key_is_not_an_operator(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """A request-plane credential must not reach the control plane's tenancy surface."""
    response = client.get(f"{API_ROOT}/organizations/me", headers=api_key_header)

    assert response.status_code == 401


# =============================================================================
# Organizations
# =============================================================================


def test_rename_the_active_organization(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.patch(f"{API_ROOT}/organizations/me", json={"name": "Acme"}, headers=master_key_header)

    assert response.status_code == 200, response.text
    assert response.json()["organization"]["name"] == "Acme"
    assert _context(client, master_key_header)["organization"]["name"] == "Acme"


# =============================================================================
# Creating an organization, and switching the active one
# =============================================================================


def test_creating_an_organization_makes_the_caller_its_owner(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The three rows a usable organization needs: itself, an owner, a workspace."""
    response = client.post(f"{API_ROOT}/organizations", json={"name": "Research"}, headers=master_key_header)

    assert response.status_code == 201, response.text
    created = response.json()
    assert created["name"] == "Research"
    # The slug is derived rather than sent, and carries a random suffix, so it
    # can never be the literal "default" that first boot adopts.
    assert created["slug"].startswith("research-")
    assert created["slug"] != "default"

    switched = client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": created["id"]},
        headers=master_key_header,
    )
    assert switched.status_code == 200, switched.text
    assert switched.json()["role"] == "owner"

    workspaces = client.get(f"{API_ROOT}/workspaces", headers=master_key_header)
    assert workspaces.status_code == 200, workspaces.text
    assert [row["name"] for row in workspaces.json()["data"]] == [DEFAULT_WORKSPACE_NAME]


def test_creating_an_organization_does_not_switch_into_it(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Creating and switching are two calls, so a create cannot move the caller."""
    before = _context(client, master_key_header)["organization"]["id"]

    client.post(f"{API_ROOT}/organizations", json={"name": "Research"}, headers=master_key_header)

    assert _context(client, master_key_header)["organization"]["id"] == before


def test_two_organizations_can_share_a_name(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The slug is unique, the name is not: the random suffix is what allows it."""
    first = client.post(f"{API_ROOT}/organizations", json={"name": "Research"}, headers=master_key_header)
    second = client.post(f"{API_ROOT}/organizations", json={"name": "Research"}, headers=master_key_header)

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text
    assert first.json()["slug"] != second.json()["slug"]


def test_a_whitespace_only_name_creates_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The same refusal the rename path gives, for the same reason."""
    response = client.post(f"{API_ROOT}/organizations", json={"name": "   "}, headers=master_key_header)

    assert response.status_code == 400
    memberships = client.get(f"{API_ROOT}/organizations/me/memberships", headers=master_key_header)
    assert memberships.json()["count"] == 1


def test_the_membership_list_names_the_organizations_the_caller_is_in(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """What a switcher renders, including which row is the current one."""
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Research"}, headers=master_key_header).json()

    response = client.get(f"{API_ROOT}/organizations/me/memberships", headers=master_key_header)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 2
    by_id = {row["organization"]["id"]: row for row in body["data"]}
    assert by_id[created["id"]]["role"] == "owner"
    assert by_id[created["id"]]["is_active_organization"] is False
    active = _context(client, master_key_header)["organization"]["id"]
    assert by_id[active]["is_active_organization"] is True


def test_the_membership_list_omits_an_organization_the_caller_is_only_invited_to(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """An invited or suspended membership is not a destination, so it is not offered."""
    # First, so the deployment provisions its own tenancy before a second
    # organization exists: ``_refuse_to_shadow_existing_tenancy`` refuses to
    # provision beside organizations it did not create.
    active_id = _context(client, master_key_header)["organization"]["id"]
    elsewhere_id, _ = _other_tenant(db_session_factory)
    session = db_session_factory()
    try:
        marker = session.get(RuntimeSetting, BOOTSTRAP_IDENTITY_KEY)
        assert marker is not None
        session.add(
            OrganizationMember(
                organization_id=elsewhere_id,
                user_id=uuid.UUID(marker.value),
                role="member",
                status="invited",
            )
        )
        session.commit()
    finally:
        session.close()

    response = client.get(f"{API_ROOT}/organizations/me/memberships", headers=master_key_header)

    assert response.status_code == 200, response.text
    assert [row["organization"]["id"] for row in response.json()["data"]] == [active_id]


def test_switching_scopes_every_later_read(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The pointer is what every scoped read resolves through, so they all follow it."""
    default_workspaces = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Research"}, headers=master_key_header).json()
    client.post(
        f"{API_ROOT}/workspaces",
        json={"name": "Only in the default organization"},
        headers=master_key_header,
    )

    response = client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": created["id"]},
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["organization"]["id"] == created["id"]
    assert _context(client, master_key_header)["organization"]["id"] == created["id"]
    # The workspace created a moment ago is in the organization left behind, so
    # it is gone from this list rather than filtered out of it.
    after = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()
    assert after["count"] == 1
    assert after["data"][0]["id"] != default_workspaces["data"][0]["id"]


def test_switching_back_returns_the_original_scope(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Switching is a pointer move, so nothing is lost by moving it twice."""
    original = _context(client, master_key_header)["organization"]["id"]
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Research"}, headers=master_key_header).json()
    client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": created["id"]},
        headers=master_key_header,
    )

    response = client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": original},
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["organization"]["id"] == original
    assert response.json()["organization"]["name"] == DEFAULT_ORGANIZATION_NAME


def test_switching_to_the_current_organization_is_allowed(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A switcher that re-sent the row it is already on is not an error."""
    current = _context(client, master_key_header)["organization"]["id"]

    response = client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": current},
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["organization"]["id"] == current


def test_switching_to_an_organization_the_caller_is_not_in_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """404 and not 403: an organization the caller may not reach must not be confirmable."""
    # Read first, for the reason the invited-membership test above gives.
    before = _context(client, master_key_header)["organization"]["id"]
    organization_id, _ = _other_tenant(db_session_factory)

    response = client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": str(organization_id)},
        headers=master_key_header,
    )

    assert response.status_code == 404
    assert _context(client, master_key_header)["organization"]["id"] == before


def test_switching_to_an_unknown_organization_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The same answer an organization that exists elsewhere gets, which is the point."""
    response = client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": str(uuid.uuid4())},
        headers=master_key_header,
    )

    assert response.status_code == 404


# =============================================================================
# Organization membership
# =============================================================================


def test_a_whitespace_only_organization_name_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """``min_length=1`` lets " " through validation, so the service has to refuse it.

    It previously stored the literal "Organization" instead, renaming the
    organization to something the caller never sent.
    """
    before = _context(client, master_key_header)["organization"]["name"]

    response = client.patch(f"{API_ROOT}/organizations/me", json={"name": "   "}, headers=master_key_header)

    assert response.status_code == 400
    assert _context(client, master_key_header)["organization"]["name"] == before


def test_the_roster_joins_identities(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )

    body = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()

    assert body["count"] == 2
    rows = {row["full_name"]: row for row in body["data"]}
    assert rows["Ada Lovelace"]["email"] == "ada@example.com"
    assert rows["Ada Lovelace"]["role"] == "member"
    # The operator identity is a label, not a sign-in address.
    assert rows["Operator"]["email"] is None


def test_adding_a_member_creates_a_claimable_identity(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """An address nobody holds yet becomes an identity carrying it.

    The platform would email an invitation here and answer "invited". This
    edition has neither an invitation to send nor a way to accept one, so it
    answers on the other arm of the same result union.
    """
    added = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": "Ada@Example.com", "role": "admin"},
        headers=master_key_header,
    )

    assert added.status_code == 201, added.text
    body = added.json()
    assert body["status"] == "active"
    assert body["email"] == "ada@example.com"
    assert body["role"] == "admin"
    assert body["invitation_id"] is None

    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    assert roster["count"] == 2
    assert {row["email"] for row in roster["data"]} == {None, "ada@example.com"}


def test_adding_an_existing_identity_reuses_it(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """An address that already has an identity joins as that identity."""
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    existing = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    # Remove them, so the address exists but the membership does not.
    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    member_id = next(row["organization_member_id"] for row in roster["data"] if row["full_name"] == "Ada Lovelace")
    client.delete(f"{API_ROOT}/organizations/me/members/{member_id}", headers=master_key_header)

    re_added = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": "ada@example.com", "role": "viewer"},
        headers=master_key_header,
    )

    assert re_added.status_code == 201, re_added.text
    body = re_added.json()
    assert body["user_id"] == str(existing)
    assert body["full_name"] == "Ada Lovelace"
    assert body["role"] == "viewer"
    # The suspended membership is revived rather than duplicated, so the history
    # attached to it survives.
    assert body["organization_member_id"] == member_id


def test_adding_an_active_member_twice_conflicts(client: TestClient, master_key_header: dict[str, str]) -> None:
    client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": "ada@example.com"},
        headers=master_key_header,
    )

    again = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": "ada@example.com"},
        headers=master_key_header,
    )

    assert again.status_code == 409


def test_workspace_assignments_are_applied_with_the_member(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """No acceptance step exists to park them until, so they are granted now."""
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    added = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={
            "email": "ada@example.com",
            "workspace_assignments": [{"workspace_id": workspace["id"], "role": "admin"}],
        },
        headers=master_key_header,
    )

    assert added.status_code == 201, added.text
    members = client.get(f"{API_ROOT}/workspaces/{workspace['id']}/members", headers=master_key_header).json()
    assigned = next(row for row in members["data"] if row["user_id"] == added.json()["user_id"])
    assert assigned["role"] == "admin"


def test_an_assignment_naming_another_organizations_workspace_invites_nobody(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The whole invitation fails, rather than silently dropping one grant."""
    _context(client, master_key_header)
    _, elsewhere = _other_tenant(db_session_factory)

    invited = _invite(
        client,
        master_key_header,
        email="ada@example.com",
        workspace_assignments=[{"workspace_id": str(elsewhere), "role": "member"}],
    )

    assert invited.status_code == 404
    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    assert roster["count"] == 1


def test_an_address_resolves_to_one_identity_however_it_is_cased(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The unique index is case-sensitive; a claim handle must not be.

    Rows written outside this service, such as the M4 re-parenting backfill, can
    carry any casing, and an exact-match lookup would answer "nobody holds this
    address" for one that is held and mint a second identity for it.
    """
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    existing = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="Ada@Example.com",
        status="suspended",
    )

    invited = _invite(client, master_key_header, email="ada@example.com")

    assert invited.status_code == 201, invited.text
    session = db_session_factory()
    try:
        held = session.query(User).filter(col(User.email).ilike("ada@example.com")).all()
        assert [row.id for row in held] == [existing]
    finally:
        session.close()


def test_a_workspace_assignment_revives_a_suspended_membership(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """Readmitting a removed member with a grant must not leave them listed but refused.

    A suspended workspace membership reads as membership and grants nothing, so
    skipping the row because it exists would hand back access that is not there.
    """
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    user_id = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()
    client.post(f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}", headers=master_key_header)
    session = db_session_factory()
    try:
        member = session.query(WorkspaceMember).filter(col(WorkspaceMember.user_id) == user_id).one()
        member.status = "suspended"
        session.commit()
    finally:
        session.close()
    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    member_id = next(row["organization_member_id"] for row in roster["data"] if row["email"] == "ada@example.com")
    client.delete(f"{API_ROOT}/organizations/me/members/{member_id}", headers=master_key_header)

    invited = _invite(
        client,
        master_key_header,
        email="ada@example.com",
        workspace_assignments=[{"workspace_id": workspace["id"], "role": "admin"}],
    )
    assert invited.status_code == 201, invited.text
    accepted = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": invited.json()["accept_link"].split("token=")[1]},
    )
    assert accepted.status_code == 200, accepted.text

    session = db_session_factory()
    try:
        member = session.query(WorkspaceMember).filter(col(WorkspaceMember.user_id) == user_id).one()
        assert (member.status, member.role) == ("active", "admin")
    finally:
        session.close()


def test_an_assignment_list_is_bounded(client: TestClient, master_key_header: dict[str, str]) -> None:
    """An unbounded list would be an unbounded write inside one transaction."""
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    response = _invite(
        client,
        master_key_header,
        email="ada@example.com",
        workspace_assignments=[
            {"workspace_id": workspace["id"], "role": "member"} for _ in range(MAX_WORKSPACE_ASSIGNMENTS + 1)
        ],
    )

    assert response.status_code == 422


@pytest.mark.parametrize("email", ["not-an-address", "ada@example", "ada @example.com", ""])
def test_an_address_that_could_not_be_a_handle_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    email: str,
) -> None:
    response = _invite(client, master_key_header, email=email)

    assert response.status_code == 400
    assert "not a valid email address" in response.json()["detail"]


def test_the_last_workspace_cannot_be_deleted(client: TestClient, master_key_header: dict[str, str]) -> None:
    """Every creation path provisions one, and nothing would provision a replacement."""
    only = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["data"][0]
    second = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    assert client.delete(f"{API_ROOT}/workspaces/{second['id']}", headers=master_key_header).status_code == 200
    refused = client.delete(f"{API_ROOT}/workspaces/{only['id']}", headers=master_key_header)

    assert refused.status_code == 400
    assert "at least one workspace" in refused.json()["detail"]
    assert client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["count"] == 1


def test_a_member_cannot_be_parked_in_a_status_by_patch(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: Callable[..., SeededMember],
) -> None:
    """``invited`` is a real stored status, but ``PATCH`` is not how it is produced.

    The invitation flow (``POST /me/member-invitations``) is the one producer,
    and accepting is the one exit; a ``PATCH`` that could set it directly would
    let an admin park a member in that state with no invitation behind it to
    accept, which is a state with no way to leave.
    """
    seeded = seed_member(email="ada@example.com")

    response = client.patch(
        f"{API_ROOT}/organizations/me/members/{seeded.organization_member_id}",
        json={"status": "invited"},
        headers=master_key_header,
    )

    assert response.status_code == 422


def test_a_null_role_or_status_leaves_the_membership_alone(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: Callable[..., SeededMember],
) -> None:
    """Both columns are NOT NULL, and the generated client types both as nullable.

    ``exclude_unset`` keeps an explicit null, so before it was filtered out a
    ``{"role": null}`` patch reached the column as an integrity error and
    answered 500 rather than leaving the field alone.
    """
    seeded = seed_member(email="ada@example.com", role="admin")

    response = client.patch(
        f"{API_ROOT}/organizations/me/members/{seeded.organization_member_id}",
        json={"role": None, "status": None},
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["role"] == "admin"
    assert response.json()["status"] == "active"


def test_a_members_role_can_be_changed(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    member_id = next(row["organization_member_id"] for row in roster["data"] if row["full_name"] == "Ada Lovelace")

    response = client.patch(
        f"{API_ROOT}/organizations/me/members/{member_id}",
        json={"role": "admin"},
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["role"] == "admin"


def test_removing_a_member_suspends_them_and_drops_them_from_the_roster(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    roster = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    member_id = next(row["organization_member_id"] for row in roster["data"] if row["full_name"] == "Ada Lovelace")

    removed = client.delete(f"{API_ROOT}/organizations/me/members/{member_id}", headers=master_key_header)

    assert removed.status_code == 200, removed.text
    after = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()
    assert [row["full_name"] for row in after["data"]] == ["Operator"]


def test_the_last_owner_cannot_be_demoted(client: TestClient, master_key_header: dict[str, str]) -> None:
    """An organization with no owner has nobody who can manage or delete it."""
    context = _context(client, master_key_header)

    response = client.patch(
        f"{API_ROOT}/organizations/me/members/{context['organization_member_id']}",
        json={"role": "member"},
        headers=master_key_header,
    )

    assert response.status_code == 400
    assert "at least one active owner" in response.json()["detail"]


def test_the_last_owner_cannot_be_removed(client: TestClient, master_key_header: dict[str, str]) -> None:
    context = _context(client, master_key_header)

    response = client.delete(
        f"{API_ROOT}/organizations/me/members/{context['organization_member_id']}",
        headers=master_key_header,
    )

    assert response.status_code == 400


def test_another_organizations_member_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The cross-tenant boundary on the member routes."""
    _context(client, master_key_header)
    other_organization, _ = _other_tenant(db_session_factory)
    stranger = _add_identity(
        db_session_factory,
        organization_id=other_organization,
        full_name="Stranger",
        email="stranger@example.com",
    )
    session = db_session_factory()
    try:
        their_membership = (
            session.query(OrganizationMember).filter(col(OrganizationMember.user_id) == stranger).one().id
        )
    finally:
        session.close()

    response = client.patch(
        f"{API_ROOT}/organizations/me/members/{their_membership}",
        json={"role": "admin"},
        headers=master_key_header,
    )

    assert response.status_code == 404


# =============================================================================
# Workspaces
# =============================================================================


def test_workspace_create_read_update_delete(client: TestClient, master_key_header: dict[str, str]) -> None:
    created = client.post(
        f"{API_ROOT}/workspaces",
        json={"name": "Research", "description": "Model evaluation"},
        headers=master_key_header,
    )
    assert created.status_code == 201, created.text
    workspace = created.json()
    assert workspace["name"] == "Research"
    assert workspace["description"] == "Model evaluation"

    fetched = client.get(f"{API_ROOT}/workspaces/{workspace['id']}", headers=master_key_header)
    assert fetched.status_code == 200
    assert fetched.json()["id"] == workspace["id"]

    renamed = client.patch(
        f"{API_ROOT}/workspaces/{workspace['id']}",
        json={"name": "Evaluation"},
        headers=master_key_header,
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "Evaluation"
    assert renamed.json()["description"] == "Model evaluation"

    deleted = client.delete(f"{API_ROOT}/workspaces/{workspace['id']}", headers=master_key_header)
    assert deleted.status_code == 200, deleted.text
    assert client.get(f"{API_ROOT}/workspaces/{workspace['id']}", headers=master_key_header).status_code == 404


def test_the_creator_becomes_the_workspaces_owner(client: TestClient, master_key_header: dict[str, str]) -> None:
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    members = client.get(f"{API_ROOT}/workspaces/{workspace['id']}/members", headers=master_key_header).json()

    assert members["count"] == 1
    assert members["data"][0]["role"] == "owner"


def test_duplicate_workspace_names_conflict(client: TestClient, master_key_header: dict[str, str]) -> None:
    client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header)

    response = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header)

    assert response.status_code == 409


def test_renaming_onto_an_existing_workspace_name_conflicts(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header)
    other = client.post(f"{API_ROOT}/workspaces", json={"name": "Evaluation"}, headers=master_key_header).json()

    response = client.patch(
        f"{API_ROOT}/workspaces/{other['id']}",
        json={"name": "Research"},
        headers=master_key_header,
    )

    assert response.status_code == 409


def test_a_workspace_name_is_required(client: TestClient, master_key_header: dict[str, str]) -> None:
    """``name`` is NOT NULL with no minimum length, and a table model skips validation.

    The generated client types the update's ``name`` as ``string | null``, so a
    form clearing the field sends an explicit null; before the service checked,
    that reached the column as an integrity error rather than a 400.
    """
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    blank_create = client.post(f"{API_ROOT}/workspaces", json={"name": "   "}, headers=master_key_header)
    null_update = client.patch(
        f"{API_ROOT}/workspaces/{workspace['id']}",
        json={"name": None},
        headers=master_key_header,
    )

    assert blank_create.status_code == 400
    assert null_update.status_code == 400
    assert (
        client.get(f"{API_ROOT}/workspaces/{workspace['id']}", headers=master_key_header).json()["name"] == "Research"
    )


def test_workspace_names_are_trimmed(client: TestClient, master_key_header: dict[str, str]) -> None:
    created = client.post(f"{API_ROOT}/workspaces", json={"name": "  Research  "}, headers=master_key_header)

    assert created.status_code == 201, created.text
    assert created.json()["name"] == "Research"


def test_an_unknown_workspace_is_not_found(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.get(f"{API_ROOT}/workspaces/{uuid.uuid4()}", headers=master_key_header)

    assert response.status_code == 404


def test_a_workspace_in_another_organization_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """Cross-tenant reads answer 404, not 403: existence itself is scoped."""
    _context(client, master_key_header)
    _, elsewhere = _other_tenant(db_session_factory)

    response = client.get(f"{API_ROOT}/workspaces/{elsewhere}", headers=master_key_header)

    assert response.status_code == 404


def test_workspaces_are_listed_per_organization(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    _context(client, master_key_header)
    _other_tenant(db_session_factory)

    body = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()

    assert [workspace["name"] for workspace in body["data"]] == [DEFAULT_WORKSPACE_NAME]


# =============================================================================
# Workspace membership
# =============================================================================


def test_adding_and_removing_a_workspace_member(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    user_id = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    added = client.post(
        f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}",
        params={"role": "admin"},
        headers=master_key_header,
    )
    assert added.status_code == 201, added.text
    assert added.json()["role"] == "admin"

    members = client.get(f"{API_ROOT}/workspaces/{workspace['id']}/members", headers=master_key_header).json()
    assert members["count"] == 2

    removed = client.delete(
        f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}",
        headers=master_key_header,
    )
    assert removed.status_code == 200, removed.text
    # Idempotent: removing a member who is already gone still succeeds.
    assert (
        client.delete(
            f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}",
            headers=master_key_header,
        ).status_code
        == 200
    )


def test_adding_the_same_member_twice_conflicts(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    user_id = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()
    client.post(f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}", headers=master_key_header)

    response = client.post(f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}", headers=master_key_header)

    assert response.status_code == 409


def test_a_workspace_is_not_a_back_door_into_the_organization(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Only an existing organization member can be added to a workspace."""
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    response = client.post(
        f"{API_ROOT}/workspaces/{workspace['id']}/members/{uuid.uuid4()}",
        headers=master_key_header,
    )

    assert response.status_code == 400


def test_a_suspended_organization_member_cannot_join_a_workspace(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    user_id = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
        status="suspended",
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    response = client.post(f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}", headers=master_key_header)

    assert response.status_code == 400


def test_a_workspace_members_role_can_be_changed(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    user_id = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()
    client.post(f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}", headers=master_key_header)

    response = client.patch(
        f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}",
        params={"role": "viewer"},
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["role"] == "viewer"


def test_changing_a_role_that_does_not_exist_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    user_id = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    response = client.patch(
        f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}",
        params={"role": "viewer"},
        headers=master_key_header,
    )

    assert response.status_code == 404


def test_an_unknown_role_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The allowed roles are published in the schema, so the framework refuses the rest.

    A ``Literal`` rather than a validator on a plain string, so the value set
    reaches the OpenAPI document and the generated client, instead of being
    discoverable only by being rejected. The service keeps its own guard for
    callers that do not arrive over HTTP.
    """
    organization_id = uuid.UUID(_context(client, master_key_header)["organization"]["id"])
    user_id = _add_identity(
        db_session_factory,
        organization_id=organization_id,
        full_name="Ada Lovelace",
        email="ada@example.com",
    )
    workspace = client.post(f"{API_ROOT}/workspaces", json={"name": "Research"}, headers=master_key_header).json()

    response = client.post(
        f"{API_ROOT}/workspaces/{workspace['id']}/members/{user_id}",
        params={"role": "superuser"},
        headers=master_key_header,
    )

    assert response.status_code == 422
