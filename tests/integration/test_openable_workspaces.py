"""Which workspaces the caller's organization context lists, and that each one listed opens.

An organization owner or admin is a member of every workspace of the organization,
by that role, whether or not they were added to it. Anyone else is a member of
only the workspaces they were added to.
"""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.models.tenancy import Organization, OrganizationMember, OrganizationMemberRole, Workspace, WorkspaceMember
from gateway.models.tenancy import User as TenancyUser
from gateway.services.tenancy import organization_service

SignIn = Callable[..., TenancyUser]


@pytest.fixture
def add_workspace(db_session: Session) -> Callable[..., uuid.UUID]:
    """Write a workspace, with the memberships named, straight into an organization."""

    def _add(
        organization_id: uuid.UUID, name: str, members: dict[uuid.UUID, str] | None = None, *, status: str = "active"
    ) -> uuid.UUID:
        workspace = Workspace(name=name, organization_id=organization_id)
        db_session.add(workspace)
        db_session.flush()
        for user_id, role in (members or {}).items():
            db_session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user_id, role=role, status=status))
        db_session.commit()
        return workspace.id

    return _add


def _context(client: TestClient) -> dict[str, Any]:
    response = client.get(f"{API_ROOT}/organizations/me")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _workspaces(context: dict[str, Any]) -> list[tuple[str, str, bool]]:
    return [(one["name"], one["role"], one["inherited"]) for one in context["workspaces"]]


def _memberships(context: dict[str, Any]) -> list[tuple[str, str]]:
    return [(one["name"], one["role"]) for one in context["workspace_memberships"]]


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_manager_added_to_no_workspace_is_an_admin_of_all_of_them(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID], role: OrganizationMemberRole
) -> None:
    identity = signed_in_member(email="manager@example.com", role=role)
    assert identity.active_organization_id is not None
    add_workspace(identity.active_organization_id, "apps")
    add_workspace(identity.active_organization_id, "Zeta")

    context = _context(client)

    assert _workspaces(context) == [
        ("apps", "admin", True),
        ("Default workspace", "admin", True),
        ("Zeta", "admin", True),
    ]
    assert context["workspace_memberships"] == []


@pytest.mark.parametrize(
    ("added_as", "acts_as"), [("viewer", "admin"), ("member", "admin"), ("admin", "admin"), ("owner", "owner")]
)
def test_a_manager_acts_as_an_admin_at_least(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID], added_as: str, acts_as: str
) -> None:
    identity = signed_in_member(email="manager@example.com", role="admin")
    add_workspace(identity.active_organization_id, "Mine", {identity.id: added_as})

    context = _context(client)

    assert _workspaces(context)[0] == ("Mine", acts_as, False)
    assert _memberships(context) == [("Mine", added_as)]


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_the_workspaces_a_manager_was_added_to_come_first(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID], role: OrganizationMemberRole
) -> None:
    identity = signed_in_member(email="manager@example.com", role=role)
    add_workspace(identity.active_organization_id, "Alpha")
    add_workspace(identity.active_organization_id, "Zeta", {identity.id: "viewer"})

    context = _context(client)

    assert _workspaces(context) == [
        ("Zeta", "admin", False),
        ("Alpha", "admin", True),
        ("Default workspace", "admin", True),
    ]
    assert _memberships(context) == [("Zeta", "viewer")]


def test_the_workspaces_the_caller_was_added_to_are_listed_oldest_first(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID]
) -> None:
    identity = signed_in_member(email="manager@example.com", role="owner")
    add_workspace(identity.active_organization_id, "Zeta", {identity.id: "member"})
    add_workspace(identity.active_organization_id, "Alpha", {identity.id: "member"})

    context = _context(client)

    assert _workspaces(context) == [
        ("Zeta", "admin", False),
        ("Alpha", "admin", False),
        ("Default workspace", "admin", True),
    ]
    assert _memberships(context) == [("Zeta", "member"), ("Alpha", "member")]


@pytest.mark.parametrize("role", ["member", "viewer"])
def test_anyone_else_is_listed_only_the_workspaces_they_are_in(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID], role: OrganizationMemberRole
) -> None:
    identity = signed_in_member(email="person@example.com", role=role)
    # A workspace role manages that workspace, and opens no other.
    add_workspace(identity.active_organization_id, "Mine", {identity.id: "owner"})
    add_workspace(identity.active_organization_id, "Not mine")

    context = _context(client)

    assert _workspaces(context) == [("Mine", "owner", False)]
    assert _memberships(context) == [("Mine", "owner")]


@pytest.mark.parametrize("role", ["member", "viewer"])
def test_anyone_else_in_no_workspace_is_listed_none(
    client: TestClient, signed_in_member: SignIn, role: OrganizationMemberRole
) -> None:
    signed_in_member(email="person@example.com", role=role)

    context = _context(client)

    assert context["workspaces"] == []
    assert context["workspace_memberships"] == []


@pytest.mark.parametrize(
    ("role", "expected"),
    [("admin", [("Default workspace", "admin", True), ("Left", "admin", True)]), ("member", [])],
)
def test_a_suspended_membership_is_not_one(
    client: TestClient,
    signed_in_member: SignIn,
    add_workspace: Callable[..., uuid.UUID],
    role: OrganizationMemberRole,
    expected: list[tuple[str, str, bool]],
) -> None:
    identity = signed_in_member(email="person@example.com", role=role)
    add_workspace(identity.active_organization_id, "Left", {identity.id: "admin"}, status="suspended")

    context = _context(client)

    assert _workspaces(context) == expected
    assert context["workspace_memberships"] == []


def test_another_organization_s_workspaces_are_never_workspaces(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID], db_session: Session
) -> None:
    """An owner here who is a member there is listed this organization's, then only their own there."""
    identity = signed_in_member(email="owner@example.com", role="owner")
    other = Organization(name="Other", slug="other")
    db_session.add(other)
    db_session.flush()
    db_session.add(OrganizationMember(organization_id=other.id, user_id=identity.id, role="member", status="active"))
    add_workspace(other.id, "Theirs")
    add_workspace(other.id, "Mine there", {identity.id: "member"})

    assert _workspaces(_context(client)) == [("Default workspace", "admin", True)]

    switched = client.post(f"{API_ROOT}/organizations/me/switch", json={"organization_id": str(other.id)})
    assert switched.status_code == 200, switched.text
    assert _workspaces(switched.json()) == [("Mine there", "member", False)]


def test_losing_the_organization_role_takes_the_workspaces_it_opened(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID], db_session: Session
) -> None:
    identity = signed_in_member(email="admin@example.com", role="admin")
    add_workspace(identity.active_organization_id, "Mine", {identity.id: "member"})
    assert _workspaces(_context(client)) == [("Mine", "admin", False), ("Default workspace", "admin", True)]

    membership = db_session.query(OrganizationMember).filter_by(user_id=identity.id).one()
    membership.role = "member"
    db_session.commit()

    assert _workspaces(_context(client)) == [("Mine", "member", False)]


def test_the_limit_drops_inherited_workspaces_first(
    client: TestClient,
    signed_in_member: SignIn,
    add_workspace: Callable[..., uuid.UUID],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = signed_in_member(email="admin@example.com", role="admin")
    add_workspace(identity.active_organization_id, "Alpha")
    add_workspace(identity.active_organization_id, "Zeta", {identity.id: "member"})
    monkeypatch.setattr(organization_service, "CALLER_WORKSPACE_LIMIT", 2)

    assert _workspaces(_context(client)) == [("Zeta", "admin", False), ("Alpha", "admin", True)]


def _statements_for_context(client: TestClient) -> int:
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        seen.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        _context(client)
    finally:
        event.remove(Engine, "before_cursor_execute", record)
    return len(seen)


def test_more_workspaces_cost_no_more_queries(
    client: TestClient, signed_in_member: SignIn, add_workspace: Callable[..., uuid.UUID]
) -> None:
    identity = signed_in_member(email="admin@example.com", role="admin")
    few = _statements_for_context(client)
    assert few > 0
    for index in range(20):
        add_workspace(identity.active_organization_id, f"Workspace {index}")

    assert _statements_for_context(client) == few


# What the dashboard reads with a workspace selected, by the query string or by the path.
_WORKSPACE_QUERY_READS = [
    "catalog/models",
    "models",
    "organizations/me/aliases",
    "organizations/me/automatic-fallbacks",
    "organizations/me/keys",
    "organizations/me/receipts",
    "organizations/me/routing-policies",
    "organizations/me/subagent-savings",
    "organizations/me/traces",
    "organizations/me/traces/count",
    "organizations/me/usage",
    "organizations/me/usage/count",
    "organizations/me/usage/summary",
    "overview",
    "playground/comparisons",
    "playground/conversations",
    "playground/favorite-models",
    "playground/tools",
]
_WORKSPACE_PATH_READS = [
    "",
    "/activation",
    "/code-execution-policy",
    "/hosted-providers",
    "/mcp-connections",
    "/mcp-server-requests",
    "/mcp-server-requests/mine",
    "/mcp-servers",
    "/member-budget-policies",
    "/members",
    "/provider-keys",
    "/provider-policy",
    "/web-search",
    "/web-search-keys",
]


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_manager_reads_everything_in_a_workspace_they_were_not_added_to(
    client: TestClient, signed_in_member: SignIn, role: OrganizationMemberRole
) -> None:
    signed_in_member(email="manager@example.com", role=role)
    workspace_id = _context(client)["workspaces"][0]["workspace_id"]

    paths = [f"{path}?workspace_id={workspace_id}" for path in _WORKSPACE_QUERY_READS]
    paths += [f"workspaces/{workspace_id}{path}" for path in _WORKSPACE_PATH_READS]
    refused = {
        path: response.text for path in paths if (response := client.get(f"{API_ROOT}/{path}")).status_code != 200
    }

    assert refused == {}


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_manager_creates_their_own_key_in_a_workspace_they_were_not_added_to(
    client: TestClient, signed_in_member: SignIn, role: OrganizationMemberRole
) -> None:
    identity = signed_in_member(email="manager@example.com", role=role)
    workspace_id = _context(client)["workspaces"][0]["workspace_id"]

    created = client.post(f"{API_ROOT}/organizations/me/keys", json={"key_name": "Mine", "workspace_id": workspace_id})

    assert created.status_code == 200, created.text
    keys = client.get(f"{API_ROOT}/organizations/me/keys", params={"workspace_id": workspace_id}).json()
    assert [(key["key_name"], key["user_id"]) for key in keys] == [("Mine", str(identity.id))]
    # The key does not add them to the workspace.
    assert _context(client)["workspace_memberships"] == []
