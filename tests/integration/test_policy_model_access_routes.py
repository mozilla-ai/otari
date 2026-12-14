"""Who may read and change a routing policy's model access, and in which workspace.

The tenant surface follows the rest of ``/organizations/me/routing-policies``: a
member who sees the workspace reads, an owner or admin writes, another tenant's
workspace is not found, and a workspace must be named. The operator sibling
under ``/routing/policies`` takes the organization's default workspace when none
is named and is closed to a tenant.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.models.routing import PolicyModelAccessGrant, PolicyModelAccessRule, RoutingPolicy
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token

_TENANT = f"{API_ROOT}/organizations/me/routing-policies"
_OPERATOR = f"{API_ROOT}/routing/policies"
_RESERVED = "openai:gpt-4o-mini"
_FALLBACK = "openai:gpt-4o"
_SPEC: dict[str, Any] = {"select": [{"default": _RESERVED}], "on_failure": [_FALLBACK]}


@dataclass
class _World:
    workspaces: dict[str, uuid.UUID] = field(default_factory=dict)
    sessions: dict[str, str] = field(default_factory=dict)


def _identity(
    session: Session,
    *,
    email: str,
    organization_id: uuid.UUID,
    role: str = "member",
    workspace_ids: tuple[uuid.UUID, ...] = (),
) -> str:
    user = User(email=email, full_name=email.split("@")[0].title(), active_organization_id=organization_id)
    session.add(user)
    session.commit()
    session.refresh(user)
    session.add(OrganizationMember(organization_id=organization_id, user_id=user.id, role=role, status="active"))
    for workspace_id in workspace_ids:
        session.add(WorkspaceMember(workspace_id=workspace_id, user_id=user.id, role="member", status="active"))
    token = f"otari-sess-{email}"
    session.add(
        DashboardSession(
            token_hash=hash_session_token(token),
            user_id=user.id,
            created_at=datetime.now(UTC),
            expires_at=datetime.now(UTC) + timedelta(hours=12),
        )
    )
    session.commit()
    return token


@pytest.fixture
def world(client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]) -> _World:
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK
    session = db_session_factory()
    try:
        alpha = Organization(name="Alpha", slug="alpha")
        beta = Organization(name="Beta", slug="beta")
        session.add_all([alpha, beta])
        session.commit()
        alpha_one = Workspace(name="Alpha one", organization_id=alpha.id)
        beta_one = Workspace(name="Beta one", organization_id=beta.id)
        session.add_all([alpha_one, beta_one])
        session.commit()
        for workspace in (alpha_one, beta_one):
            session.add(RoutingPolicy(name="build", spec=_SPEC, workspace_id=workspace.id))
        session.commit()
        built = _World(workspaces={"alpha_one": alpha_one.id, "beta_one": beta_one.id})
        built.sessions = {
            "alpha_admin": _identity(session, email="admin@alpha.test", organization_id=alpha.id, role="admin"),
            "alpha_member": _identity(
                session, email="member@alpha.test", organization_id=alpha.id, workspace_ids=(alpha_one.id,)
            ),
            "beta_owner": _identity(session, email="owner@beta.test", organization_id=beta.id, role="owner"),
        }
        return built
    finally:
        session.close()


def _as(client: TestClient, world: _World, who: str, method: str, path: str, body: Any = None) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        return client.request(method, path, json=body)
    finally:
        client.cookies.clear()


def _access(path: str, workspace_id: uuid.UUID | None) -> str:
    return f"{path}/build/model-access" + (f"?workspace_id={workspace_id}" if workspace_id else "")


def _reserve(*selectors: str) -> dict[str, Any]:
    return {"models": [{"selector": selector, "access": "policy_only"} for selector in selectors]}


def test_an_admin_reserves_a_candidate_and_a_member_reads_it(client: TestClient, world: _World) -> None:
    path = _access(_TENANT, world.workspaces["alpha_one"])

    before = _as(client, world, "alpha_member", "GET", path)
    written = _as(client, world, "alpha_admin", "PUT", path, _reserve(_RESERVED))
    after = _as(client, world, "alpha_member", "GET", path)

    assert before.status_code == status.HTTP_200_OK, before.text
    assert before.json() == {
        "models": [
            {
                "selector": _RESERVED,
                "access": "direct",
                "allowed_policies": [],
                "canonical_selector": _RESERVED,
                "inherited_from": None,
            },
            {
                "selector": _FALLBACK,
                "access": "direct",
                "allowed_policies": [],
                "canonical_selector": _FALLBACK,
                "inherited_from": None,
            },
        ]
    }
    assert written.status_code == status.HTTP_200_OK, written.text
    expected = {
        "models": [
            {
                "selector": _RESERVED,
                "access": "policy_only",
                "allowed_policies": ["build"],
                "canonical_selector": _RESERVED,
                "inherited_from": None,
            },
            {
                "selector": _FALLBACK,
                "access": "direct",
                "allowed_policies": [],
                "canonical_selector": _FALLBACK,
                "inherited_from": None,
            },
        ]
    }
    assert written.json() == expected
    assert after.json() == expected


def test_a_member_cannot_change_model_access(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    response = _as(
        client, world, "alpha_member", "PUT", _access(_TENANT, world.workspaces["alpha_one"]), _reserve(_RESERVED)
    )

    assert response.status_code == status.HTTP_403_FORBIDDEN
    session = db_session_factory()
    try:
        assert session.execute(select(PolicyModelAccessRule)).first() is None
    finally:
        session.close()


def test_another_tenants_workspace_is_not_found(client: TestClient, world: _World) -> None:
    alpha = _access(_TENANT, world.workspaces["alpha_one"])

    read = _as(client, world, "beta_owner", "GET", alpha)
    write = _as(client, world, "beta_owner", "PUT", alpha, _reserve(_RESERVED))
    own = _as(client, world, "beta_owner", "GET", _access(_TENANT, world.workspaces["beta_one"]))

    assert read.status_code == status.HTTP_404_NOT_FOUND
    assert write.status_code == status.HTTP_404_NOT_FOUND
    assert own.status_code == status.HTTP_200_OK
    assert all(model["access"] == "direct" for model in own.json()["models"])


def test_a_workspace_must_be_named(client: TestClient, world: _World) -> None:
    path = _access(_TENANT, None)

    assert _as(client, world, "alpha_admin", "GET", path).status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert (
        _as(client, world, "alpha_admin", "PUT", path, _reserve(_RESERVED)).status_code
        == status.HTTP_422_UNPROCESSABLE_CONTENT
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (_reserve("anthropic:claude-3-5-haiku-latest"), status.HTTP_400_BAD_REQUEST),
        (_reserve(_RESERVED, _RESERVED), status.HTTP_400_BAD_REQUEST),
        ({"models": [{"selector": _RESERVED, "access": "hidden"}]}, status.HTTP_422_UNPROCESSABLE_CONTENT),
        ({"models": [], "extra": True}, status.HTTP_422_UNPROCESSABLE_CONTENT),
    ],
)
def test_a_wrong_write_changes_nothing(client: TestClient, world: _World, body: Any, expected: int) -> None:
    path = _access(_TENANT, world.workspaces["alpha_one"])

    response = _as(client, world, "alpha_admin", "PUT", path, body)

    assert response.status_code == expected, response.text
    assert all(model["access"] == "direct" for model in _as(client, world, "alpha_admin", "GET", path).json()["models"])


def test_an_unknown_policy_is_not_found(client: TestClient, world: _World) -> None:
    path = f"{_TENANT}/missing/model-access?workspace_id={world.workspaces['alpha_one']}"

    assert _as(client, world, "alpha_admin", "GET", path).status_code == status.HTTP_404_NOT_FOUND
    assert _as(client, world, "alpha_admin", "PUT", path, _reserve(_RESERVED)).status_code == 404


def test_the_operator_sibling_writes_the_default_workspace(
    client: TestClient,
    world: _World,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    created = client.post(_OPERATOR, json={"name": "build", "spec": _SPEC}, headers=master_key_header)
    assert created.status_code == status.HTTP_200_OK, created.text
    path = _access(_OPERATOR, None)

    written = client.put(path, json=_reserve(_RESERVED), headers=master_key_header)
    read = client.get(path, headers=master_key_header)
    released = client.put(
        path, json={"models": [{"selector": _RESERVED, "access": "direct"}]}, headers=master_key_header
    )

    assert written.status_code == status.HTTP_200_OK, written.text
    assert read.json()["models"][0] == {
        "selector": _RESERVED,
        "access": "policy_only",
        "allowed_policies": ["build"],
        "canonical_selector": _RESERVED,
        "inherited_from": None,
    }
    assert released.json()["models"][0]["access"] == "direct"
    session = db_session_factory()
    try:
        assert session.execute(select(PolicyModelAccessGrant)).first() is None
        # Alpha's reservation is untouched by the default workspace's.
        assert session.execute(select(PolicyModelAccessRule)).first() is None
    finally:
        session.close()


def test_the_operator_sibling_refuses_a_tenant(client: TestClient, world: _World) -> None:
    path = _access(_OPERATOR, world.workspaces["alpha_one"])

    assert _as(client, world, "alpha_admin", "GET", path).status_code == status.HTTP_403_FORBIDDEN
    assert _as(client, world, "alpha_admin", "PUT", path, _reserve(_RESERVED)).status_code == 403
