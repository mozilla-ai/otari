"""The member-scoped key surface touches the caller's own keys and no more.

``/api/v1/keys`` is deployment-wide and operator-only (otari-ai#1880), which left a
hosted organization member with no way to mint a key (mozilla-ai/otari-ai#1941).
``/api/v1/organizations/me/keys`` is the tenant's half of it, and the whole of its
correctness is that ownership and workspace scope are decided by the caller's
identity and memberships rather than by anything the request carries. So the
suite is written against a world holding two organizations, two members sharing
a workspace, and keys owned by each, and the assertions name the rows that must
be absent or refused rather than counting the ones that came back.

The control group at the bottom matters as much as the rest: the deployment-wide
router must still refuse a plain member, and a member-minted key must never be
budget-exempt. A change that made the rest pass by loosening either would have
reopened otari-ai#1880 or opened a budget bypass.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session
from sqlmodel import col

from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.auth.models import hash_key
from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.models.api_keys import SERVICE_KEY_OWNER_ID_PREFIX, APIKey, DisabledReason
from gateway.models.provider_keys import OrgProviderKey
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace, WorkspaceMember
from gateway.models.users import User as BillingUser
from gateway.services.api_keys import DEFAULT_ORGANIZATION_MAX_END_USERS
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.tenancy import OrganizationService
from gateway.types.key_scope import KeyScopeSet

from .conftest import MODEL_NAME

_PREFIX = f"{API_ROOT}/organizations/me/keys"


@dataclass
class _World:
    """Two organizations, their workspaces, and one session cookie per identity."""

    alpha: uuid.UUID
    beta: uuid.UUID
    workspaces: dict[str, uuid.UUID] = field(default_factory=dict)
    sessions: dict[str, str] = field(default_factory=dict)
    users: dict[str, uuid.UUID] = field(default_factory=dict)


def _identity(
    session: Session,
    *,
    email: str,
    organization_id: uuid.UUID,
    role: str = "member",
    workspace_ids: tuple[uuid.UUID, ...] = (),
    workspace_role: str = "member",
    membership: bool = True,
    is_superuser: bool = False,
) -> tuple[uuid.UUID, str]:
    """Create an identity with a live dashboard session, and return its cookie."""
    user = User(
        email=email,
        full_name=email.split("@")[0].title(),
        active_organization_id=organization_id,
        is_superuser=is_superuser,
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    if membership:
        session.add(
            OrganizationMember(
                organization_id=organization_id,
                user_id=user.id,
                role=role,
                status="active",
            )
        )
    for workspace_id in workspace_ids:
        session.add(
            WorkspaceMember(
                workspace_id=workspace_id,
                user_id=user.id,
                role=workspace_role,
                status="active",
            )
        )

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
    return user.id, token


@pytest.fixture
def world(client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]) -> _World:
    """Two tenants and the identities that act in them."""
    # One master-key call provisions the tenancy root, so the organizations built
    # below sit beside a real default rather than replacing it.
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == status.HTTP_200_OK

    session = db_session_factory()
    try:
        alpha = Organization(name="Alpha", slug="alpha")
        beta = Organization(name="Beta", slug="beta")
        session.add_all([alpha, beta])
        session.commit()
        session.refresh(alpha)
        session.refresh(beta)

        # Alpha one is created first, so with no workspace named "Default" it is
        # what ``organization_default_workspace_id`` resolves, which the
        # omitted-workspace tests below lean on.
        alpha_one = Workspace(name="Alpha one", organization_id=alpha.id)
        session.add(alpha_one)
        session.commit()
        alpha_two = Workspace(name="Alpha two", organization_id=alpha.id)
        beta_one = Workspace(name="Beta one", organization_id=beta.id)
        session.add_all([alpha_two, beta_one])
        session.commit()
        for workspace in (alpha_one, alpha_two, beta_one):
            session.refresh(workspace)

        built = _World(alpha=alpha.id, beta=beta.id)
        built.workspaces = {"alpha_one": alpha_one.id, "alpha_two": alpha_two.id, "beta_one": beta_one.id}
        people = {
            "alpha_owner": _identity(session, email="owner@alpha.test", organization_id=alpha.id, role="owner"),
            # Belongs to one of alpha's two workspaces, which is the case the
            # surface exists for.
            "alpha_member": _identity(
                session,
                email="member@alpha.test",
                organization_id=alpha.id,
                workspace_ids=(alpha_one.id,),
            ),
            # A second member of the same workspace, so "may see the workspace"
            # and "owns the key" can be told apart.
            "alpha_colleague": _identity(
                session,
                email="colleague@alpha.test",
                organization_id=alpha.id,
                workspace_ids=(alpha_one.id,),
            ),
            # Read-only in the organization and in alpha one.
            "alpha_viewer": _identity(
                session,
                email="viewer@alpha.test",
                organization_id=alpha.id,
                role="viewer",
                workspace_ids=(alpha_one.id,),
                workspace_role="viewer",
            ),
            # A member of the organization made a viewer of alpha one: the
            # workspace role is the one that decides.
            "alpha_workspace_viewer": _identity(
                session,
                email="workspace-viewer@alpha.test",
                organization_id=alpha.id,
                workspace_ids=(alpha_one.id,),
                workspace_role="viewer",
            ),
            # The other way round, and what an invitation used to produce: a
            # viewer of the organization given member in alpha one.
            "alpha_viewer_promoted": _identity(
                session,
                email="promoted@alpha.test",
                organization_id=alpha.id,
                role="viewer",
                workspace_ids=(alpha_one.id,),
            ),
            # In the organization, in none of its workspaces.
            "alpha_newcomer": _identity(session, email="new@alpha.test", organization_id=alpha.id),
            "beta_owner": _identity(session, email="owner@beta.test", organization_id=beta.id, role="owner"),
            # The deployment operator, acting inside alpha. `/api/v1/users` is
            # organization-scoped, and a header master key resolves the bootstrap
            # operator and so acts in the *default* organization, which alpha is
            # not; revoking alpha's identity is therefore this session's to do.
            "alpha_operator": _identity(
                session,
                email="operator@alpha.test",
                organization_id=alpha.id,
                role="owner",
                is_superuser=True,
            ),
            # Points at alpha, belongs to nothing: the stale-pointer shape.
            "impostor": _identity(
                session,
                email="impostor@nowhere.test",
                organization_id=alpha.id,
                membership=False,
            ),
        }
        built.users = {name: user_id for name, (user_id, _) in people.items()}
        built.sessions = {name: token for name, (_, token) in people.items()}
        return built
    finally:
        session.close()


def _request(
    client: TestClient,
    world: _World,
    who: str,
    method: str,
    path: str,
    json: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions[who])
    try:
        response = client.request(method, path, json=json)
        is_json = response.headers.get("content-type", "").startswith("application/json")
        body = response.json() if is_json and response.content else None
        return response.status_code, body
    finally:
        client.cookies.clear()


def _create(
    client: TestClient,
    world: _World,
    who: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    return _request(client, world, who, "POST", _PREFIX, json=body or {"key_name": f"{who}-key"})


# =============================================================================
# Creating: ownership derived, workspace membership enforced
# =============================================================================


def test_a_member_creates_a_key_in_a_workspace_they_belong_to(client: TestClient, world: _World) -> None:
    code, body = _create(
        client,
        world,
        "alpha_member",
        {"key_name": "mine", "workspace_id": str(world.workspaces["alpha_one"])},
    )
    assert code == status.HTTP_200_OK, body
    assert body["key"].strip()
    # Ownership is derived: the key bills to the caller's own attribution row.
    assert body["user_id"] == str(world.users["alpha_member"])
    # And is always budget-enforced; there is no field to say otherwise.
    assert body["exclude_from_budget"] is False

    # ``CreateKeyResponse`` carries no workspace, so where the key landed is
    # read back off the list.
    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    row = next(row for row in listed if row["id"] == body["id"])
    assert row["workspace_id"] == str(world.workspaces["alpha_one"])


def test_a_member_cannot_mint_into_a_sibling_workspace_they_do_not_belong_to(client: TestClient, world: _World) -> None:
    """Alpha two is their organization's, so scoping to the organization alone would pass everything but this."""
    code, body = _create(
        client,
        world,
        "alpha_member",
        {"key_name": "sneaky", "workspace_id": str(world.workspaces["alpha_two"])},
    )
    assert code == status.HTTP_404_NOT_FOUND, body


def test_a_member_cannot_mint_into_another_organizations_workspace(client: TestClient, world: _World) -> None:
    code, body = _create(
        client,
        world,
        "alpha_member",
        {"key_name": "cross-tenant", "workspace_id": str(world.workspaces["beta_one"])},
    )
    assert code == status.HTTP_404_NOT_FOUND, body


def test_an_owner_may_mint_into_any_workspace_of_their_organization(client: TestClient, world: _World) -> None:
    """The management arm of the visibility rule, same as every other tenant-scoped surface."""
    code, body = _create(
        client,
        world,
        "alpha_owner",
        {"key_name": "owner-key", "workspace_id": str(world.workspaces["alpha_two"])},
    )
    assert code == status.HTTP_200_OK, body
    assert body["user_id"] == str(world.users["alpha_owner"])


def test_an_omitted_workspace_means_the_default_one_the_caller_belongs_to(client: TestClient, world: _World) -> None:
    code, body = _create(client, world, "alpha_member", {"key_name": "defaulted"})
    assert code == status.HTTP_200_OK, body

    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    row = next(row for row in listed if row["id"] == body["id"])
    assert row["workspace_id"] == str(world.workspaces["alpha_one"])


def test_an_omitted_workspace_refuses_a_caller_outside_the_default_one(client: TestClient, world: _World) -> None:
    """A member of no workspace gets told what to do, not a 404 about a parameter they did not send."""
    code, body = _create(client, world, "alpha_newcomer", {"key_name": "nowhere"})
    assert code == status.HTTP_409_CONFLICT, body
    assert "workspace" in body["detail"]


def test_a_revoked_spend_identity_cannot_mint_its_way_back(client: TestClient, world: _World) -> None:
    """``DELETE /api/v1/users`` is the operator's revocation, and this surface must not undo it.

    Deletion deactivates every key the identity holds. Creating a personal key must not restore
    the identity and allow a fresh key to spend.
    """
    owner_id = str(world.users["alpha_member"])
    workspace = str(world.workspaces["alpha_one"])
    code, first = _create(client, world, "alpha_member", {"key_name": "before", "workspace_id": workspace})
    assert code == status.HTTP_200_OK, first

    revoke_code, revoked = _request(client, world, "alpha_operator", "DELETE", f"{API_ROOT}/users/{owner_id}")
    assert revoke_code == status.HTTP_204_NO_CONTENT, revoked

    code, body = _create(client, world, "alpha_member", {"key_name": "after", "workspace_id": workspace})
    assert code == status.HTTP_409_CONFLICT, body

    # The revocation still stands afterwards, which is what the operator surface
    # refusing the same owner reports. Asked as the operator inside alpha, and
    # the detail is asserted, because that router is organization-scoped now: a
    # master key would answer the same 404 for being in the wrong organization,
    # which would pass this without saying anything about the revocation.
    code, body = _request(
        client,
        world,
        "alpha_operator",
        "POST",
        f"{API_ROOT}/keys",
        json={"key_name": "operator", "user_id": owner_id, "workspace_id": workspace},
    )
    assert code == status.HTTP_404_NOT_FOUND, body
    assert "has been deleted" in body["detail"]


@pytest.mark.parametrize("who", ["alpha_viewer", "alpha_workspace_viewer", "alpha_viewer_promoted"])
def test_a_viewer_cannot_mint_a_key(client: TestClient, world: _World, who: str) -> None:
    """Viewer is read-only, held in the organization, the workspace or both: the more restrictive role wins."""
    for body in ({"key_name": "named", "workspace_id": str(world.workspaces["alpha_one"])}, {"key_name": "default"}):
        code, refused = _create(client, world, who, body)
        assert code == status.HTTP_403_FORBIDDEN, refused

    code, listed = _request(client, world, who, "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert listed == []


def test_a_viewer_outside_the_default_workspace_hears_403_not_409(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """Told to name a workspace, a viewer would only be refused again there."""
    session = db_session_factory()
    try:
        _identity(session, email="outsider@alpha.test", organization_id=world.alpha, role="viewer")
    finally:
        session.close()
    world.sessions["alpha_outsider_viewer"] = "otari-sess-outsider@alpha.test"

    code, body = _create(client, world, "alpha_outsider_viewer", {"key_name": "default"})
    assert code == status.HTTP_403_FORBIDDEN, body
    # A member in the same position still gets the advice.
    code, body = _create(client, world, "alpha_newcomer", {"key_name": "default"})
    assert code == status.HTTP_409_CONFLICT, body


def test_removing_a_member_from_a_workspace_switches_their_keys_there_off(client: TestClient, world: _World) -> None:
    """The removed member keeps nothing that still spends, and may only take the key further away."""
    workspace = str(world.workspaces["alpha_one"])
    code, mine = _create(client, world, "alpha_member", {"key_name": "mine", "workspace_id": workspace})
    assert code == status.HTTP_200_OK, mine
    code, theirs = _create(client, world, "alpha_colleague", {"key_name": "theirs", "workspace_id": workspace})
    assert code == status.HTTP_200_OK, theirs

    code, body = _request(
        client,
        world,
        "alpha_owner",
        "DELETE",
        f"{API_ROOT}/workspaces/{workspace}/members/{world.users['alpha_member']}",
    )
    assert code == status.HTTP_200_OK, body

    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert next(row for row in listed if row["id"] == mine["id"])["is_active"] is False
    # A colleague who stays keeps their key.
    code, listed = _request(client, world, "alpha_colleague", "GET", _PREFIX)
    assert next(row for row in listed if row["id"] == theirs["id"])["is_active"] is True

    for method, path, body in (
        ("PATCH", f"{_PREFIX}/{mine['id']}", {"is_active": True}),
        ("PATCH", f"{_PREFIX}/{mine['id']}", {"key_name": "renamed"}),
        ("POST", f"{_PREFIX}/{mine['id']}/rotate", None),
    ):
        code, refused = _request(client, world, "alpha_member", method, path, json=body)
        assert code == status.HTTP_403_FORBIDDEN, (method, body, refused)

    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{mine['id']}", json={"is_active": False})
    assert code == status.HTTP_200_OK, body
    code, _ = _request(client, world, "alpha_member", "DELETE", f"{_PREFIX}/{mine['id']}")
    assert code == status.HTTP_204_NO_CONTENT


def test_a_viewer_lists_but_cannot_change_a_key_issued_to_them(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The operator issues a viewer's key and the viewer may read it, but not edit, rotate or revoke it."""
    raw = DefaultApiKeyFormatAdapter(None).mint()
    key_id = str(uuid.uuid4())
    owner_id = str(world.users["alpha_viewer"])
    session = db_session_factory()
    try:
        session.add(BillingUser(user_id=owner_id, alias="Viewer"))
        session.commit()
        session.add(
            APIKey(
                id=key_id,
                workspace_id=world.workspaces["alpha_one"],
                key_hash=hash_key(raw),
                key_prefix=DefaultApiKeyFormatAdapter(None).fingerprint(raw),
                key_name="issued",
                user_id=owner_id,
            )
        )
        session.commit()
    finally:
        session.close()

    code, listed = _request(client, world, "alpha_viewer", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert key_id in {row["id"] for row in listed}

    for method, path, body in (
        ("PATCH", f"{_PREFIX}/{key_id}", {"key_name": "renamed"}),
        ("PATCH", f"{_PREFIX}/{key_id}", {"is_active": False}),
        ("POST", f"{_PREFIX}/{key_id}/rotate", None),
        ("DELETE", f"{_PREFIX}/{key_id}", None),
    ):
        code, refused = _request(client, world, "alpha_viewer", method, path, json=body)
        assert code == status.HTTP_403_FORBIDDEN, (method, path, refused)

    # Somebody else's key still answers 404, not 403: the role check runs on the
    # caller's own key only, so it reveals nothing about other ids.
    code, _ = _request(client, world, "alpha_workspace_viewer", "DELETE", f"{_PREFIX}/{key_id}")
    assert code == status.HTTP_404_NOT_FOUND

    code, listed = _request(client, world, "alpha_viewer", "GET", _PREFIX)
    row = next(row for row in listed if row["id"] == key_id)
    assert row["key_name"] == "issued"
    assert row["is_active"] is True


def test_a_stale_organization_pointer_grants_nothing(client: TestClient, world: _World) -> None:
    """``active_organization_id`` without a live membership refuses, as everywhere on this surface."""
    code, body = _create(client, world, "impostor", {"key_name": "stolen"})
    assert code in {status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND}, body


def test_a_member_key_cannot_exceed_their_own_model_default(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The narrow-only allowed_models rule binds against the caller's own user row."""
    session = db_session_factory()
    try:
        session.add(BillingUser(user_id=str(world.users["alpha_member"]), allowed_models=["openai:gpt-4o"]))
        session.commit()
    finally:
        session.close()

    code, body = _create(
        client,
        world,
        "alpha_member",
        {"key_name": "too-wide", "allowed_models": ["openai:*"]},
    )
    assert code == status.HTTP_400_BAD_REQUEST, body

    code, body = _create(
        client,
        world,
        "alpha_member",
        {"key_name": "narrow-enough", "allowed_models": ["openai:gpt-4o"]},
    )
    assert code == status.HTTP_200_OK, body


def test_a_catalog_id_on_a_member_key_stands_for_the_offerings_they_may_use(
    client: TestClient,
    world: _World,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """A member held to groq picks a model groq and together both serve, on create and on edit (otari#3069)."""
    for selector in ("groq:openai/gpt-oss-20b", "together:openai/gpt-oss-20b"):
        seeded = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": selector, "input_price_per_million": 1.0, "output_price_per_million": 2.0},
            headers=master_key_header,
        )
        assert seeded.status_code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, seeded.text
    refreshed = client.post(f"{API_ROOT}/catalog/selectors/refresh", headers=master_key_header)
    assert refreshed.status_code == status.HTTP_200_OK, refreshed.text
    session = db_session_factory()
    try:
        session.add(BillingUser(user_id=str(world.users["alpha_member"]), allowed_models=["groq:*"]))
        session.add(BillingUser(user_id=str(world.users["alpha_colleague"]), allowed_models=["anthropic:*"]))
        session.commit()
    finally:
        session.close()

    code, created = _create(
        client, world, "alpha_member", {"key_name": "picked", "allowed_models": ["openai/gpt-oss-20b"]}
    )
    assert code == status.HTTP_200_OK, created
    assert created["allowed_models"] == ["groq:openai/gpt-oss-20b"]

    code, plain = _create(client, world, "alpha_member", {"key_name": "edited"})
    assert code == status.HTTP_200_OK, plain
    code, edited = _request(
        client,
        world,
        "alpha_member",
        "PATCH",
        f"{_PREFIX}/{plain['id']}",
        json={"allowed_models": ["openai/gpt-oss-20b"]},
    )
    assert code == status.HTTP_200_OK, edited
    assert edited["allowed_models"] == ["groq:openai/gpt-oss-20b"]

    # A member who may use none of the offerings is still refused.
    code, refused = _create(
        client, world, "alpha_colleague", {"key_name": "too-wide", "allowed_models": ["openai/gpt-oss-20b"]}
    )
    assert code == status.HTTP_400_BAD_REQUEST, refused
    assert "exceeds its user's default" in refused["detail"]


def test_a_member_key_may_name_their_organizations_key_by_its_slug(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """On create and on edit; another organization's slug is refused."""
    session = db_session_factory()
    try:
        session.add(
            OrgProviderKey(
                organization_id=world.alpha,
                provider="openai",
                name="OpenAI proxy",
                slug="alpha-openai",
                api_base="https://api.openai.com/v1",
            )
        )
        session.commit()
    finally:
        session.close()

    code, created = _create(
        client, world, "alpha_member", {"key_name": "slugged", "allowed_models": ["alpha-openai:gpt-4o"]}
    )
    assert code == status.HTTP_200_OK, created
    assert created["allowed_models"] == ["alpha-openai:gpt-4o"]

    code, edited = _request(
        client,
        world,
        "alpha_member",
        "PATCH",
        f"{_PREFIX}/{created['id']}",
        json={"allowed_models": ["alpha-openai:*"]},
    )
    assert code == status.HTTP_200_OK, edited
    assert edited["allowed_models"] == ["alpha-openai:*"]

    code, refused = _create(
        client, world, "beta_owner", {"key_name": "foreign", "allowed_models": ["alpha-openai:gpt-4o"]}
    )
    assert code == status.HTTP_400_BAD_REQUEST, refused


def test_a_member_key_cannot_exceed_their_own_tool_default(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The narrow-only rule binds allowed_tools against the caller's own user row too, on create and update."""
    session = db_session_factory()
    try:
        session.add(BillingUser(user_id=str(world.users["alpha_member"]), allowed_tools=[]))
        session.commit()
    finally:
        session.close()

    code, body = _create(client, world, "alpha_member", {"key_name": "every-tool", "allowed_tools": ["*"]})
    assert code == status.HTTP_400_BAD_REQUEST, body
    assert "allowed_tools exceeds" in body["detail"]

    code, created = _create(client, world, "alpha_member", {"key_name": "no-tool", "allowed_tools": []})
    assert code == status.HTTP_200_OK, created
    assert created["allowed_tools"] == []
    code, body = _request(
        client, world, "alpha_member", "PATCH", f"{_PREFIX}/{created['id']}", json={"allowed_tools": ["*"]}
    )
    assert code == status.HTTP_400_BAD_REQUEST, body


# =============================================================================
# Listing: own keys, and nobody else's
# =============================================================================


def test_a_member_lists_their_own_keys_and_not_a_colleagues(client: TestClient, world: _World) -> None:
    """Both share Alpha one, so a workspace-scoped list would leak the colleague's key."""
    code, mine = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK
    code, theirs = _create(client, world, "alpha_colleague", {"key_name": "theirs"})
    assert code == status.HTTP_200_OK

    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK, listed
    ids = {row["id"] for row in listed}
    assert mine["id"] in ids
    assert theirs["id"] not in ids


def test_an_operator_minted_key_outside_the_organization_stays_invisible(
    client: TestClient, world: _World, master_key_header: dict[str, str]
) -> None:
    """A key billed to the member but minted elsewhere is still out of scope.

    The operator acts in the deployment's default organization, so an ownership
    assignment alone does not reach alpha: the mint lands in that organization's
    default workspace, and the organization predicate keeps it off this list even
    though the owner predicate would admit it.
    """
    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    before = {row["id"] for row in listed}

    response = client.post(
        f"{API_ROOT}/keys",
        headers=master_key_header,
        json={"key_name": "handed-over", "user_id": str(world.users["alpha_member"])},
    )
    assert response.status_code == status.HTTP_200_OK, response.text
    handed = response.json()

    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    after = {row["id"] for row in listed}
    assert after == before
    assert handed["id"] not in after


def test_a_key_the_member_owns_but_did_not_mint_is_theirs_to_manage(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """Ownership is the billing row, however the key got there.

    The handed-over case the docstrings promise, which no request can set up:
    ``POST /api/v1/keys`` names an owner but mints into the *operator's* organization,
    so the row is written directly into alpha instead. What is asserted is the
    owner predicate on its own, and that it carries the whole lifecycle rather
    than the list alone.
    """
    raw = DefaultApiKeyFormatAdapter(None).mint()
    key_id = str(uuid.uuid4())
    owner_id = str(world.users["alpha_member"])
    session = db_session_factory()
    try:
        # The attribution row a membership would already have minted; the key's
        # foreign key needs it before the row it hangs off can exist.
        session.add(BillingUser(user_id=owner_id, alias="Member"))
        session.commit()
        session.add(
            APIKey(
                id=key_id,
                workspace_id=world.workspaces["alpha_one"],
                key_hash=hash_key(raw),
                key_prefix=DefaultApiKeyFormatAdapter(None).fingerprint(raw),
                key_name="handed-over",
                user_id=owner_id,
            )
        )
        session.commit()
    finally:
        session.close()

    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert key_id in {row["id"] for row in listed}

    # And nobody else's, on the same row: the colleague shares the workspace.
    code, listed = _request(client, world, "alpha_colleague", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert key_id not in {row["id"] for row in listed}

    code, _ = _request(client, world, "alpha_colleague", "DELETE", f"{_PREFIX}/{key_id}")
    assert code == status.HTTP_404_NOT_FOUND
    code, _ = _request(client, world, "alpha_member", "DELETE", f"{_PREFIX}/{key_id}")
    assert code == status.HTTP_204_NO_CONTENT


def test_the_workspace_filter_narrows_and_never_widens(client: TestClient, world: _World) -> None:
    code, created = _create(
        client,
        world,
        "alpha_member",
        {"key_name": "filtered", "workspace_id": str(world.workspaces["alpha_one"])},
    )
    assert code == status.HTTP_200_OK

    code, listed = _request(
        client, world, "alpha_member", "GET", f"{_PREFIX}?workspace_id={world.workspaces['alpha_one']}"
    )
    assert code == status.HTTP_200_OK
    assert created["id"] in {row["id"] for row in listed}

    # A workspace in another organization lists nothing rather than refusing,
    # matching the operator surface's filter semantics.
    code, listed = _request(
        client, world, "alpha_member", "GET", f"{_PREFIX}?workspace_id={world.workspaces['beta_one']}"
    )
    assert code == status.HTTP_200_OK
    assert listed == []


# =============================================================================
# Acting on a key: the owner predicate on every load
# =============================================================================


def test_a_member_updates_rotates_and_revokes_their_own_key(client: TestClient, world: _World) -> None:
    code, created = _create(client, world, "alpha_member", {"key_name": "lifecycle"})
    assert code == status.HTTP_200_OK
    assert created["key_prefix"] == created["key"][:10]
    assert created["key_suffix"] == created["key"][-4:]

    code, updated = _request(
        client, world, "alpha_member", "PATCH", f"{_PREFIX}/{created['id']}", json={"key_name": "renamed"}
    )
    assert code == status.HTTP_200_OK, updated
    assert updated["key_name"] == "renamed"

    code, rotated = _request(client, world, "alpha_member", "POST", f"{_PREFIX}/{created['id']}/rotate")
    assert code == status.HTTP_200_OK, rotated
    assert rotated["id"] == created["id"]
    assert rotated["key"] != created["key"]
    # The member-facing rotate re-fingerprints too, the same guard the operator's
    # rotate carries: the displayed halves must name the secret that now works.
    assert rotated["key_prefix"] == rotated["key"][:10]
    assert rotated["key_suffix"] == rotated["key"][-4:]

    code, _ = _request(client, world, "alpha_member", "DELETE", f"{_PREFIX}/{created['id']}")
    assert code == status.HTTP_204_NO_CONTENT

    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert created["id"] not in {row["id"] for row in listed}


def test_a_member_rotation_clears_a_use_recorded_after_it_read_the_key(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
) -> None:
    code, created = _create(client, world, "alpha_member", {"key_name": "racing"})
    assert code == status.HTTP_200_OK, created
    session = db_session_factory()
    try:

        def use_the_old_secret_then_hash(raw: str) -> str:
            session.execute(update(APIKey).where(APIKey.id == created["id"]).values(last_used_at=datetime.now(UTC)))
            session.commit()
            return hash_key(raw)

        with patch("gateway.api.routes.organization_keys.hash_key", use_the_old_secret_then_hash):
            code, rotated = _request(client, world, "alpha_member", "POST", f"{_PREFIX}/{created['id']}/rotate")

        assert code == status.HTTP_200_OK, rotated
        session.expire_all()
        row = session.get(APIKey, created["id"])
        assert row is not None
        assert row.last_used_at is None
    finally:
        session.close()


def test_an_update_with_null_clears_the_name_and_the_expiry(client: TestClient, world: _World) -> None:
    """Absent means unchanged and null means clear, the tri-state the dashboard's edit form sends."""
    code, created = _create(
        client,
        world,
        "alpha_member",
        {"key_name": "named", "expires_at": "2030-01-01T00:00:00+00:00"},
    )
    assert code == status.HTTP_200_OK

    # A body that names neither field changes neither.
    code, updated = _request(
        client, world, "alpha_member", "PATCH", f"{_PREFIX}/{created['id']}", json={"is_active": True}
    )
    assert code == status.HTTP_200_OK, updated
    assert updated["key_name"] == "named"
    assert updated["expires_at"] is not None

    code, updated = _request(
        client,
        world,
        "alpha_member",
        "PATCH",
        f"{_PREFIX}/{created['id']}",
        json={"key_name": None, "expires_at": None},
    )
    assert code == status.HTTP_200_OK, updated
    assert updated["key_name"] is None
    assert updated["expires_at"] is None


@pytest.mark.parametrize(
    ("method", "suffix"),
    [("PATCH", ""), ("POST", "/rotate"), ("DELETE", "")],
)
def test_a_colleagues_key_answers_the_404_a_missing_one_does(
    client: TestClient, world: _World, method: str, suffix: str
) -> None:
    """Same workspace, different owner: the id must be indistinguishable from one that does not exist."""
    code, theirs = _create(client, world, "alpha_colleague", {"key_name": "not-yours"})
    assert code == status.HTTP_200_OK

    json = {"key_name": "hijacked"} if method == "PATCH" else None
    code, body = _request(client, world, "alpha_member", method, f"{_PREFIX}/{theirs['id']}{suffix}", json=json)
    assert code == status.HTTP_404_NOT_FOUND, body


def test_an_update_cannot_exempt_the_key_from_budget(client: TestClient, world: _World) -> None:
    """The member body has no such field, so sending one is refused and changes nothing."""
    code, created = _create(client, world, "alpha_member", {"key_name": "enforced"})
    assert code == status.HTTP_200_OK
    assert created["exclude_from_budget"] is False

    code, updated = _request(
        client,
        world,
        "alpha_member",
        "PATCH",
        f"{_PREFIX}/{created['id']}",
        json={"exclude_from_budget": True},
    )
    assert code == status.HTTP_422_UNPROCESSABLE_CONTENT, updated
    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert [key["exclude_from_budget"] for key in listed if key["id"] == created["id"]] == [False]


def test_a_member_cannot_grant_the_deployment_metrics_scope(client: TestClient, world: _World) -> None:
    """``/metrics`` counts every tenant's traffic, so only an operator may hand out a key that reads it."""
    code, body = _create(client, world, "alpha_owner", {"key_name": "scraper", "scopes": ["metrics:read"]})
    assert code == status.HTTP_400_BAD_REQUEST, body
    assert "metrics:read" in body["detail"]

    code, created = _create(client, world, "alpha_owner", {"key_name": "plain"})
    assert code == status.HTTP_200_OK
    code, body = _request(
        client,
        world,
        "alpha_owner",
        "PATCH",
        f"{_PREFIX}/{created['id']}",
        json={"scopes": ["inference:run", "metrics:read"]},
    )
    assert code == status.HTTP_400_BAD_REQUEST, body
    code, listed = _request(client, world, "alpha_owner", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    held = [key["scopes"] for key in listed if key["id"] == created["id"]]
    assert len(held) == 1
    assert "metrics:read" not in held[0]


def test_a_member_keeps_the_metrics_scope_an_operator_granted(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The edit form sends every scope back, so keeping one an operator granted is not granting it."""
    key_id = _issue_directly(db_session_factory, world, "alpha_member", self_service=False)
    session = db_session_factory()
    try:
        row = session.get(APIKey, key_id)
        assert row is not None
        row.scopes = KeyScopeSet.read(["inference:run", "metrics:read"])
        session.commit()
    finally:
        session.close()

    code, body = _request(
        client,
        world,
        "alpha_member",
        "PATCH",
        f"{_PREFIX}/{key_id}",
        json={"key_name": "renamed", "scopes": ["inference:run", "metrics:read"]},
    )
    assert code == status.HTTP_200_OK, body
    assert body["scopes"] == ["inference:run", "metrics:read"]


@pytest.mark.parametrize("field", [{"user_id": "somebody-else"}, {"exclude_from_budget": True}])
def test_a_create_cannot_name_an_owner_or_exempt_itself(
    client: TestClient, world: _World, field: dict[str, Any]
) -> None:
    """The escalation fields of the operator body are refused here, not silently dropped."""
    code, body = _create(client, world, "alpha_member", {"key_name": "escalation", **field})
    assert code == status.HTTP_422_UNPROCESSABLE_CONTENT, body
    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert [key for key in listed if key["key_name"] == "escalation"] == []


# =============================================================================
# The control group: what must not have moved
# =============================================================================


def test_the_deployment_wide_router_still_refuses_a_member(client: TestClient, world: _World) -> None:
    """The gate otari-ai#1880 added stays; this surface is a sibling, not a loosening."""
    code, body = _request(client, world, "alpha_member", "GET", f"{API_ROOT}/keys")
    assert code == status.HTTP_403_FORBIDDEN, body
    code, body = _request(client, world, "alpha_member", "POST", f"{API_ROOT}/keys", json={"key_name": "nope"})
    assert code == status.HTTP_403_FORBIDDEN, body


def test_a_member_minted_key_authenticates_on_the_data_plane(client: TestClient, world: _World) -> None:
    """The key is a real credential, not a dashboard artifact.

    An unknown model on it earns the model resolver's own 400, which only a
    request that authenticated can reach; a rejected credential would have
    stopped at 401.
    """
    code, created = _create(client, world, "alpha_member", {"key_name": "live"})
    assert code == status.HTTP_200_OK

    response = client.post(
        f"{API_ROOT}/chat/completions",
        headers={"Authorization": f"Bearer {created['key']}"},
        json={"model": "does-not-exist:nope", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert "Unknown or unsupported model" in response.json()["detail"]


# =============================================================================
# Provenance: who issued a key decides what a role change does to it
# =============================================================================


def _key_row(db_session_factory: Callable[[], Session], key_id: str) -> APIKey:
    session = db_session_factory()
    try:
        row = session.get(APIKey, key_id)
        assert row is not None
        session.expunge(row)
        return row
    finally:
        session.close()


def _issue_directly(
    db_session_factory: Callable[[], Session], world: _World, who: str, *, self_service: bool | None
) -> str:
    """A key in alpha one billed to ``who``, of the given origin, as no request can set one up."""
    raw = DefaultApiKeyFormatAdapter(None).mint()
    key_id = str(uuid.uuid4())
    owner_id = str(world.users[who])
    session = db_session_factory()
    try:
        if session.get(BillingUser, owner_id) is None:
            session.add(BillingUser(user_id=owner_id, alias=who))
            session.commit()
        session.add(
            APIKey(
                id=key_id,
                workspace_id=world.workspaces["alpha_one"],
                key_hash=hash_key(raw),
                key_prefix=DefaultApiKeyFormatAdapter(None).fingerprint(raw),
                user_id=owner_id,
                self_service=self_service,
            )
        )
        session.commit()
    finally:
        session.close()
    return key_id


def _organization_member_id(db_session_factory: Callable[[], Session], world: _World, who: str) -> uuid.UUID:
    session = db_session_factory()
    try:
        membership = (
            session.query(OrganizationMember)
            .filter(
                col(OrganizationMember.organization_id) == world.alpha,
                col(OrganizationMember.user_id) == world.users[who],
            )
            .one()
        )
        return membership.id
    finally:
        session.close()


def test_a_member_made_a_workspace_viewer_loses_only_the_keys_they_minted(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """An operator's key and one of unrecorded origin stay on; promoting them back lets them switch theirs on."""
    workspace = str(world.workspaces["alpha_one"])
    code, minted = _create(client, world, "alpha_member", {"key_name": "mine", "workspace_id": workspace})
    assert code == status.HTTP_200_OK, minted
    issued = _issue_directly(db_session_factory, world, "alpha_member", self_service=False)
    legacy = _issue_directly(db_session_factory, world, "alpha_member", self_service=None)

    member_path = f"{API_ROOT}/workspaces/{workspace}/members/{world.users['alpha_member']}"
    code, body = _request(client, world, "alpha_owner", "PATCH", f"{member_path}?role=viewer")
    assert code == status.HTTP_200_OK, body

    assert _key_row(db_session_factory, minted["id"]).is_active is False
    assert _key_row(db_session_factory, minted["id"]).disabled_reason is None
    assert _key_row(db_session_factory, issued).is_active is True
    assert _key_row(db_session_factory, legacy).is_active is True

    code, body = _request(client, world, "alpha_owner", "PATCH", f"{member_path}?role=member")
    assert code == status.HTTP_200_OK, body
    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"is_active": True})
    assert code == status.HTTP_200_OK, body
    assert body["is_active"] is True


def test_an_organization_viewer_loses_the_keys_they_minted_in_every_workspace(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    code, minted = _create(
        client, world, "alpha_member", {"key_name": "mine", "workspace_id": str(world.workspaces["alpha_one"])}
    )
    assert code == status.HTTP_200_OK, minted
    issued = _issue_directly(db_session_factory, world, "alpha_member", self_service=False)

    member_id = _organization_member_id(db_session_factory, world, "alpha_member")
    code, body = _request(
        client,
        world,
        "alpha_owner",
        "PATCH",
        f"{API_ROOT}/organizations/me/members/{member_id}",
        json={"role": "viewer"},
    )
    assert code == status.HTTP_200_OK, body

    assert _key_row(db_session_factory, minted["id"]).is_active is False
    assert _key_row(db_session_factory, issued).is_active is True


def test_removing_someone_from_the_organization_switches_off_every_key_billed_to_them_there(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    code, minted = _create(
        client, world, "alpha_member", {"key_name": "mine", "workspace_id": str(world.workspaces["alpha_one"])}
    )
    assert code == status.HTTP_200_OK, minted
    issued = _issue_directly(db_session_factory, world, "alpha_member", self_service=False)
    code, theirs = _create(client, world, "alpha_colleague", {"key_name": "theirs"})
    assert code == status.HTTP_200_OK, theirs
    # One they had already switched off themselves is locked as well.
    code, off = _create(client, world, "alpha_member", {"key_name": "off"})
    assert code == status.HTTP_200_OK, off
    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{off['id']}", json={"is_active": False})
    assert code == status.HTTP_200_OK, body

    member_id = _organization_member_id(db_session_factory, world, "alpha_member")
    code, body = _request(client, world, "alpha_owner", "DELETE", f"{API_ROOT}/organizations/me/members/{member_id}")
    assert code in {status.HTTP_200_OK, status.HTTP_204_NO_CONTENT}, body

    for key_id in (minted["id"], issued, off["id"]):
        row = _key_row(db_session_factory, key_id)
        assert row.is_active is False
        assert row.disabled_reason is DisabledReason.OPERATOR
    assert _key_row(db_session_factory, theirs["id"]).is_active is True


def test_removing_someone_records_who_switched_each_of_their_keys_off(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    code, minted = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, minted
    member_id = _organization_member_id(db_session_factory, world, "alpha_member")

    code, body = _request(client, world, "alpha_owner", "DELETE", f"{API_ROOT}/organizations/me/members/{member_id}")
    assert code in {status.HTTP_200_OK, status.HTTP_204_NO_CONTENT}, body

    code, page = _request(
        client, world, "alpha_owner", "GET", f"{API_ROOT}/organizations/me/audit-events?resource_id={minted['id']}"
    )
    assert code == status.HTTP_200_OK, page
    switched_off = next(event for event in page["data"] if "is_active" in event["changes"])
    assert switched_off["changes"]["is_active"] == {"old": True, "new": False}
    assert switched_off["changes"]["disabled_reason"] == {"old": None, "new": DisabledReason.OPERATOR.value}
    assert switched_off["actor"]["kind"] == "session"
    assert switched_off["actor"]["user_id"] == str(world.users["alpha_owner"])
    assert switched_off["organization_id"] == str(world.alpha)


def test_a_key_an_operator_switched_off_stays_off_for_its_owner(client: TestClient, world: _World) -> None:
    code, minted = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, minted

    code, body = _request(
        client, world, "alpha_operator", "PATCH", f"{API_ROOT}/keys/{minted['id']}", json={"is_active": False}
    )
    assert code == status.HTTP_200_OK, body
    assert body["disabled_reason"] == DisabledReason.OPERATOR

    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"is_active": True})
    assert code == status.HTTP_403_FORBIDDEN, body
    # A refusal changes nothing else sent with it.
    code, body = _request(
        client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"is_active": True, "key_name": "y"}
    )
    assert code == status.HTTP_403_FORBIDDEN, body
    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert next(row for row in listed if row["id"] == minted["id"])["key_name"] == "mine"
    # Their other edits, and keeping it off, are still theirs.
    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"key_name": "x"})
    assert code == status.HTTP_200_OK, body

    code, body = _request(
        client, world, "alpha_operator", "PATCH", f"{API_ROOT}/keys/{minted['id']}", json={"is_active": True}
    )
    assert code == status.HTTP_200_OK, body
    assert body["disabled_reason"] is None
    code, body = _request(
        client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"is_active": False}
    )
    assert code == status.HTTP_200_OK, body
    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"is_active": True})
    assert code == status.HTTP_200_OK, body


def _revoke(db_session_factory: Callable[[], Session], key_id: str) -> None:
    """Revoke the key directly, as no request revokes one yet."""
    session = db_session_factory()
    try:
        row = session.get(APIKey, key_id)
        assert row is not None
        row.is_active = False
        row.disabled_reason = DisabledReason.REVOKED
        session.commit()
    finally:
        session.close()


def test_a_revoked_key_refuses_an_operator_too(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """No caller enables a revoked key, and a disable is refused too, which would weaken the reason."""
    code, minted = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, minted
    _revoke(db_session_factory, minted["id"])
    path = f"{API_ROOT}/keys/{minted['id']}"

    code, body = _request(client, world, "alpha_operator", "PATCH", path, json={"is_active": True})
    assert code == status.HTTP_403_FORBIDDEN, body
    assert "operator" not in body["detail"]
    assert "cannot be enabled again" in body["detail"]

    code, body = _request(client, world, "alpha_operator", "PATCH", path, json={"is_active": False})
    assert code == status.HTTP_403_FORBIDDEN, body

    # A refusal changes nothing else sent with it, and leaves the reason as it was.
    code, body = _request(client, world, "alpha_operator", "PATCH", path, json={"is_active": True, "key_name": "y"})
    assert code == status.HTTP_403_FORBIDDEN, body
    row = _key_row(db_session_factory, minted["id"])
    assert (row.is_active, row.disabled_reason, row.key_name) == (False, DisabledReason.REVOKED, "mine")


def test_a_revoked_key_refuses_its_owner_without_naming_an_operator(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The owner is refused either way, and the detail says who can clear the reason rather than who set it."""
    code, mine = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, mine
    code, held = _create(client, world, "alpha_member", {"key_name": "held"})
    assert code == status.HTTP_200_OK, held
    _revoke(db_session_factory, mine["id"])
    code, body = _request(
        client, world, "alpha_operator", "PATCH", f"{API_ROOT}/keys/{held['id']}", json={"is_active": False}
    )
    assert code == status.HTTP_200_OK, body

    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{mine['id']}", json={"is_active": True})
    assert code == status.HTTP_403_FORBIDDEN, body
    assert "operator" not in body["detail"]
    assert "cannot be enabled again" in body["detail"]

    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{held['id']}", json={"is_active": True})
    assert code == status.HTTP_403_FORBIDDEN, body
    assert "operator" in body["detail"]
    assert "cannot be enabled again" not in body["detail"]

    assert _key_row(db_session_factory, mine["id"]).disabled_reason is DisabledReason.REVOKED


def test_losing_the_organization_does_not_weaken_a_revocation(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The bulk disable records its reason on a key with none, and keeps a reason it cannot clear."""
    code, revoked = _create(client, world, "alpha_member", {"key_name": "revoked"})
    assert code == status.HTTP_200_OK, revoked
    code, plain = _create(client, world, "alpha_member", {"key_name": "plain"})
    assert code == status.HTTP_200_OK, plain
    _revoke(db_session_factory, revoked["id"])

    member_id = _organization_member_id(db_session_factory, world, "alpha_member")
    code, body = _request(client, world, "alpha_owner", "DELETE", f"{API_ROOT}/organizations/me/members/{member_id}")
    assert code in {status.HTTP_200_OK, status.HTTP_204_NO_CONTENT}, body

    kept = _key_row(db_session_factory, revoked["id"])
    assert (kept.is_active, kept.disabled_reason) == (False, DisabledReason.REVOKED)
    switched_off = _key_row(db_session_factory, plain["id"])
    assert (switched_off.is_active, switched_off.disabled_reason) == (False, DisabledReason.OPERATOR)


def _operator_edit_after_the_load(
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
    key_id: str,
    edit: Callable[[APIKey], None],
) -> list[int]:
    """Commit an operator's ``edit`` to the key between the member PATCH's load and its locked re-read."""
    hold = OrganizationService.hold_workspace_write_access
    calls = [0]

    async def edit_after_the_load(self: OrganizationService, **kwargs: Any) -> None:
        await hold(self, **kwargs)
        calls[0] += 1
        if calls[0] == 1:
            session = db_session_factory()
            try:
                row = session.get(APIKey, key_id)
                assert row is not None
                edit(row)
                session.commit()
            finally:
                session.close()

    monkeypatch.setattr(OrganizationService, "hold_workspace_write_access", edit_after_the_load)
    return calls


def test_an_operator_switch_off_landing_mid_update_is_not_overwritten(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The owner's update re-reads the key it decides on, so a switch-off committed after the load still refuses."""
    code, minted = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, minted

    def switch_off(row: APIKey) -> None:
        row.is_active = False
        row.disabled_reason = DisabledReason.OPERATOR

    calls = _operator_edit_after_the_load(monkeypatch, db_session_factory, minted["id"], switch_off)
    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"is_active": True})

    assert calls == [1]
    assert code == status.HTTP_403_FORBIDDEN, body
    row = _key_row(db_session_factory, minted["id"])
    assert (row.is_active, row.disabled_reason) == (False, DisabledReason.OPERATOR)


def test_an_operator_narrowing_landing_mid_update_survives_an_unrelated_edit(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An update that sends no access list leaves the stored ones as they are by then, not as they were loaded."""
    code, minted = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, minted

    def narrow(row: APIKey) -> None:
        row.allowed_models = ["openai:gpt-4o-mini"]
        row.allowed_tools = []

    calls = _operator_edit_after_the_load(monkeypatch, db_session_factory, minted["id"], narrow)
    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{minted['id']}", json={"key_name": "x"})

    assert calls == [1]
    assert code == status.HTTP_200_OK, body
    row = _key_row(db_session_factory, minted["id"])
    assert (row.key_name, row.allowed_models, row.allowed_tools) == ("x", ["openai:gpt-4o-mini"], [])


def test_an_operator_revoking_the_metrics_scope_mid_update_is_not_undone(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member's edit sending back a scope an operator revoked after the load does not restore it."""
    key_id = _issue_directly(db_session_factory, world, "alpha_member", self_service=False)
    session = db_session_factory()
    try:
        row = session.get(APIKey, key_id)
        assert row is not None
        row.scopes = KeyScopeSet.read(["inference:run", "metrics:read"])
        session.commit()
    finally:
        session.close()

    def revoke(row: APIKey) -> None:
        row.scopes = KeyScopeSet.read(["inference:run"])

    calls = _operator_edit_after_the_load(monkeypatch, db_session_factory, key_id, revoke)
    code, body = _request(
        client,
        world,
        "alpha_member",
        "PATCH",
        f"{_PREFIX}/{key_id}",
        json={"scopes": ["inference:run", "metrics:read"]},
    )

    assert calls == [1]
    assert code == status.HTTP_400_BAD_REQUEST, body
    assert list(_key_row(db_session_factory, key_id).scopes) == ["inference:run"]


def test_a_member_minted_key_records_its_origin(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    code, minted = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, minted
    assert _key_row(db_session_factory, minted["id"]).self_service is True


# =============================================================================
# Service keys: the organization's, not the member's
# =============================================================================
# A service key lets an organization's app bill each of its own customers to a
# budget of the organization's. These pin who may make one (an owner or admin),
# which budgets it may use (its own organization's), that its end users are
# reachable from no other key, and that every owner or admin manages it.


_BUDGETS = f"{API_ROOT}/organizations/me/budgets"


def _org_budget(client: TestClient, world: _World, who: str = "alpha_owner", *, request_limit: int = 1) -> str:
    code, body = _request(
        client,
        world,
        who,
        "POST",
        _BUDGETS,
        json={"name": f"per customer {request_limit}", "request_limit": request_limit, "budget_duration_sec": 86400},
    )
    assert code == status.HTTP_201_CREATED, body
    return str(body["budget_id"])


def _service_key(client: TestClient, world: _World, budget_id: str, who: str = "alpha_owner", **extra: Any) -> Any:
    code, body = _create(
        client,
        world,
        who,
        {"key_name": "app", "is_service_key": True, "end_user_budget_id": budget_id, **extra},
    )
    assert code == status.HTTP_200_OK, body
    return body


async def _mock_acompletion(**_kwargs: Any) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-x",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _chat(client: TestClient, key: str, user: str) -> Any:
    body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "user": user}
    with patch("gateway.api.routes.chat.acompletion", side_effect=_mock_acompletion):
        return client.post(f"{API_ROOT}/chat/completions", json=body, headers={API_KEY_HEADER: f"Bearer {key}"})


def test_an_owner_creates_a_service_key_with_an_owner_and_a_cap_of_its_own(client: TestClient, world: _World) -> None:
    budget_id = _org_budget(client, world)

    key = _service_key(client, world, budget_id)

    assert key["is_service_key"] is True
    assert key["is_organization_service_key"] is True
    assert key["end_user_budget_id"] == budget_id
    assert key["max_end_users"] == DEFAULT_ORGANIZATION_MAX_END_USERS
    assert key["user_id"].startswith(SERVICE_KEY_OWNER_ID_PREFIX)
    assert key["user_id"] != str(world.users["alpha_owner"])


def test_a_member_cannot_create_a_service_key(client: TestClient, world: _World) -> None:
    budget_id = _org_budget(client, world)

    code, body = _create(
        client, world, "alpha_member", {"key_name": "app", "is_service_key": True, "end_user_budget_id": budget_id}
    )

    assert code == status.HTTP_403_FORBIDDEN, body


def test_a_budget_outside_the_organization_is_refused(
    client: TestClient, world: _World, master_key_header: dict[str, str]
) -> None:
    """The deployment's budget and another tenant's answer the 404 an unknown id does."""
    deployment = client.post(f"{API_ROOT}/budgets", json={"request_limit": 1}, headers=master_key_header).json()
    theirs = _org_budget(client, world, "beta_owner")

    for budget_id in (deployment["budget_id"], theirs, "no-such-budget"):
        code, body = _create(
            client, world, "alpha_owner", {"key_name": "app", "is_service_key": True, "end_user_budget_id": budget_id}
        )
        assert code == status.HTTP_404_NOT_FOUND, (budget_id, body)


def test_end_user_settings_on_a_plain_key_are_refused(client: TestClient, world: _World) -> None:
    code, body = _create(client, world, "alpha_owner", {"key_name": "plain", "max_end_users": 5})

    assert code == status.HTTP_400_BAD_REQUEST, body


def test_every_owner_or_admin_manages_it_and_a_member_does_not_see_it(client: TestClient, world: _World) -> None:
    key = _service_key(client, world, _org_budget(client, world))

    code, listed = _request(client, world, "alpha_operator", "GET", _PREFIX)
    assert code == status.HTTP_200_OK
    assert key["id"] in [row["id"] for row in listed]
    code, updated = _request(client, world, "alpha_operator", "PATCH", f"{_PREFIX}/{key['id']}", {"max_end_users": 3})
    assert code == status.HTTP_200_OK, updated
    assert updated["max_end_users"] == 3

    code, listed = _request(client, world, "alpha_member", "GET", _PREFIX)
    assert key["id"] not in [row["id"] for row in listed]
    code, body = _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{key['id']}", {"key_name": "mine"})
    assert code == status.HTTP_404_NOT_FOUND, body
    code, body = _request(client, world, "beta_owner", "POST", f"{_PREFIX}/{key['id']}/rotate")
    assert code == status.HTTP_404_NOT_FOUND, body


def test_whether_a_key_is_a_service_key_is_fixed(client: TestClient, world: _World) -> None:
    key = _service_key(client, world, _org_budget(client, world))
    code, plain = _create(client, world, "alpha_owner", {"key_name": "plain"})
    assert code == status.HTTP_200_OK

    code, body = _request(client, world, "alpha_owner", "PATCH", f"{_PREFIX}/{key['id']}", {"is_service_key": False})
    assert code == status.HTTP_400_BAD_REQUEST, body
    code, body = _request(client, world, "alpha_owner", "PATCH", f"{_PREFIX}/{plain['id']}", {"is_service_key": True})
    assert code == status.HTTP_400_BAD_REQUEST, body
    code, body = _request(client, world, "alpha_owner", "PATCH", f"{_PREFIX}/{key['id']}", {"max_end_users": None})
    assert code == status.HTTP_400_BAD_REQUEST, body


def test_an_operator_cannot_change_what_a_members_or_organizations_key_is(
    client: TestClient, world: _World, master_key_header: dict[str, str]
) -> None:
    """A member's key stays plain, and an organization's service key stays one, on the operator route too."""
    code, mine = _create(client, world, "alpha_operator", {"key_name": "mine"})
    assert code == status.HTTP_200_OK
    service = _service_key(client, world, _org_budget(client, world))

    for key, flag in ((mine, True), (service, False)):
        code, body = _request(
            client, world, "alpha_operator", "PATCH", f"{API_ROOT}/keys/{key['id']}", {"is_service_key": flag}
        )
        assert code == status.HTTP_400_BAD_REQUEST, (key["key_name"], body)


def test_an_operator_cannot_uncap_an_organizations_service_key(client: TestClient, world: _World) -> None:
    service = _service_key(client, world, _org_budget(client, world))

    code, body = _request(
        client, world, "alpha_operator", "PATCH", f"{API_ROOT}/keys/{service['id']}", {"max_end_users": None}
    )
    assert code == status.HTTP_400_BAD_REQUEST, body
    code, body = _request(
        client, world, "alpha_operator", "PATCH", f"{API_ROOT}/keys/{service['id']}", {"max_end_users": 7}
    )
    assert code == status.HTTP_200_OK, body
    assert body["max_end_users"] == 7


def test_its_end_users_go_on_the_organizations_budget(
    client: TestClient, world: _World, master_key_header: dict[str, str], db_session: Session
) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": MODEL_NAME, "input_price_per_million": 1.0, "output_price_per_million": 1.0},
        headers=master_key_header,
    )
    budget_id = _org_budget(client, world, request_limit=1)
    key = _service_key(client, world, budget_id)

    assert _chat(client, key["key"], "alice").status_code == status.HTTP_200_OK
    refused = _chat(client, key["key"], "alice")
    assert refused.status_code == status.HTTP_403_FORBIDDEN, refused.text
    assert refused.json()["code"] == "budget_exceeded"
    assert _chat(client, key["key"], "bob").status_code == status.HTTP_200_OK

    end_users = db_session.query(BillingUser).filter(col(BillingUser.parent_user_id) == key["user_id"]).all()
    assert sorted(user.external_id or "" for user in end_users) == ["alice", "bob"]
    assert {user.budget_id for user in end_users} == {budget_id}


def test_deleting_its_budget_is_refused_while_a_key_defaults_to_it(client: TestClient, world: _World) -> None:
    default = _org_budget(client, world, request_limit=1)
    listed_only = _org_budget(client, world, request_limit=2)
    key = _service_key(client, world, default, end_user_budget_ids=[default, listed_only])

    code, body = _request(client, world, "alpha_owner", "DELETE", f"{_BUDGETS}/{default}")
    assert code == status.HTTP_409_CONFLICT, body
    assert "app" in body["detail"]

    code, body = _request(client, world, "alpha_owner", "DELETE", f"{_BUDGETS}/{listed_only}")
    assert code == status.HTTP_200_OK, body
    code, listed = _request(client, world, "alpha_owner", "GET", _PREFIX)
    assert [row["end_user_budget_ids"] for row in listed if row["id"] == key["id"]] == [[default]]


def test_an_owner_lists_its_end_users_and_nobody_else_reaches_them(
    client: TestClient, world: _World, master_key_header: dict[str, str]
) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": MODEL_NAME, "input_price_per_million": 1.0, "output_price_per_million": 1.0},
        headers=master_key_header,
    )
    budget_id = _org_budget(client, world, request_limit=5)
    key = _service_key(client, world, budget_id)
    for user in ("alice", "bob"):
        assert _chat(client, key["key"], user).status_code == status.HTTP_200_OK

    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["alpha_owner"])
    try:
        response = client.get(f"{_PREFIX}/{key['id']}/end-users", params={"include_total": "true", "limit": 1})
    finally:
        client.cookies.clear()
    assert response.status_code == status.HTTP_200_OK, response.text
    assert response.headers["Otari-Total-Count"] == "2"
    assert [row["external_id"] for row in response.json()] == ["alice"]

    code, one = _request(client, world, "alpha_operator", "GET", f"{_PREFIX}/{key['id']}/end-users?external_id=bob")
    assert code == status.HTTP_200_OK, one
    assert [(row["external_id"], row["budget_id"]) for row in one] == [("bob", budget_id)]

    code, counted = _request(client, world, "alpha_owner", "GET", f"{_PREFIX}/{key['id']}/end-user-count")
    assert code == status.HTTP_200_OK, counted
    assert counted == {"count": 2, "max_end_users": DEFAULT_ORGANIZATION_MAX_END_USERS}

    for who in ("alpha_member", "beta_owner"):
        code, body = _request(client, world, who, "GET", f"{_PREFIX}/{key['id']}/end-users")
        assert code == status.HTTP_404_NOT_FOUND, (who, body)
        code, body = _request(client, world, who, "GET", f"{_PREFIX}/{key['id']}/end-user-count")
        assert code == status.HTTP_404_NOT_FOUND, (who, body)


# =============================================================================
# Scopes: the same rules on the member surface
# =============================================================================


def test_a_member_key_gets_the_default_scopes_unless_it_names_its_own(client: TestClient, world: _World) -> None:
    code, plain = _create(client, world, "alpha_member", {"key_name": "plain"})
    assert code == status.HTTP_200_OK, plain
    code, wider = _create(
        client, world, "alpha_member", {"key_name": "wider", "scopes": ["usage:read", "inference:run"]}
    )
    assert code == status.HTTP_200_OK, wider

    assert plain["scopes"] == ["inference:run", "web:search", "web:fetch", "code:execute", "mcp:read", "mcp:execute"]
    assert wider["scopes"] == ["inference:run", "usage:read"]


def test_a_member_narrows_their_own_key(client: TestClient, world: _World) -> None:
    code, created = _create(client, world, "alpha_member", {"key_name": "k", "scopes": ["inference:run", "usage:read"]})
    assert code == status.HTTP_200_OK, created
    headers = {API_KEY_HEADER: f"Bearer {created['key']}"}
    assert client.get(f"{API_ROOT}/key/budget", headers=headers).status_code == status.HTTP_200_OK

    code, updated = _request(
        client, world, "alpha_member", "PATCH", f"{_PREFIX}/{created['id']}", json={"scopes": ["inference:run"]}
    )

    assert code == status.HTTP_200_OK, updated
    assert updated["scopes"] == ["inference:run"]
    assert client.get(f"{API_ROOT}/key/budget", headers=headers).status_code == status.HTTP_403_FORBIDDEN


def test_a_member_cannot_give_a_plain_key_an_end_user_scope(client: TestClient, world: _World) -> None:
    code, refused = _create(client, world, "alpha_member", {"key_name": "k", "scopes": ["end-users:delete"]})
    assert code == status.HTTP_400_BAD_REQUEST, refused

    code, created = _create(client, world, "alpha_member", {"key_name": "k"})
    assert code == status.HTTP_200_OK, created
    code, refused = _request(
        client, world, "alpha_member", "PATCH", f"{_PREFIX}/{created['id']}", json={"scopes": ["end-users:read"]}
    )
    assert code == status.HTTP_400_BAD_REQUEST, refused


# =============================================================================
# The setup guide's key: one its holder made for themselves
# =============================================================================
# The first-request guide hands a workspace owner or admin a key of their own. A
# role change or a deactivation must take it as it takes any key they made, and
# the guide must not hand a key to a spend identity an operator revoked.


def _make_workspace_admin(client: TestClient, world: _World, who: str) -> str:
    workspace = str(world.workspaces["alpha_one"])
    path = f"{API_ROOT}/workspaces/{workspace}/members/{world.users[who]}"
    code, body = _request(client, world, "alpha_owner", "PATCH", f"{path}?role=admin")
    assert code == status.HTTP_200_OK, body
    return workspace


def _take_setup_key(client: TestClient, world: _World, who: str, workspace: str) -> tuple[int, Any]:
    return _request(client, world, who, "POST", f"{API_ROOT}/workspaces/{workspace}/activation/key")


def _authenticates(client: TestClient, key: str) -> bool:
    """Whether the data plane serves ``key``: an unknown model answers 400 once it would.

    Refused, it answers 401 for a key that is off and 404 for one whose owner was deleted.
    """
    response = client.post(
        f"{API_ROOT}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "does-not-exist:nope", "messages": [{"role": "user", "content": "hi"}]},
    )
    if response.status_code == status.HTTP_404_NOT_FOUND:
        assert response.json().get("code") == "user_not_found", response.text
        return False
    assert response.status_code in {status.HTTP_400_BAD_REQUEST, status.HTTP_401_UNAUTHORIZED}, response.text
    return response.status_code == status.HTTP_400_BAD_REQUEST


@pytest.mark.parametrize("made_viewer_of", ["workspace", "organization"])
def test_an_admin_made_a_viewer_loses_the_setup_key_they_took(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session], made_viewer_of: str
) -> None:
    """Switched off as any key they made is, so promoting them again lets them switch it back on."""
    workspace = _make_workspace_admin(client, world, "alpha_member")
    code, setup = _take_setup_key(client, world, "alpha_member", workspace)
    assert code == status.HTTP_201_CREATED, setup
    assert _authenticates(client, setup["key"])

    if made_viewer_of == "workspace":
        path = f"{API_ROOT}/workspaces/{workspace}/members/{world.users['alpha_member']}"
        code, body = _request(client, world, "alpha_owner", "PATCH", f"{path}?role=viewer")
    else:
        member_id = _organization_member_id(db_session_factory, world, "alpha_member")
        code, body = _request(
            client,
            world,
            "alpha_owner",
            "PATCH",
            f"{API_ROOT}/organizations/me/members/{member_id}",
            json={"role": "viewer"},
        )
    assert code == status.HTTP_200_OK, body

    row = _key_row(db_session_factory, setup["key_id"])
    assert row.is_active is False
    assert row.disabled_reason is None
    assert not _authenticates(client, setup["key"])

    # Nor can they press the guide again to switch it back on, still an admin of the workspace or not.
    code, body = _take_setup_key(client, world, "alpha_member", workspace)
    assert code == status.HTTP_403_FORBIDDEN, body
    assert _key_row(db_session_factory, setup["key_id"]).is_active is False


def test_an_organization_admin_made_a_member_loses_the_keys_they_made_where_only_that_role_reached(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """Losing the role loses those workspaces, so their keys there go off as a removal takes them."""
    member_id = _organization_member_id(db_session_factory, world, "alpha_member")
    member_path = f"{API_ROOT}/organizations/me/members/{member_id}"
    code, body = _request(client, world, "alpha_owner", "PATCH", member_path, json={"role": "admin"})
    assert code == status.HTTP_200_OK, body
    # Alpha two is reached through the role alone; alpha one through a membership too.
    unreached = str(world.workspaces["alpha_two"])
    code, setup = _take_setup_key(client, world, "alpha_member", unreached)
    assert code == status.HTTP_201_CREATED, setup
    code, there = _create(client, world, "alpha_member", {"key_name": "there", "workspace_id": unreached})
    assert code == status.HTTP_200_OK, there
    code, kept = _create(
        client, world, "alpha_member", {"key_name": "kept", "workspace_id": str(world.workspaces["alpha_one"])}
    )
    assert code == status.HTTP_200_OK, kept

    code, body = _request(client, world, "alpha_owner", "PATCH", member_path, json={"role": "member"})
    assert code == status.HTTP_200_OK, body

    for key_id in (setup["key_id"], there["id"]):
        row = _key_row(db_session_factory, key_id)
        assert (row.is_active, row.disabled_reason) == (False, DisabledReason.OPERATOR)
    assert not _authenticates(client, setup["key"])
    assert _key_row(db_session_factory, kept["id"]).is_active is True
    code, body = _take_setup_key(client, world, "alpha_member", unreached)
    assert code in {status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND}, body


def test_an_organization_admin_made_a_member_loses_the_keys_they_made_where_they_are_a_viewer(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The role let them write where their own membership is a viewer's; without it they only read there."""
    member_id = _organization_member_id(db_session_factory, world, "alpha_workspace_viewer")
    member_path = f"{API_ROOT}/organizations/me/members/{member_id}"
    code, body = _request(client, world, "alpha_owner", "PATCH", member_path, json={"role": "admin"})
    assert code == status.HTTP_200_OK, body
    workspace = str(world.workspaces["alpha_one"])
    code, setup = _take_setup_key(client, world, "alpha_workspace_viewer", workspace)
    assert code == status.HTTP_201_CREATED, setup
    code, mine = _create(client, world, "alpha_workspace_viewer", {"key_name": "mine", "workspace_id": workspace})
    assert code == status.HTTP_200_OK, mine

    code, body = _request(client, world, "alpha_owner", "PATCH", member_path, json={"role": "member"})
    assert code == status.HTTP_200_OK, body

    for key_id in (setup["key_id"], mine["id"]):
        row = _key_row(db_session_factory, key_id)
        assert (row.is_active, row.disabled_reason) == (False, None)
    assert not _authenticates(client, setup["key"])


def test_deactivating_an_account_switches_off_the_setup_key_it_took(
    client: TestClient,
    world: _World,
    db_session_factory: Callable[[], Session],
    master_key_header: dict[str, str],
) -> None:
    workspace = _make_workspace_admin(client, world, "alpha_member")
    code, setup = _take_setup_key(client, world, "alpha_member", workspace)
    assert code == status.HTTP_201_CREATED, setup

    response = client.patch(
        f"{API_ROOT}/admin/users/{world.users['alpha_member']}", headers=master_key_header, json={"is_active": False}
    )
    assert response.status_code == status.HTTP_200_OK, response.text

    assert _key_row(db_session_factory, setup["key_id"]).is_active is False
    assert not _authenticates(client, setup["key"])


def _spend_identity_deleted_at(db_session_factory: Callable[[], Session], world: _World, who: str) -> datetime | None:
    session = db_session_factory()
    try:
        row = session.get(BillingUser, str(world.users[who]))
        assert row is not None
        return row.deleted_at
    finally:
        session.close()


def test_a_revoked_spend_identity_cannot_take_the_setup_key_back(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """The guide answers as the member key route does, and the revocation still stands afterwards."""
    workspace = _make_workspace_admin(client, world, "alpha_member")
    code, setup = _take_setup_key(client, world, "alpha_member", workspace)
    assert code == status.HTTP_201_CREATED, setup

    owner_id = str(world.users["alpha_member"])
    code, body = _request(client, world, "alpha_operator", "DELETE", f"{API_ROOT}/users/{owner_id}")
    assert code == status.HTTP_204_NO_CONTENT, body

    code, body = _take_setup_key(client, world, "alpha_member", workspace)
    assert code == status.HTTP_409_CONFLICT, body
    assert "spend identity" in body["detail"]

    assert _spend_identity_deleted_at(db_session_factory, world, "alpha_member") is not None
    assert _key_row(db_session_factory, setup["key_id"]).is_active is False
    assert not _authenticates(client, setup["key"])


def test_a_revoked_spend_identity_cannot_found_an_organization_to_take_a_setup_key_in(
    client: TestClient, world: _World, db_session_factory: Callable[[], Session]
) -> None:
    """A new organization's workspace has served nothing, so the guide is on offer there: that is no way back either."""
    code, mine = _create(client, world, "alpha_member", {"key_name": "mine"})
    assert code == status.HTTP_200_OK, mine
    owner_id = str(world.users["alpha_member"])
    code, body = _request(client, world, "alpha_operator", "DELETE", f"{API_ROOT}/users/{owner_id}")
    assert code == status.HTTP_204_NO_CONTENT, body

    code, founded = _request(client, world, "alpha_member", "POST", f"{API_ROOT}/organizations", json={"name": "Mine"})
    assert code in {status.HTTP_200_OK, status.HTTP_201_CREATED}, founded
    code, body = _request(
        client,
        world,
        "alpha_member",
        "POST",
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": founded["id"]},
    )
    assert code == status.HTTP_200_OK, body
    session = db_session_factory()
    try:
        workspace = session.query(Workspace).filter(col(Workspace.organization_id) == uuid.UUID(founded["id"])).one()
        workspace_id = str(workspace.id)
    finally:
        session.close()

    code, body = _take_setup_key(client, world, "alpha_member", workspace_id)
    assert code == status.HTTP_409_CONFLICT, body

    assert _spend_identity_deleted_at(db_session_factory, world, "alpha_member") is not None
    # Back in alpha, switching their old key on again spends nothing while the revocation stands.
    code, body = _request(
        client,
        world,
        "alpha_member",
        "POST",
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": str(world.alpha)},
    )
    assert code == status.HTTP_200_OK, body
    _request(client, world, "alpha_member", "PATCH", f"{_PREFIX}/{mine['id']}", json={"is_active": True})
    assert not _authenticates(client, mine["key"])
