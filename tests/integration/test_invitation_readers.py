"""Who may read an organization's invitations, and how much of each they see.

An organization owner or admin reads every invitation. An owner or admin of one
workspace, who does not manage the organization, reads the invitations to that
workspace alone and only that workspace's placement in each. Everyone else is
refused.
"""

from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from _roster_support import SeedMember, seed_member_with_a_password
from gateway.core.config import API_ROOT
from gateway.models.tenancy import OrganizationMemberRole, WorkspaceMemberRole
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME

PASSWORD = "correct-horse-battery"  # pragma: allowlist secret
INVITATIONS = f"{API_ROOT}/organizations/me/member-invitations"


@dataclass(frozen=True)
class _Organization:
    design: str
    research: str
    cookies: dict[str, str]


def _workspace(client: TestClient, headers: dict[str, str], name: str) -> str:
    created = client.post(f"{API_ROOT}/workspaces", json={"name": name}, headers=headers)
    assert created.status_code == 201, created.text
    return str(created.json()["id"])


def _person(
    client: TestClient,
    headers: dict[str, str],
    db_session: Session,
    seed_member: SeedMember,
    *,
    email: str,
    role: OrganizationMemberRole,
    placement: tuple[str, WorkspaceMemberRole] | None = None,
) -> str:
    """Seed a member who can sign in, place them in a workspace, and return their session cookie."""
    seeded = seed_member_with_a_password(db_session, seed_member, email=email, password=PASSWORD, role=role)
    if placement is not None:
        workspace_id, workspace_role = placement
        added = client.post(
            f"{API_ROOT}/workspaces/{workspace_id}/members/{seeded.user_id}",
            params={"role": workspace_role},
            headers=headers,
        )
        assert added.status_code == 201, added.text
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": email, "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    cookie: str = signed_in.cookies[SESSION_COOKIE_NAME]
    client.cookies.clear()
    return cookie


def _invite(client: TestClient, headers: dict[str, str], email: str, role: str, offers: list[tuple[str, str]]) -> None:
    body = {"email": email, "role": role, "workspace_assignments": [{"workspace_id": w, "role": r} for w, r in offers]}
    invited = client.post(INVITATIONS, json=body, headers=headers)
    assert invited.status_code == 201, invited.text


@pytest.fixture
def organization(
    client: TestClient, master_key_header: dict[str, str], db_session: Session, seed_member: SeedMember
) -> _Organization:
    """Design and Research, a person in each seat the matrix asks about, and three invitations.

    Ada is invited to Design and Research, Lee to Research alone, and Kim as an organization admin with
    no workspace named.
    """
    design = _workspace(client, master_key_header, "Design")
    research = _workspace(client, master_key_header, "Research")
    seats: dict[str, tuple[OrganizationMemberRole, tuple[str, WorkspaceMemberRole] | None]] = {
        "org-owner": ("owner", None),
        "org-admin": ("admin", None),
        "design-admin": ("member", (design, "admin")),
        "design-owner": ("member", (design, "owner")),
        "research-admin": ("member", (research, "admin")),
        "design-member": ("member", (design, "member")),
        "viewer": ("viewer", (design, "viewer")),
    }
    cookies = {
        seat: _person(
            client,
            master_key_header,
            db_session,
            seed_member,
            email=f"{seat}@example.com",
            role=role,
            placement=placement,
        )
        for seat, (role, placement) in seats.items()
    }
    _invite(client, master_key_header, "ada@example.com", "member", [(design, "member"), (research, "admin")])
    _invite(client, master_key_header, "lee@example.com", "member", [(research, "member")])
    _invite(client, master_key_header, "kim@example.com", "admin", [])
    return _Organization(design=design, research=research, cookies=cookies)


def _read(client: TestClient, cookie: str | None, headers: dict[str, str], **params: Any) -> Any:
    if cookie is None:
        return client.get(INVITATIONS, params=params, headers=headers)
    return client.get(INVITATIONS, params=params, cookies={SESSION_COOKIE_NAME: cookie})


@pytest.mark.parametrize(
    ("seat", "status"),
    [
        ("master-key", 200),
        ("org-owner", 200),
        ("org-admin", 200),
        ("design-admin", 200),
        ("design-owner", 200),
        ("research-admin", 403),
        ("design-member", 403),
        ("viewer", 403),
    ],
)
def test_who_may_read_the_invitations_to_one_workspace(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization, seat: str, status: int
) -> None:
    cookie = None if seat == "master-key" else organization.cookies[seat]

    response = _read(client, cookie, master_key_header, workspace_id=organization.design)

    assert response.status_code == status, response.text


@pytest.mark.parametrize("seat", ["design-admin", "research-admin", "design-member", "viewer"])
def test_only_an_organization_owner_or_admin_reads_every_invitation(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization, seat: str
) -> None:
    response = _read(client, organization.cookies[seat], master_key_header)

    assert response.status_code == 403, response.text


def test_a_workspace_filter_keeps_who_will_be_in_that_workspace(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    page = _read(client, None, master_key_header, workspace_id=organization.design).json()

    assert [entry["email"] for entry in page["data"]] == ["ada@example.com", "kim@example.com"]
    assert page["count"] == 2


@pytest.mark.parametrize("seat", ["master-key", "design-admin"])
def test_a_workspace_filter_counts_past_the_page(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization, seat: str
) -> None:
    cookie = None if seat == "master-key" else organization.cookies[seat]

    page = _read(client, cookie, master_key_header, workspace_id=organization.design, limit=1).json()

    assert [entry["email"] for entry in page["data"]] == ["ada@example.com"]
    assert page["count"] == 2


def test_an_organization_admin_sees_every_workspace_an_invitation_offers(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    page = _read(client, organization.cookies["org-admin"], master_key_header, workspace_id=organization.design)
    ada = page.json()["data"][0]

    assert {(w["workspace_id"], w["role"]) for w in ada["workspaces"]} == {
        (organization.design, "member"),
        (organization.research, "admin"),
    }
    assert ada["resend"]["refusal"] != "organization_admins_only"


def test_a_workspace_admin_sees_their_own_workspaces_placement_alone(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    page = _read(client, organization.cookies["design-admin"], master_key_header, workspace_id=organization.design)
    ada, kim = page.json()["data"]

    assert ada["workspaces"] == [{"workspace_id": organization.design, "role": "member"}]
    assert kim["workspaces"] == []
    assert kim["role"] == "admin"


def test_a_workspace_admin_is_offered_no_resend(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    page = _read(client, organization.cookies["design-admin"], master_key_header, workspace_id=organization.design)

    assert {entry["resend"]["refusal"] for entry in page.json()["data"]} == {"organization_admins_only"}
    assert {entry["resend"]["available_at"] for entry in page.json()["data"]} == {None}


def test_a_workspace_admin_may_neither_resend_nor_cancel(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    ada = _read(client, None, master_key_header, email="ada@example.com").json()["data"][0]
    cookie = {SESSION_COOKIE_NAME: organization.cookies["design-admin"]}

    resent = client.post(f"{INVITATIONS}/{ada['id']}/resend", cookies=cookie)
    canceled = client.delete(f"{INVITATIONS}/{ada['id']}", cookies=cookie)

    assert resent.status_code == 403, resent.text
    assert canceled.status_code == 403, canceled.text


def test_every_reader_is_told_who_sent_the_invitation(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    for cookie in (None, organization.cookies["design-admin"]):
        entry = _read(client, cookie, master_key_header, workspace_id=organization.design).json()["data"][0]

        assert entry["invited_by"]["full_name"] == "Operator"
        assert entry["invited_by"]["user_id"]


def test_an_address_filter_matches_the_address_as_it_was_stored(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    page = _read(client, None, master_key_header, email=["  LEE@Example.com", "nobody@example.com"]).json()

    assert [entry["email"] for entry in page["data"]] == ["lee@example.com"]
    assert page["count"] == 1


def test_a_workspace_admins_address_filter_stays_inside_their_workspace(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization
) -> None:
    page = _read(
        client,
        organization.cookies["design-admin"],
        master_key_header,
        workspace_id=organization.design,
        email=["lee@example.com", "ada@example.com"],
    ).json()

    assert [entry["email"] for entry in page["data"]] == ["ada@example.com"]


@pytest.mark.parametrize("seat", ["master-key", "design-admin"])
def test_a_workspace_outside_the_organization_is_not_found(
    client: TestClient, master_key_header: dict[str, str], organization: _Organization, seat: str
) -> None:
    cookie = None if seat == "master-key" else organization.cookies[seat]

    response = _read(client, cookie, master_key_header, workspace_id="00000000-0000-0000-0000-000000000000")

    assert response.status_code == 404, response.text


def test_an_address_filter_is_bounded(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = _read(client, None, master_key_header, email=[f"p{i}@example.com" for i in range(101)])

    assert response.status_code == 422, response.text
