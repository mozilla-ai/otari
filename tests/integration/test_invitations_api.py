"""Organization-member invitations, end to end: issue, list, accept, revoke.

The API test client can only ever act as the one operator identity a
standalone deployment has (owner and superuser), so what a non-manager may not
do is covered at the service layer instead, alongside the rest of tenancy's
authorization matrix (test_tenancy_authorization.py), whose own docstring
explains the same split. The invitee-side inbox splits the same way: its rules
are in test_invitee_membership_inbox.py, because every one of them needs a
second identity, and what is here is the route wiring.
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlmodel import col

from _mail_support import RecordingTransport, configure_mail
from _roster_support import SeedMember
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.tokens import generate_token, hash_token
from gateway.models.organizations import OrganizationInvitation
from gateway.models.tenancy import User
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME
from gateway.services.mail import MailEnvelope
from gateway.services.mail.transports import SmtpTransport

PASSWORD = "correct-horse-battery"  # pragma: allowlist secret


def _invite(
    client: TestClient,
    headers: dict[str, str],
    *,
    email: str,
    role: str = "member",
    workspace_assignments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"email": email, "role": role}
    if workspace_assignments is not None:
        body["workspace_assignments"] = workspace_assignments
    response = client.post(f"{API_ROOT}/organizations/me/member-invitations", json=body, headers=headers)
    assert response.status_code == 201, response.text
    result: dict[str, Any] = response.json()
    return result


def _token_from(accept_link: str) -> str:
    return accept_link.split("token=")[1]


def _seed_unanswered_invitation(
    client: TestClient,
    headers: dict[str, str],
    db_session: Session,
    *,
    email: str,
    role: str = "member",
    send_count: int = 1,
    last_send_requested_at: datetime | None = None,
    workspace_assignments: list[dict[str, Any]] | None = None,
) -> str:
    """Put one live invitation to the caller's organization in the table the flow reads, and return its token.

    Written straight to the table rather than through the route, because an emailed invitation keeps
    only the token's hash and the test would have no token to answer with. Needed wherever a test
    both answers an invitation and wants a deployment that can email, which is every test whose
    invitee makes an account from the link.
    """
    organization_id = client.get(f"{API_ROOT}/organizations/me", headers=headers).json()["organization"]["id"]
    token = generate_token()
    now = datetime.now(UTC)
    db_session.add(
        OrganizationInvitation(
            organization_id=uuid.UUID(organization_id),
            email=email,
            role=role,
            token_hash=hash_token(token),
            expires_at=now + timedelta(days=7),
            workspace_assignments=workspace_assignments or [],
            send_count=send_count,
            last_send_requested_at=last_send_requested_at if last_send_requested_at else now - timedelta(days=1),
        )
    )
    db_session.commit()
    return token


def _mail_on(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> list[MailEnvelope]:
    """Configure a deployment whose email reaches the invitee, and collect what it delivers.

    Only the socket is replaced, so readiness and rendering both run. The worker that sends a due
    invitation is suppressed for every test (``tests/conftest.py``), so the list stays empty unless
    the test drives a send itself.
    """
    delivered: list[MailEnvelope] = []
    monkeypatch.setattr(test_config, "mail_transport", "smtp")
    monkeypatch.setattr(test_config, "smtp_host", "smtp.example.test")
    monkeypatch.setattr(test_config, "mail_from_email", "otari@example.test")
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    monkeypatch.setattr(SmtpTransport, "deliver", lambda self, envelope: delivered.append(envelope))
    return delivered


def _session_for(client: TestClient, email: str, token: str) -> str:
    """Make an account at ``email`` from its own invitation, sign it in, and return the cookie.

    The journey the dashboard sends an invitee on: the token proves the address, so the account is
    verified as it is created and no verification email is owed. Needs a deployment that can email,
    because a link carried by hand proves nothing and leaves the account unverified.
    """
    signed_up = client.post(f"{API_ROOT}/auth/signup", json={"email": email, "password": PASSWORD, "invite": token})
    assert signed_up.status_code == 200, signed_up.text
    assert signed_up.json()["verified"] is True, signed_up.text
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": email, "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    cookie = signed_in.cookies[SESSION_COOKIE_NAME]
    client.cookies.clear()
    return cookie


def _accept(client: TestClient, token: str, cookie: str) -> Any:
    """Answer an invitation as the signed-in account the cookie names."""
    return client.post(f"{API_ROOT}/invitations/accept", json={"token": token}, cookies={SESSION_COOKIE_NAME: cookie})


def _allow_a_resend_now(client: TestClient, headers: dict[str, str], db_session: Session) -> None:
    """Age every one of the organization's invitations past the resend wait.

    A fresh invitation counts as just sent, so a resend in the same test is refused as too soon.
    """
    organization_id = client.get(f"{API_ROOT}/organizations/me", headers=headers).json()["organization"]["id"]
    rows = db_session.scalars(
        select(OrganizationInvitation).where(col(OrganizationInvitation.organization_id) == uuid.UUID(organization_id))
    ).all()
    for row in rows:
        row.last_send_requested_at = datetime.now(UTC) - timedelta(days=1)
    db_session.commit()


def _list_invitations(client: TestClient, headers: dict[str, str], **params: int) -> dict[str, Any]:
    response = client.get(f"{API_ROOT}/organizations/me/member-invitations", headers=headers, params=params)
    assert response.status_code == 200, response.text
    page: dict[str, Any] = response.json()
    return page


def _switch(client: TestClient, headers: dict[str, str], organization_id: str) -> None:
    switched = client.post(
        f"{API_ROOT}/organizations/me/switch", json={"organization_id": organization_id}, headers=headers
    )
    assert switched.status_code == 200, switched.text


def _roster_row(client: TestClient, headers: dict[str, str], email: str) -> dict[str, Any]:
    members = client.get(f"{API_ROOT}/organizations/me/members", headers=headers).json()["data"]
    return next(row for row in members if row["email"] == email)


def test_a_deployment_that_can_email_keeps_the_link_from_the_inviter(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Emailed, the link belongs to the mailbox alone and the inviter is handed nothing.

    The result says nothing about whether a message went out, so an inviter cannot read one
    address's deliverability off it.
    """
    _mail_on(test_config, monkeypatch)

    result = _invite(client, master_key_header, email="mailed@example.com")

    assert result["accept_link"] is None
    assert result["email"] == "mailed@example.com"
    assert result["invitation"]["state"] == "pending"


def test_invite_hands_the_link_back_without_a_public_base_url(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    """A relative accept link is useless in an inbox, so a transport alone is not enough."""
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", None)

    result = _invite(client, master_key_header, email="relative@example.com")

    assert result["accept_link"].startswith("/accept-invitation#token=")


def test_invite_hands_the_link_back_with_no_mail_transport_configured(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Without SMTP configured the invitation is still created, and its link goes to the inviter.

    Inviting writes no membership, so the invitation is the only row to find, and the members
    list is untouched.
    """
    result = _invite(client, master_key_header, email="ada@example.com")

    assert "token=" in result["accept_link"]
    assert result["invitation"]["state"] == "pending"

    listed = _list_invitations(client, master_key_header)["data"]
    assert [one["id"] for one in listed] == [result["invitation"]["id"]]
    assert "ada@example.com" not in [one["email"] for one in _members(client, master_key_header)]


def test_validate_shows_the_organization_and_role_without_authenticating(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    result = _invite(client, master_key_header, email="bob@example.com", role="admin")
    token = _token_from(result["accept_link"])

    # Deliberately no auth header: the token is the whole credential here.
    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})

    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["invited_email"] == "bob@example.com"
    assert body["role"] == "admin"
    assert body["organization_name"]


def test_an_invitee_claims_the_address_the_preview_publishes(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The join between the accept page and signup, which neither end covers on its own.

    The address signup claims is the one the preview published, so the page prefills it without a
    second endpoint, and the two cannot stop agreeing without this failing.
    """
    _mail_on(test_config, monkeypatch)
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="grace@example.com")

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})

    assert preview.status_code == 200, preview.text
    previewed = preview.json()["invited_email"]
    assert previewed == "grace@example.com"
    accepted = _accept(client, token, _session_for(client, previewed, token))
    assert accepted.status_code == 200, accepted.text


def test_accepting_needs_a_session_and_says_so_before_reading_the_token(client: TestClient) -> None:
    """A token says which invitation is being answered and cannot say who is joining.

    So the route is answered by its authentication before the token is read at all, which also
    stops it reporting whether an unknown token exists.
    """
    refused = client.post(f"{API_ROOT}/invitations/accept", json={"token": "not-a-real-token"})

    assert refused.status_code == 401, refused.text


def test_accept_activates_the_membership_and_applies_parked_workspace_assignments(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)
    workspace_id = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["data"][0]["id"]
    token = _seed_unanswered_invitation(
        client,
        master_key_header,
        db_session,
        email="carol@example.com",
        workspace_assignments=[{"workspace_id": workspace_id, "role": "viewer"}],
    )
    cookie = _session_for(client, "carol@example.com", token)

    accept = _accept(client, token, cookie)

    assert accept.status_code == 200, accept.text
    assert accept.json()["role"] == "member"

    row = _roster_row(client, master_key_header, "carol@example.com")
    assert row["status"] == "active"
    assert _list_invitations(client, master_key_header)["data"] == []

    workspace_members = client.get(f"{API_ROOT}/workspaces/{workspace_id}/members", headers=master_key_header).json()
    carol = next(m for m in workspace_members["data"] if m["user_id"] == row["user_id"])
    assert carol["role"] == "viewer"
    assert carol["status"] == "active"


def test_accepting_mints_the_attribution_user_so_the_member_can_own_a_key(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An accepted invitee must be offerable as a key owner.

    Keys, budgets and usage hang off a request-plane row that nothing joins to
    the identity, so an accepted invitee without one is listed but cannot be
    given a key.
    """
    _mail_on(test_config, monkeypatch)
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="nadia@example.com")
    accept = _accept(client, token, _session_for(client, "nadia@example.com", token))
    assert accept.status_code == 200, accept.text

    row = _roster_row(client, master_key_header, "nadia@example.com")
    assert row["attribution_user_id"] is not None

    key = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "nadia's key", "user_id": row["attribution_user_id"]},
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    assert key.json()["user_id"] == row["attribution_user_id"]


def test_a_workspace_deleted_after_invite_but_before_accept_still_lets_the_invitee_in(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance can arrive days later; the parked workspace ids are re-checked, not trusted.

    Refusing the whole accept over one vanished assignment would be worse than the bug it would be
    guarding against: the invitee has no way to retry differently, so the invitation would be stuck
    pending forever, and the refusal would name a workspace id to someone who has only ever held a
    token. Dropping the vanished assignment and applying the rest lets the invitee become an active
    member missing just that one grant, which an admin can restore once they notice.
    """
    _mail_on(test_config, monkeypatch)
    created = client.post(f"{API_ROOT}/workspaces", json={"name": "Temporary"}, headers=master_key_header).json()
    kept = client.post(f"{API_ROOT}/workspaces", json={"name": "Kept"}, headers=master_key_header).json()

    token = _seed_unanswered_invitation(
        client,
        master_key_header,
        db_session,
        email="karen@example.com",
        workspace_assignments=[
            {"workspace_id": created["id"], "role": "viewer"},
            {"workspace_id": kept["id"], "role": "viewer"},
        ],
    )
    cookie = _session_for(client, "karen@example.com", token)

    delete = client.delete(f"{API_ROOT}/workspaces/{created['id']}", headers=master_key_header)
    assert delete.status_code == 200, delete.text

    accept = _accept(client, token, cookie)
    assert accept.status_code == 200, accept.text

    row = _roster_row(client, master_key_header, "karen@example.com")
    assert row["status"] == "active"

    members = client.get(f"{API_ROOT}/workspaces/{kept['id']}/members", headers=master_key_header).json()
    assert any(member["user_id"] == row["user_id"] for member in members["data"])


def test_accepting_twice_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="dave@example.com")
    cookie = _session_for(client, "dave@example.com", token)

    first = _accept(client, token, cookie)
    second = _accept(client, token, cookie)

    assert first.status_code == 200, first.text
    assert second.status_code == 404, second.text


def test_accepting_an_unknown_token_is_not_found(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session alone opens nothing: the token still has to name a live invitation."""
    _mail_on(test_config, monkeypatch)
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="dave@example.com")
    cookie = _session_for(client, "dave@example.com", token)

    response = _accept(client, "not-a-real-token", cookie)

    assert response.status_code == 404, response.text


def test_expired_invitation_cannot_be_accepted(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="erin@example.com")
    cookie = _session_for(client, "erin@example.com", token)
    invitation = db_session.get(
        OrganizationInvitation, uuid.UUID(_list_invitations(client, master_key_header)["data"][0]["id"])
    )
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db_session.add(invitation)
    db_session.commit()

    response = _accept(client, token, cookie)

    assert response.status_code == 404, response.text
    assert _list_invitations(client, master_key_header)["data"][0]["state"] == "expired"


def test_canceling_an_invitation_stops_its_link_working_and_leaves_nothing_behind(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Canceling withdraws the offer entirely, so the same address can be invited again."""
    result = _invite(client, master_key_header, email="frank@example.com")
    token = _token_from(result["accept_link"])

    canceled = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{result['invitation']['id']}",
        headers=master_key_header,
    )
    assert canceled.status_code == 204, canceled.text

    assert _list_invitations(client, master_key_header)["data"] == []
    assert client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).status_code == 404

    again = _invite_raw(client, master_key_header, email="frank@example.com")
    assert again.status_code == 201, again.text


def test_inviting_an_address_that_already_holds_an_invitation_says_how_to_send_again(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The refusal names the two ways out, and does not call the address a member: it is not one yet."""
    _invite(client, master_key_header, email="hank@example.com")

    conflict = _invite_raw(client, master_key_header, email="hank@example.com")

    assert conflict.status_code == 409, conflict.text
    assert "already has an invitation to this organization" in conflict.text
    assert "Resend it, or cancel it" in conflict.text
    assert "active member" not in conflict.text


def test_inviting_an_address_who_is_already_an_active_member_conflicts(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: SeedMember,
) -> None:
    seed_member(email="iris@example.com")

    conflict = _invite_raw(client, master_key_header, email="iris@example.com")
    assert conflict.status_code == 409
    assert "active member" in conflict.text


def test_reinviting_after_the_previous_invitation_expired_supersedes_it(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """An invitation nobody ever opened must not dead-end every future invite to that address.

    Nothing sweeps a lapsed invitation, so the invite path reads the time rather than a recorded
    state. Without that, re-inviting the same address would be refused as already invited forever,
    leaving cancel-then-invite as the only way through.
    """
    first = _invite(client, master_key_header, email="jill@example.com", role="viewer")
    first_token = _token_from(first["accept_link"])
    invitation = db_session.get(OrganizationInvitation, uuid.UUID(first["invitation"]["id"]))
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db_session.add(invitation)
    db_session.commit()

    second = _invite(client, master_key_header, email="jill@example.com", role="admin")

    assert second["invitation"]["role"] == "admin"
    assert second["invitation"]["state"] == "pending"
    listed = _list_invitations(client, master_key_header)["data"]
    assert [one["email"] for one in listed] == ["jill@example.com"]
    assert [one["role"] for one in listed] == ["admin"]

    # The superseded link is dead, not merely redundant.
    assert client.post(f"{API_ROOT}/invitations/validate", json={"token": first_token}).status_code == 404
    fresh = client.post(f"{API_ROOT}/invitations/validate", json={"token": _token_from(second["accept_link"])})
    assert fresh.status_code == 200, fresh.text


def _invite_raw(client: TestClient, headers: dict[str, str], *, email: str) -> Any:
    return client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": email, "role": "member"},
        headers=headers,
    )


def test_revoking_an_unknown_invitation_is_not_found(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{uuid.uuid4()}",
        headers=master_key_header,
    )
    assert response.status_code == 404


def _bulk_invite(client: TestClient, headers: dict[str, str], emails: list[str], **extra: Any) -> dict[str, Any]:
    response = client.post(
        f"{API_ROOT}/organizations/me/member-invitations/bulk",
        json={"emails": emails, **extra},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def test_bulk_invite_reports_each_address_and_one_refusal_does_not_stop_the_rest(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    _invite(client, master_key_header, email="pending@example.com")
    workspace_id = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["data"][0]["id"]

    result = _bulk_invite(
        client,
        master_key_header,
        # A refusal between two good addresses, a duplicate and a malformed one.
        ["one@example.com", "pending@example.com", "not-an-address", "two@example.com", "ONE@example.com"],
        role="admin",
        workspace_assignments=[{"workspace_id": workspace_id, "role": "member"}],
    )

    assert [row["email"] for row in result["issued"]] == ["one@example.com", "two@example.com"]
    assert all(row["invitation"]["role"] == "admin" for row in result["issued"])
    # Every submitted address is accounted for, the repeat included.
    assert [row["email"] for row in result["refused"]] == ["pending@example.com", "not-an-address", "ONE@example.com"]
    assert "more than once" in result["refused"][2]["detail"]
    assert all(row["detail"] for row in result["refused"])

    listed = {one["email"] for one in _list_invitations(client, master_key_header)["data"]}
    assert listed == {"pending@example.com", "one@example.com", "two@example.com"}
    opened = client.post(
        f"{API_ROOT}/invitations/validate", json={"token": _token_from(result["issued"][0]["accept_link"])}
    )
    assert opened.status_code == 200, opened.text
    assert opened.json()["invited_email"] == "one@example.com"


def test_bulk_invite_keeps_every_link_from_the_inviter_when_a_transport_is_configured(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)

    result = _bulk_invite(client, master_key_header, [f"mailed{n}@example.com" for n in range(7)])

    assert len(result["issued"]) == 7
    assert result["refused"] == []
    assert all(row["accept_link"] is None for row in result["issued"])


def _address_a_first_organization_recorded(db_session: Session, email: str) -> User:
    """An identity a first organization recorded: verified, so it can sign in, and never proved.

    Built directly rather than driven, because the API client acts as the one operator identity and
    cannot reach this state. No organization of its own, because a second organization row would
    trip the bootstrap's foreign-tenancy guard before the route runs.
    """
    identity = User(email=email)
    db_session.add(identity)
    db_session.commit()
    identity.email_verified_at = datetime.now(UTC)
    identity.email_proven_at = None
    db_session.add(identity)
    db_session.commit()
    return identity


def test_inviting_an_address_recorded_elsewhere_is_allowed_and_answered_on_acceptance(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """An invitation is a fact about an address, so issuing one looks up no account.

    Whether an account may hold the membership is asked when it tries to join, where the answer is
    about the account in front of it. Asking here instead would make one organization's invitation
    report what another organization's records hold.
    """
    _address_a_first_organization_recorded(db_session, "recorded@example.com")

    response = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": "recorded@example.com", "role": "owner"},
        headers=master_key_header,
    )

    assert response.status_code == 201, response.text
    assert response.json()["invitation"]["state"] == "pending"


def test_a_bulk_invite_issues_for_an_address_recorded_elsewhere_too(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """One address at a time and a batch answer alike, so a client has one rule to learn."""
    _address_a_first_organization_recorded(db_session, "recorded@example.com")

    result = _bulk_invite(client, master_key_header, ["recorded@example.com", "fresh@example.com"])

    assert [row["email"] for row in result["issued"]] == ["recorded@example.com", "fresh@example.com"]
    assert result["refused"] == []


def test_bulk_invite_refuses_an_empty_list(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.post(
        f"{API_ROOT}/organizations/me/member-invitations/bulk",
        json={"emails": []},
        headers=master_key_header,
    )
    assert response.status_code == 422


# ---------- the lifecycle of a link once its membership moves on ----------


def _members(client: TestClient, headers: dict[str, str]) -> list[dict[str, Any]]:
    members: list[dict[str, Any]] = client.get(f"{API_ROOT}/organizations/me/members", headers=headers).json()["data"]
    return members


def _admin_session(client: TestClient, headers: dict[str, str], db_session: Session) -> str:
    """An admin of the operator's organization, signed in, and its session cookie.

    Needs a deployment that can email, because the admin's own account is made from its invitation.
    """
    token = _seed_unanswered_invitation(client, headers, db_session, email="admin@example.com", role="admin")
    cookie = _session_for(client, "admin@example.com", token)
    accepted = _accept(client, token, cookie)
    assert accepted.status_code == 200, accepted.text
    return cookie


def test_an_admin_can_reinvite_an_address_whose_lapsed_invitation_offered_owner(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)
    result = _invite(client, master_key_header, email="olga@example.com", role="owner")
    client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{result['invitation']['id']}", headers=master_key_header
    )
    client.cookies.set(SESSION_COOKIE_NAME, _admin_session(client, master_key_header, db_session))

    reinvited = client.post(
        f"{API_ROOT}/organizations/me/member-invitations", json={"email": "olga@example.com", "role": "member"}
    )
    owner_again = client.post(
        f"{API_ROOT}/organizations/me/member-invitations", json={"email": "olga@example.com", "role": "owner"}
    )

    assert reinvited.status_code == 201, reinvited.text
    assert owner_again.status_code == 400, owner_again.text
    assert owner_again.json()["detail"] == "Only organization owners can grant the owner role"


def test_an_expired_link_answers_the_same_way_every_time(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    result = _invite(client, master_key_header, email="eli@example.com")
    invitation = db_session.get(OrganizationInvitation, uuid.UUID(result["invitation"]["id"]))
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db_session.commit()
    token = _token_from(result["accept_link"])

    first = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})
    second = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})

    assert first.status_code == second.status_code == 404
    assert first.json()["detail"] == second.json()["detail"]


def test_a_deactivated_account_can_be_invited_and_is_refused_when_it_tries_to_join(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    seed_member: SeedMember,
) -> None:
    """Issuing an invitation looks up no account, so a deactivated one is not visible here.

    The admin asking may be another tenant's, and whether an address holds a deactivated account is
    not theirs to learn. Nothing is granted either way: joining asks about the account in front of
    it and refuses this one.
    """
    seed_member(email="dee@example.com")
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Second"}, headers=master_key_header)
    _switch(client, master_key_header, created.json()["id"])
    identity = db_session.execute(select(User).where(col(User.email) == "dee@example.com")).scalar_one()
    identity.is_active = False
    db_session.commit()

    invited = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": "dee@example.com", "role": "member"},
        headers=master_key_header,
    )

    assert invited.status_code == 201, invited.text
    assert "dee@example.com" not in [one["email"] for one in _members(client, master_key_header)]


@pytest.mark.parametrize("name", ["Acme\r\nBcc: x@example.com", "Acme\x07", "Acme\u2028Bcc: x@example.com"])
def test_an_organization_name_with_a_control_character_is_refused(
    client: TestClient, master_key_header: dict[str, str], name: str
) -> None:
    created = client.post(f"{API_ROOT}/organizations", json={"name": name}, headers=master_key_header)
    renamed = client.patch(f"{API_ROOT}/organizations/me", json={"name": name}, headers=master_key_header)

    assert created.status_code == 400, created.text
    assert renamed.status_code == 400, renamed.text


# ---------- invitation mail limits ----------


def test_canceling_and_inviting_again_cannot_flood_one_address(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canceling clears the organization's own refusal, so the per-address budget is what holds.

    Without it, an admin could withdraw and reissue without limit and mail one address as often as
    they liked.
    """
    _mail_on(test_config, monkeypatch)
    monkeypatch.setattr(test_config, "invitation_per_address_everywhere_per_day", 2)

    outcomes = []
    for _ in range(3):
        issued = _invite_raw(client, master_key_header, email="victim@example.com")
        outcomes.append(issued.status_code)
        if issued.status_code == 201:
            canceled = client.delete(
                f"{API_ROOT}/organizations/me/member-invitations/{issued.json()['invitation']['id']}",
                headers=master_key_header,
            )
            assert canceled.status_code == 204, canceled.text

    assert outcomes == [201, 201, 429]


# ---------- sending a link again ----------


def _resend(client: TestClient, headers: dict[str, str], invitation_id: str) -> Any:
    return client.post(f"{API_ROOT}/organizations/me/member-invitations/{invitation_id}/resend", headers=headers)


def test_resending_gives_a_new_link_and_kills_the_old_one(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """On a deployment with no mail the link is gone once the dialog closes, so a resend gets a new one.

    The invitation keeps its identity and its terms: the same row, the same role, a different token.
    """
    first = _invite(client, master_key_header, email="lost@example.com", role="admin")
    _allow_a_resend_now(client, master_key_header, db_session)

    resent = _resend(client, master_key_header, first["invitation"]["id"])

    assert resent.status_code == 200, resent.text
    body = resent.json()
    assert body["invitation"]["id"] == first["invitation"]["id"]
    assert body["invitation"]["role"] == "admin"
    assert body["accept_link"] != first["accept_link"]

    old = client.post(f"{API_ROOT}/invitations/validate", json={"token": _token_from(first["accept_link"])})
    assert old.status_code == 404, old.text
    fresh = client.post(f"{API_ROOT}/invitations/validate", json={"token": _token_from(body["accept_link"])})
    assert fresh.status_code == 200, fresh.text
    assert fresh.json()["role"] == "admin"


def test_resending_keeps_the_link_from_the_inviter_where_mail_is_configured(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _invite(client, master_key_header, email="lost@example.com")
    _allow_a_resend_now(client, master_key_header, db_session)
    _mail_on(test_config, monkeypatch)

    resent = _resend(client, master_key_header, first["invitation"]["id"])

    assert resent.status_code == 200, resent.text
    assert resent.json()["accept_link"] is None


def test_an_expired_invitation_can_still_be_resent_or_canceled(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """An invitation that lapsed is still the admin's to act on, and a resend puts it back in date."""
    first = _invite(client, master_key_header, email="late@example.com")
    invitation = db_session.get(OrganizationInvitation, uuid.UUID(first["invitation"]["id"]))
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    invitation.last_send_requested_at = datetime.now(UTC) - timedelta(days=1)
    db_session.commit()
    opened = client.post(f"{API_ROOT}/invitations/validate", json={"token": _token_from(first["accept_link"])})
    assert opened.status_code == 404, opened.text

    listed = _list_invitations(client, master_key_header)["data"]
    assert [one["state"] for one in listed] == ["expired"]

    resent = _resend(client, master_key_header, first["invitation"]["id"])
    assert resent.status_code == 200, resent.text
    assert _list_invitations(client, master_key_header)["data"][0]["state"] == "pending"

    canceled = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{first['invitation']['id']}", headers=master_key_header
    )
    assert canceled.status_code == 204, canceled.text
    assert _list_invitations(client, master_key_header)["data"] == []


def test_an_accepted_invitation_is_gone_rather_than_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepting consumes the invitation, so there is nothing left to resend or cancel.

    Answering a gone invitation with "not found" rather than a state-specific refusal keeps the
    admin's two controls from needing a branch for a row the list no longer shows.
    """
    _mail_on(test_config, monkeypatch)
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="done@example.com")
    invitation_id = _list_invitations(client, master_key_header)["data"][0]["id"]
    accepted = _accept(client, token, _session_for(client, "done@example.com", token))
    assert accepted.status_code == 200, accepted.text

    canceled = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{invitation_id}", headers=master_key_header
    )
    resent = _resend(client, master_key_header, invitation_id)

    assert canceled.status_code == resent.status_code == 404


def test_an_admin_cannot_resend_an_owner_invitation(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an owner may offer the owner role, so only an owner may send that offer again."""
    _mail_on(test_config, monkeypatch)
    result = _invite(client, master_key_header, email="olga@example.com", role="owner")
    _allow_a_resend_now(client, master_key_header, db_session)
    client.cookies.set(SESSION_COOKIE_NAME, _admin_session(client, master_key_header, db_session))

    resent = client.post(f"{API_ROOT}/organizations/me/member-invitations/{result['invitation']['id']}/resend")

    assert resent.status_code == 400, resent.text


# ---------- the invitee's way in ----------


def test_a_deactivated_invitee_cannot_use_a_link_issued_before_the_deactivation(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="dee@example.com")
    cookie = _session_for(client, "dee@example.com", token)
    identity = db_session.execute(select(User).where(col(User.email) == "dee@example.com")).scalar_one()
    identity.is_active = False
    db_session.commit()

    accept = _accept(client, token, cookie)

    assert accept.status_code == 401, accept.text
    assert "deactivated" not in accept.text
    assert "dee@example.com" not in [one["email"] for one in _members(client, master_key_header)]


def test_a_deployment_that_cannot_deliver_hands_the_invite_link_back_rather_than_claiming_a_send(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invitation it carries reached no mailbox, so it is hand-carried."""
    monkeypatch.setattr(test_config, "mail_transport", "none")
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")

    result = _invite(client, master_key_header, email="undelivered@example.com")

    assert result["accept_link"] is not None


def test_an_address_ending_in_a_dot_is_refused_rather_than_silently_not_mailed(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    refused = _invite_raw(client, master_key_header, email="x@example.test.")

    assert refused.status_code == 400, refused.text


def test_the_invitation_list_answers_the_organizations_own_unanswered_invitations(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    _seed_unanswered_invitation(client, master_key_header, db_session, email="nina@example.com")
    _seed_unanswered_invitation(client, master_key_header, db_session, email="omar@example.com", role="admin")

    page = _list_invitations(client, master_key_header)

    assert page["count"] == 2
    assert [entry["email"] for entry in page["data"]] == ["nina@example.com", "omar@example.com"]
    assert [entry["role"] for entry in page["data"]] == ["member", "admin"]
    assert {entry["state"] for entry in page["data"]} == {"pending"}


def test_the_invitation_list_says_a_resend_is_offered(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    _seed_unanswered_invitation(client, master_key_header, db_session, email="pia@example.com")

    entry = _list_invitations(client, master_key_header)["data"][0]

    assert entry["resend"] == {"available_at": None, "refusal": None}


def test_the_invitation_list_says_a_resend_has_to_wait_and_until_when(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    _seed_unanswered_invitation(
        client,
        master_key_header,
        db_session,
        email="quinn@example.com",
        last_send_requested_at=datetime.now(UTC),
    )

    entry = _list_invitations(client, master_key_header)["data"][0]

    assert entry["resend"]["refusal"] == "too_soon"
    assert datetime.fromisoformat(entry["resend"]["available_at"]) > datetime.now(UTC)


def test_the_invitation_list_counts_every_invitation_and_not_just_the_page(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    for name in ("rosa", "sven", "tara"):
        _seed_unanswered_invitation(client, master_key_header, db_session, email=f"{name}@example.com")

    page = _list_invitations(client, master_key_header, limit=2)

    assert len(page["data"]) == 2
    assert page["count"] == 3


def test_declining_a_link_stops_it_working(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="uma@example.com")

    declined = client.post(f"{API_ROOT}/invitations/decline", json={"token": token})
    assert declined.status_code == 204, declined.text

    again = client.post(f"{API_ROOT}/invitations/decline", json={"token": token})
    assert again.status_code == 404, again.text


def test_a_declined_invitation_is_still_listed_as_pending(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """The organization is told nothing about a decline until the deadline passes."""
    token = _seed_unanswered_invitation(client, master_key_header, db_session, email="vera@example.com")
    assert client.post(f"{API_ROOT}/invitations/decline", json={"token": token}).status_code == 204

    page = _list_invitations(client, master_key_header)

    assert page["count"] == 1
    assert page["data"][0]["state"] == "pending"
