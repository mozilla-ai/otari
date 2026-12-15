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
from gateway.models.tenancy import Invitation, Organization, OrganizationMember, User
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME
from gateway.services.mail import MailEnvelope
from gateway.services.mail.transports import SmtpTransport
from gateway.services.tenancy.organization_service import OrganizationService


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
) -> str:
    """Put one live invitation to the caller's organization in the table the new flow reads.

    Returns its token. Written straight to the table because no route writes that table yet.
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
            send_count=send_count,
            last_send_requested_at=last_send_requested_at if last_send_requested_at else now - timedelta(days=1),
        )
    )
    db_session.commit()
    return token


def _list_invitations(client: TestClient, headers: dict[str, str], **params: int) -> dict[str, Any]:
    response = client.get(f"{API_ROOT}/organizations/me/member-invitations", headers=headers, params=params)
    assert response.status_code == 200, response.text
    page: dict[str, Any] = response.json()
    return page


PASSWORD = "correct-horse-battery"  # pragma: allowlist secret


def _switch(client: TestClient, headers: dict[str, str], organization_id: str) -> None:
    switched = client.post(
        f"{API_ROOT}/organizations/me/switch", json={"organization_id": organization_id}, headers=headers
    )
    assert switched.status_code == 200, switched.text


def _roster_row(client: TestClient, headers: dict[str, str], email: str) -> dict[str, Any]:
    members = client.get(f"{API_ROOT}/organizations/me/members", headers=headers).json()["data"]
    return next(row for row in members if row["email"] == email)


def test_invite_emails_the_accept_link_when_a_transport_is_configured(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other half of the optional-mail design: configured, the message goes out.

    Reads the envelope the transport was handed, so readiness, rendering and the
    off-loaded send all run and only the socket is replaced.
    """
    delivered = _mail_on(test_config, monkeypatch)

    result = _invite(client, master_key_header, email="mailed@example.com")

    assert result["mail_sent"] is True
    # Delivered, so the link went to the mailbox alone and not back to the inviter.
    assert result["accept_link"] is None
    assert [envelope.to for envelope in delivered] == ["mailed@example.com"]
    assert "You're invited to join" in delivered[0].message.text
    # Absolute, because it has to mean something outside a browser.
    assert "https://otari.example.com/accept-invitation#token=" in delivered[0].message.text


def test_invite_is_not_emailed_without_a_public_base_url(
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

    assert result["mail_sent"] is False
    assert result["accept_link"].startswith("/accept-invitation#token=")


def test_invite_lands_invited_with_no_mail_transport_configured(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Without SMTP configured, the invitation is still created and usable, just not emailed."""
    result = _invite(client, master_key_header, email="ada@example.com")

    assert result["status"] == "invited"
    assert result["mail_sent"] is False
    assert "token=" in result["accept_link"]

    row = _roster_row(client, master_key_header, "ada@example.com")
    assert row["status"] == "invited"
    assert row["invitation_id"] == result["invitation_id"]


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
    assert body["email"] == "bob@example.com"
    assert body["role"] == "admin"
    assert body["organization_name"]


def test_accept_activates_the_membership_and_applies_parked_workspace_assignments(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    workspace_id = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["data"][0]["id"]

    result = _invite(
        client,
        master_key_header,
        email="carol@example.com",
        workspace_assignments=[{"workspace_id": workspace_id, "role": "viewer"}],
    )
    token = _token_from(result["accept_link"])

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accept.status_code == 200, accept.text
    assert accept.json()["role"] == "member"

    row = _roster_row(client, master_key_header, "carol@example.com")
    assert row["status"] == "active"
    assert row["invitation_id"] is None  # nothing left to act on once accepted

    workspace_members = client.get(f"{API_ROOT}/workspaces/{workspace_id}/members", headers=master_key_header).json()
    carol = next(m for m in workspace_members["data"] if m["user_id"] == row["user_id"])
    assert carol["role"] == "viewer"
    assert carol["status"] == "active"


def test_accepting_mints_the_attribution_user_so_the_member_can_own_a_key(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """An accepted invitee must be offerable as a key owner.

    Keys, budgets and usage hang off a request-plane row that nothing joins to
    the identity, so an accepted invitee without one is listed but cannot be
    given a key.
    """
    result = _invite(client, master_key_header, email="nadia@example.com")
    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": _token_from(result["accept_link"])})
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
) -> None:
    """Acceptance can arrive days later; the parked workspace ids are re-checked, not trusted.

    Refusing the whole accept over one vanished assignment would be worse than
    the bug it would be guarding against: this is a public, unauthenticated
    endpoint the recipient has no way to retry differently, so the invitation
    would be stuck `pending` forever, and the 404's body would name a
    workspace id to a caller who has only ever held a token. Dropping the
    vanished assignment and applying the rest lets the invitee become an
    active member missing just that one grant, which an operator can restore
    from the workspace roster once they notice.
    """
    created = client.post(f"{API_ROOT}/workspaces", json={"name": "Temporary"}, headers=master_key_header).json()
    kept = client.post(f"{API_ROOT}/workspaces", json={"name": "Kept"}, headers=master_key_header).json()

    result = _invite(
        client,
        master_key_header,
        email="karen@example.com",
        workspace_assignments=[
            {"workspace_id": created["id"], "role": "viewer"},
            {"workspace_id": kept["id"], "role": "viewer"},
        ],
    )
    token = _token_from(result["accept_link"])

    delete = client.delete(f"{API_ROOT}/workspaces/{created['id']}", headers=master_key_header)
    assert delete.status_code == 200, delete.text

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accept.status_code == 200, accept.text

    row = _roster_row(client, master_key_header, "karen@example.com")
    assert row["status"] == "active"

    members = client.get(f"{API_ROOT}/workspaces/{kept['id']}/members", headers=master_key_header).json()
    assert any(member["user_id"] == row["user_id"] for member in members["data"])


def test_accepting_twice_is_refused(client: TestClient, master_key_header: dict[str, str]) -> None:
    result = _invite(client, master_key_header, email="dave@example.com")
    token = _token_from(result["accept_link"])

    first = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    second = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})

    assert first.status_code == 200
    assert second.status_code == 400


def test_accepting_an_unknown_token_is_not_found(client: TestClient) -> None:
    response = client.post(f"{API_ROOT}/invitations/accept", json={"token": "not-a-real-token"})
    assert response.status_code == 404


def test_expired_invitation_cannot_be_accepted(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    result = _invite(client, master_key_header, email="erin@example.com")
    token = _token_from(result["accept_link"])

    invitation = db_session.get(Invitation, uuid.UUID(result["invitation_id"]))
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db_session.add(invitation)
    db_session.commit()

    response = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert response.status_code == 400

    db_session.refresh(invitation)
    assert invitation.status == "expired"


def test_a_shared_link_lets_the_invitee_set_a_password_and_sign_in_without_mail(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """With no mail transport, the link an operator hands over is the whole way in."""
    result = _invite(client, master_key_header, email="grace@example.com")
    assert result["mail_sent"] is False
    token = _token_from(result["accept_link"])

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})
    assert preview.json()["next_step"] == "set_password"

    accept = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": token, "password": PASSWORD, "full_name": "Grace Hopper"},
    )
    assert accept.status_code == 200, accept.text
    assert accept.json()["next_step"] == "sign_in"

    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "grace@example.com", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    row = _roster_row(client, master_key_header, "grace@example.com")
    assert row["status"] == "active"
    assert row["full_name"] == "Grace Hopper"


def test_a_first_password_from_a_link_requires_the_published_terms(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The link is held to the rule signup and a reset claim follow, so it is not a way around the terms."""
    monkeypatch.setattr(test_config, "terms_url", "https://example.com/terms")
    monkeypatch.setattr(test_config, "client_country_header", "CF-IPCountry")
    token = _token_from(_invite(client, master_key_header, email="tess@example.com")["accept_link"])

    refused = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})
    assert refused.status_code == 400, refused.text
    assert "terms" in refused.json()["detail"]
    # Nothing was accepted, so the same link still works once the terms are.
    accepted = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": token, "password": PASSWORD, "terms_accepted": True, "ip_consent": True},
        headers={"CF-IPCountry": "DE"},
    )
    assert accepted.status_code == 200, accepted.text

    invitee = db_session.query(User).filter(col(User.email) == "tess@example.com").one()
    assert invitee.terms_accepted_at is not None
    assert invitee.ip_consented_at is not None
    assert invitee.consent_country == "DE"


def test_a_first_password_from_a_link_records_no_origin_without_ip_consent(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "client_country_header", "CF-IPCountry")
    token = _token_from(_invite(client, master_key_header, email="tess@example.com")["accept_link"])

    accepted = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": token, "password": PASSWORD, "terms_accepted": True},
        headers={"CF-IPCountry": "DE"},
    )
    assert accepted.status_code == 200, accepted.text

    invitee = db_session.query(User).filter(col(User.email) == "tess@example.com").one()
    assert invitee.ip_consented_at is None
    assert (invitee.consent_country, invitee.signup_country) == (None, None)


def test_accepting_without_a_password_still_works_and_sets_none(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    result = _invite(client, master_key_header, email="hedy@example.com")

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": _token_from(result["accept_link"])})

    assert accept.status_code == 200, accept.text
    assert accept.json()["next_step"] == "use_another_way_in"
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "hedy@example.com", "password": PASSWORD})
    assert signed_in.status_code == 401


def test_accepting_without_a_password_still_names_the_invitee(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A name goes on the roster whether or not the same call sets a password."""
    result = _invite(client, master_key_header, email="ada@example.com")

    accept = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": _token_from(result["accept_link"]), "full_name": "  Ada Example  "},
    )

    assert accept.status_code == 200, accept.text
    row = _roster_row(client, master_key_header, "ada@example.com")
    assert row["status"] == "active"
    assert row["full_name"] == "Ada Example"


def test_an_invitee_who_already_has_a_name_keeps_it(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """A name already recorded wins, so accepting a link never renames an identity."""
    result = _invite(client, master_key_header, email="katherine@example.com")
    invitee = db_session.get(
        User, uuid.UUID(_roster_row(client, master_key_header, "katherine@example.com")["user_id"])
    )
    assert invitee is not None
    invitee.full_name = "Katherine Johnson"
    db_session.add(invitee)
    db_session.commit()

    accept = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": _token_from(result["accept_link"]), "full_name": "Someone Else"},
    )

    assert accept.status_code == 200, accept.text
    db_session.refresh(invitee)
    assert invitee.full_name == "Katherine Johnson"


def test_a_name_committed_while_the_link_is_deciding_is_not_overwritten(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signup locks the identity, not the organization, so it can name the invitee mid-accept.

    The empty-name check runs before the claimability rule awaits, so the write that
    follows decides against the row rather than the copy the accept loaded.
    """
    result = _invite(client, master_key_header, email="dorothy@example.com")
    user_id = uuid.UUID(_roster_row(client, master_key_header, "dorothy@example.com")["user_id"])
    deciding = OrganizationService._invitee_is_claimable

    async def decide_after_a_signup_names_her(
        service: OrganizationService, invitee: User | None, organization_id: uuid.UUID
    ) -> bool:
        answer = await deciding(service, invitee, organization_id)
        # What a signup on the same address commits while the accept is deciding.
        signup = db_session.get(User, user_id)
        assert signup is not None
        signup.full_name = "Dorothy Vaughan"
        db_session.add(signup)
        db_session.commit()
        return answer

    monkeypatch.setattr(OrganizationService, "_invitee_is_claimable", decide_after_a_signup_names_her)

    accept = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": _token_from(result["accept_link"]), "full_name": "Someone Else"},
    )

    assert accept.status_code == 200, accept.text
    db_session.expire_all()
    invitee = db_session.get(User, user_id)
    assert invitee is not None
    assert invitee.full_name == "Dorothy Vaughan"


def test_accepting_after_an_unverified_signup_says_the_address_still_needs_verifying(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepting does not verify (whoever signed up may not hold the mailbox), so the page has to say so."""
    result = _invite(client, master_key_header, email="hedy@example.com")
    _mail_on(test_config, monkeypatch)
    signed_up = client.post(f"{API_ROOT}/auth/signup", json={"email": "hedy@example.com", "password": PASSWORD})
    assert signed_up.status_code == 200, signed_up.text

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": _token_from(result["accept_link"])})

    assert accept.status_code == 200, accept.text
    assert accept.json()["next_step"] == "verify_email"
    assert accept.json()["ways_in"] == ["password_reset"]
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "hedy@example.com", "password": PASSWORD})
    assert signed_in.status_code == 403


def test_the_preview_does_not_tell_an_unverified_signup_it_can_sign_in(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A password on an address nobody has verified opens no session, so the page has to offer a way in."""
    result = _invite(client, master_key_header, email="hedy@example.com")
    _mail_on(test_config, monkeypatch)
    signed_up = client.post(f"{API_ROOT}/auth/signup", json={"email": "hedy@example.com", "password": PASSWORD})
    assert signed_up.status_code == 200, signed_up.text

    token = _token_from(result["accept_link"])
    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).json()

    assert (preview["next_step"], preview["ways_in"]) == ("verify_email", ["password_reset"])


def test_an_unverified_signup_is_not_sent_to_a_verification_link_no_mailbox_received(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    """A verification link nobody can receive is no way in, so naming it would strand the invitee.

    The signup happens while mail delivers and the deployment stops delivering afterwards, which is
    the state an operator reaches by changing a setting rather than one signup can create itself.
    """
    result = _invite(client, master_key_header, email="hedy@example.com")
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    signed_up = client.post(f"{API_ROOT}/auth/signup", json={"email": "hedy@example.com", "password": PASSWORD})
    assert signed_up.status_code == 200, signed_up.text
    monkeypatch.setattr(test_config, "mail_transport", "none")

    token = _token_from(result["accept_link"])
    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).json()

    assert (preview["next_step"], preview["ways_in"]) == ("use_another_way_in", [])
    accepted = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accepted.status_code == 200, accepted.text
    assert (accepted.json()["next_step"], accepted.json()["ways_in"]) == ("use_another_way_in", [])


def test_a_forwarded_link_cannot_set_a_password_on_an_address_that_can_already_sign_in(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """A verified address is one someone already signs in to, whether by password or by provider."""
    result = _invite(client, master_key_header, email="ida@example.com")
    token = _token_from(result["accept_link"])
    invitee = db_session.get(User, uuid.UUID(_roster_row(client, master_key_header, "ida@example.com")["user_id"]))
    assert invitee is not None
    invitee.email_verified_at = datetime.now(UTC)
    db_session.add(invitee)
    db_session.commit()

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})
    assert preview.json()["next_step"] == "sign_in"

    refused = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})
    assert refused.status_code == 400, refused.text
    db_session.refresh(invitee)
    assert invitee.hashed_password is None
    # Refused as a whole: the invitation is still there to accept without a password.
    assert _roster_row(client, master_key_header, "ida@example.com")["status"] == "invited"
    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accept.status_code == 200, accept.text
    assert (accept.json()["next_step"], accept.json()["ways_in"]) == ("sign_in", [])


def test_a_link_claim_is_verified_rather_than_proved(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """The inviter holds the link too, so a password chosen through it is the organization's word."""
    result = _invite(client, master_key_header, email="joan@example.com")
    accept = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": _token_from(result["accept_link"]), "password": PASSWORD},
    )
    assert accept.status_code == 200, accept.text

    invitee = db_session.get(User, uuid.UUID(_roster_row(client, master_key_header, "joan@example.com")["user_id"]))
    assert invitee is not None
    db_session.refresh(invitee)
    assert invitee.email_verified_at is not None
    assert invitee.email_proven_at is None


def test_a_link_from_another_organization_cannot_claim_an_address_already_on_a_roster(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    seed_member: SeedMember,
) -> None:
    """Any session can create an organization and invite any address, so its link must not claim one.

    Kay is a member of the deployment's organization and has never signed in. A
    second organization, created by the same caller as anyone could, invites her
    and holds the accept link it gets back: that link must not choose her password.
    """
    kay = seed_member(email="kay@example.com", role="owner")
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Mallory"}, headers=master_key_header)
    assert created.status_code == 201, created.text
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="kay@example.com")["accept_link"])

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})
    assert preview.json()["next_step"] == "use_another_way_in"
    refused = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})
    assert refused.status_code == 400, refused.text

    invitee = db_session.get(User, kay.user_id)
    assert invitee is not None
    db_session.refresh(invitee)
    assert invitee.hashed_password is None
    assert invitee.email_verified_at is None
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "kay@example.com", "password": PASSWORD})
    assert signed_in.status_code == 401
    # Joining without a password still works; it claims nothing, and it cannot name an
    # identity another organization already holds.
    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "full_name": "Mallory's pick"})
    assert accept.status_code == 200, accept.text
    db_session.refresh(invitee)
    assert invitee.full_name is None


def test_an_address_another_organization_only_recorded_cannot_be_invited_until_it_is_proved(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """Pre-claiming: record an address nobody holds yet, then wait for a real organization to invite it.

    Mallory invites a fresh address and chooses its password through her own
    link. The deployment's organization inviting that address later would hand
    Mallory a seat in it, so the invitation is refused until the address is
    proven.
    """
    home = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).json()["organization"]["id"]
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Mallory"}, headers=master_key_header)
    assert created.status_code == 201, created.text
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="lin@example.com")["accept_link"])
    claimed = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})
    assert claimed.status_code == 200, claimed.text
    _switch(client, master_key_header, home)

    refused = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": "lin@example.com", "role": "member"},
        headers=master_key_header,
    )
    assert refused.status_code == 409, refused.text

    # Once the address is proved (a reset by email, a provider sign-in), it is an ordinary identity.
    identity = db_session.query(User).filter(col(User.email) == "lin@example.com").one()
    identity.email_proven_at = identity.email_verified_at
    db_session.add(identity)
    db_session.commit()
    accepted = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": "lin@example.com", "role": "member"},
        headers=master_key_header,
    )
    assert accepted.status_code == 201, accepted.text


def test_a_password_that_breaks_the_policy_is_refused_before_anything_is_accepted(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    result = _invite(client, master_key_header, email="joan@example.com")

    refused = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": _token_from(result["accept_link"]), "password": "short"},
    )

    assert refused.status_code == 400, refused.text
    assert "at least" in refused.json()["detail"]
    assert _roster_row(client, master_key_header, "joan@example.com")["status"] == "invited"


def test_revoke_suspends_the_membership_and_the_token_stops_working(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    result = _invite(client, master_key_header, email="frank@example.com")
    token = _token_from(result["accept_link"])

    revoke = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{result['invitation_id']}",
        headers=master_key_header,
    )
    assert revoke.status_code == 200, revoke.text

    members = client.get(f"{API_ROOT}/organizations/me/members", headers=master_key_header).json()["data"]
    assert not any(row["email"] == "frank@example.com" for row in members)  # suspended, off the roster

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accept.status_code == 400


def test_removing_an_invited_member_directly_also_cancels_the_invitation(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The generic remove path must not leave a still-usable accept link behind.

    `DELETE /me/members/{id}` (not the dedicated revoke endpoint) also
    suspends an `invited` membership, and without also cancelling its
    invitation, accepting it afterwards would silently undo the removal.
    """
    result = _invite(client, master_key_header, email="ivan@example.com")
    token = _token_from(result["accept_link"])

    remove = client.delete(
        f"{API_ROOT}/organizations/me/members/{result['organization_member_id']}",
        headers=master_key_header,
    )
    assert remove.status_code == 200, remove.text

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accept.status_code == 400


def test_an_invited_member_cannot_be_restored(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Accepting is what admits an invitee, so the verb leaves the invitation standing.

    A caller here holds the master key, which is the widest authority a
    deployment has, and the refusal is the same.
    """
    result = _invite(client, master_key_header, email="leo@example.com")
    token = _token_from(result["accept_link"])

    restore = client.post(
        f"{API_ROOT}/organizations/me/members/{result['organization_member_id']}/restore",
        headers=master_key_header,
    )
    assert restore.status_code == 409, restore.text

    assert _roster_row(client, master_key_header, "leo@example.com")["status"] == "invited"
    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accept.status_code == 200, accept.text


def test_a_revoked_invitee_cannot_be_restored(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Withdrawing an offer suspends the membership, and no admin removed it, so it stays out.

    A caller here holds the master key, and the deployment's signup setting
    does not enter into it.
    """
    result = _invite(client, master_key_header, email="iris@example.com")
    revoked = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{result['invitation_id']}",
        headers=master_key_header,
    )
    assert revoked.status_code == 200, revoked.text

    restore = client.post(
        f"{API_ROOT}/organizations/me/members/{result['organization_member_id']}/restore",
        headers=master_key_header,
    )
    assert restore.status_code == 409, restore.text


def test_reinviting_a_revoked_address_revives_the_membership(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    first = _invite(client, master_key_header, email="grace@example.com", role="viewer")
    client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{first['invitation_id']}",
        headers=master_key_header,
    )

    second = _invite(client, master_key_header, email="grace@example.com", role="admin")
    assert second["organization_member_id"] == first["organization_member_id"]
    assert second["role"] == "admin"

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": _token_from(second["accept_link"])})
    assert accept.status_code == 200


def test_inviting_an_address_with_a_live_membership_conflicts(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The message has to say "pending invitation", not "active member": it isn't one yet."""
    _invite(client, master_key_header, email="hank@example.com")

    conflict = _invite_raw(client, master_key_header, email="hank@example.com")
    assert conflict.status_code == 409
    assert "pending invitation" in conflict.text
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
    """Expiry is lazy: a link nobody ever opened must not dead-end every future invite.

    `_resolve_pending_invitation` only flips a `pending` row to `expired` when
    someone presents its token, so an unopened link's own `expires_at` can be
    long past while its stored status still reads `pending`. Without a
    time-based re-check on the invite path (rather than trusting the stored
    status), re-inviting the same address would answer 409 forever, with only
    a revoke-then-invite as the way through.
    """
    first = _invite(client, master_key_header, email="jill@example.com", role="viewer")
    first_token = _token_from(first["accept_link"])

    invitation = db_session.get(Invitation, uuid.UUID(first["invitation_id"]))
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db_session.add(invitation)
    db_session.commit()

    second = _invite(client, master_key_header, email="jill@example.com", role="admin")
    assert second["organization_member_id"] == first["organization_member_id"]
    assert second["role"] == "admin"

    db_session.refresh(invitation)
    assert invitation.status == "expired"

    # The superseded link is dead, not merely redundant.
    stale_accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": first_token})
    assert stale_accept.status_code == 400, stale_accept.text

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": _token_from(second["accept_link"])})
    assert accept.status_code == 200, accept.text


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


def _operator_user_id(client: TestClient, headers: dict[str, str], db_session: Session) -> uuid.UUID:
    """The identity behind the master key, read back through its own membership.

    No route reports the caller's ``user_id`` directly; the membership context
    reports the row that joins them to their organization, and that row is
    where the id lives.
    """
    context = client.get(f"{API_ROOT}/organizations/me", headers=headers)
    assert context.status_code == 200, context.text
    membership = db_session.get(OrganizationMember, uuid.UUID(context.json()["organization_member_id"]))
    assert membership is not None
    return membership.user_id


def _invitation_waiting_on(
    db_session: Session,
    user_id: uuid.UUID,
    *,
    role: str = "member",
    expires_in: timedelta = timedelta(days=7),
) -> tuple[Organization, OrganizationMember, Invitation]:
    """Put a pending invitation in front of ``user_id``, in a second organization.

    Built directly rather than through ``POST /me/member-invitations``, because
    that route invites *somebody else*: the caller already holds an active
    membership in the organization it would write to, and
    ``uq_organization_member_organization_user`` allows them only the one. A
    second organization is the only place this identity can hold an ``invited``
    membership at all, which is also the real shape of the case the inbox
    exists for.
    """
    organization = Organization(name="Second", slug=f"second-{uuid.uuid4().hex[:8]}")
    db_session.add(organization)
    db_session.flush()
    membership = OrganizationMember(
        organization_id=organization.id,
        user_id=user_id,
        role=role,
        status="invited",
    )
    db_session.add(membership)
    db_session.flush()
    invitation = Invitation(
        organization_id=organization.id,
        organization_member_id=membership.id,
        email="operator@example.com",
        token_hash=uuid.uuid4().hex,
        workspace_assignments=[],
        expires_at=datetime.now(UTC) + expires_in,
    )
    db_session.add(invitation)
    db_session.commit()
    return organization, membership, invitation


def test_the_inbox_lists_an_invitation_waiting_on_the_caller(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    organization, membership, invitation = _invitation_waiting_on(
        db_session,
        _operator_user_id(client, master_key_header, db_session),
        role="admin",
    )

    response = client.get(f"{API_ROOT}/organizations/me/pending-memberships", headers=master_key_header)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 1
    (waiting,) = body["data"]
    assert waiting["organization_member_id"] == str(membership.id)
    assert waiting["invitation_id"] == str(invitation.id)
    assert waiting["organization_id"] == str(organization.id)
    assert waiting["organization_name"] == "Second"
    assert waiting["role"] == "admin"


def test_the_inbox_is_the_callers_own_and_not_the_roster_it_administers(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """An invitation the caller *sent* is not one waiting on them."""
    _invite(client, master_key_header, email="someone-else@example.com")

    response = client.get(f"{API_ROOT}/organizations/me/pending-memberships", headers=master_key_header)
    assert response.status_code == 200, response.text
    assert response.json() == {"data": [], "count": 0}


def test_accepting_from_the_inbox_activates_the_membership(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    _, membership, invitation = _invitation_waiting_on(
        db_session,
        _operator_user_id(client, master_key_header, db_session),
    )

    response = client.post(
        f"{API_ROOT}/organizations/me/pending-memberships/{membership.id}/accept",
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    assert response.json() == {"organization_name": "Second", "role": "member"}

    db_session.refresh(membership)
    db_session.refresh(invitation)
    assert membership.status == "active"
    assert invitation.status == "accepted"
    assert (
        client.get(f"{API_ROOT}/organizations/me/pending-memberships", headers=master_key_header).json()["count"] == 0
    )


def test_declining_from_the_inbox_cancels_and_suspends_the_pair(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    _, membership, invitation = _invitation_waiting_on(
        db_session,
        _operator_user_id(client, master_key_header, db_session),
    )

    response = client.post(
        f"{API_ROOT}/organizations/me/pending-memberships/{membership.id}/decline",
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    assert response.json() == {"message": "Invitation declined"}

    db_session.refresh(membership)
    db_session.refresh(invitation)
    assert membership.status == "suspended"
    assert invitation.status == "cancelled"
    assert (
        client.get(f"{API_ROOT}/organizations/me/pending-memberships", headers=master_key_header).json()["count"] == 0
    )


def test_a_lapsed_invitation_is_absent_from_the_inbox_over_http(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """Expiry is lazy, so a row that never had its token presented still reads `pending`."""
    _, membership, _ = _invitation_waiting_on(
        db_session,
        _operator_user_id(client, master_key_header, db_session),
        expires_in=timedelta(hours=-1),
    )

    listed = client.get(f"{API_ROOT}/organizations/me/pending-memberships", headers=master_key_header)
    assert listed.json() == {"data": [], "count": 0}

    refused = client.post(
        f"{API_ROOT}/organizations/me/pending-memberships/{membership.id}/accept",
        headers=master_key_header,
    )
    assert refused.status_code == 400, refused.text


@pytest.mark.parametrize("action", ["accept", "decline"])
def test_an_unknown_pending_membership_is_a_404(
    client: TestClient,
    master_key_header: dict[str, str],
    action: str,
) -> None:
    response = client.post(
        f"{API_ROOT}/organizations/me/pending-memberships/{uuid.uuid4()}/{action}",
        headers=master_key_header,
    )
    assert response.status_code == 404, response.text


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

    assert [row["email"] for row in result["invited"]] == ["one@example.com", "two@example.com"]
    assert all(row["role"] == "admin" and row["mail_sent"] is False for row in result["invited"])
    # Every submitted address is accounted for, the repeat included.
    assert [row["email"] for row in result["failed"]] == ["pending@example.com", "not-an-address", "ONE@example.com"]
    assert "more than once" in result["failed"][2]["detail"]
    assert all(row["detail"] for row in result["failed"])

    # Committed, on the roster, and each link works on its own.
    assert _roster_row(client, master_key_header, "two@example.com")["status"] == "invited"
    accepted = client.post(
        f"{API_ROOT}/invitations/accept",
        json={"token": _token_from(result["invited"][0]["accept_link"])},
    )
    assert accepted.status_code == 200, accepted.text
    placements = _roster_row(client, master_key_header, "one@example.com")
    assert placements["status"] == "active"


def test_bulk_invite_emails_every_address_when_a_transport_is_configured(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)

    result = _bulk_invite(client, master_key_header, [f"mailed{n}@example.com" for n in range(7)])

    assert len(result["invited"]) == 7
    assert result["failed"] == []
    assert all(row["mail_sent"] is True for row in result["invited"])
    assert all(row["accept_link"] is None for row in result["invited"])


def _address_a_first_organization_recorded(db_session: Session, email: str) -> User:
    """An identity a first organization recorded, in the state an invitation link's password leaves.

    Verified, so it can sign in, and never proved, so a second organization may not take it. Built
    directly because the real route to this state is accepting an invitation with a password, which
    the API client cannot reach as the one operator identity. No organization of its own: the refusal
    reads the identity alone, and a second organization row would trip the bootstrap's foreign-tenancy
    guard before the route runs.
    """
    identity = User(email=email)
    db_session.add(identity)
    db_session.commit()
    identity.email_verified_at = datetime.now(UTC)
    identity.email_proven_at = None
    db_session.add(identity)
    db_session.commit()
    return identity


def test_inviting_a_recorded_address_says_who_has_to_prove_it(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """The refusal is about the invited address, so the inviter is told their own account is not at fault."""
    _address_a_first_organization_recorded(db_session, "recorded@example.com")

    response = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": "recorded@example.com", "role": "owner"},
        headers=master_key_header,
    )

    assert response.status_code == 409, response.text
    body = response.json()
    assert body["code"] == "member_address_unproven"
    assert "recorded@example.com" in body["detail"]
    # Read as an instruction about the caller's own account, this refusal sends an admin to reset
    # their password, which is what the wording exists to prevent.
    assert "your own account" in body["detail"]


def test_a_bulk_invite_carries_the_recorded_address_code(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    """A refused address in a batch answers the same code the single invite does, so a client maps one value."""
    _address_a_first_organization_recorded(db_session, "recorded@example.com")

    result = _bulk_invite(client, master_key_header, ["recorded@example.com", "fresh@example.com"])

    assert [row["email"] for row in result["invited"]] == ["fresh@example.com"]
    assert len(result["failed"]) == 1
    assert result["failed"][0]["code"] == "member_address_unproven"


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
    """An admin of the operator's organization, signed in, and its session cookie."""
    result = _invite(client, headers, email="admin@example.com", role="admin")
    accepted = client.post(
        f"{API_ROOT}/invitations/accept", json={"token": _token_from(result["accept_link"]), "password": PASSWORD}
    )
    assert accepted.status_code == 200, accepted.text
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "admin@example.com", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    cookie = signed_in.cookies[SESSION_COOKIE_NAME]
    client.cookies.clear()
    return cookie


def test_a_pending_link_on_a_membership_that_left_invited_is_refused(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """A pending row on a membership that is no longer invited must not be accepted."""
    result = _invite(client, master_key_header, email="sam@example.com")
    membership = db_session.execute(
        select(OrganizationMember).where(col(OrganizationMember.id) == uuid.UUID(result["organization_member_id"]))
    ).scalar_one()
    membership.status = "suspended"
    db_session.commit()

    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": _token_from(result["accept_link"])})

    assert accept.status_code == 400, accept.text
    db_session.refresh(membership)
    assert membership.status == "suspended"


def test_revoking_a_stale_invitation_leaves_an_active_member_active(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    result = _invite(client, master_key_header, email="sam@example.com")
    membership = db_session.execute(
        select(OrganizationMember).where(col(OrganizationMember.id) == uuid.UUID(result["organization_member_id"]))
    ).scalar_one()
    membership.status = "active"
    db_session.commit()

    revoked = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{result['invitation_id']}", headers=master_key_header
    )

    assert revoked.status_code == 200, revoked.text
    assert _roster_row(client, master_key_header, "sam@example.com")["status"] == "active"
    invitation = db_session.get(Invitation, uuid.UUID(result["invitation_id"]))
    assert invitation is not None
    db_session.refresh(invitation)
    assert invitation.status == "cancelled"


def test_a_revoked_invitation_elsewhere_does_not_stop_a_link_setting_a_first_password(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    """Only a live membership in another organization counts for the address."""
    first = _invite(client, master_key_header, email="ada@example.com")
    revoked = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{first['invitation_id']}", headers=master_key_header
    )
    assert revoked.status_code == 200, revoked.text
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Second"}, headers=master_key_header)
    assert created.status_code == 201, created.text
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="ada@example.com")["accept_link"])

    assert client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).json()["next_step"] == "set_password"
    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})
    assert accept.status_code == 200, accept.text


def test_a_refused_first_password_names_the_way_in_this_deployment_offers(
    client: TestClient, master_key_header: dict[str, str], seed_member: SeedMember
) -> None:
    seed_member(email="kay@example.com")
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Mallory"}, headers=master_key_header)
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="kay@example.com")["accept_link"])

    refused = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})

    assert refused.status_code == 400, refused.text
    # No mail and no provider here, so neither is offered as a way in.
    detail = refused.json()["detail"]
    assert "Forgot your password" not in detail
    assert "administers this gateway" in detail


def test_a_refused_first_password_offers_the_provider_and_the_reset_this_deployment_has(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    seed_member: SeedMember,
) -> None:
    seed_member(email="kay@example.com")
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Mallory"}, headers=master_key_header)
    _switch(client, master_key_header, created.json()["id"])
    # Invited while no mail goes out, so the link comes back to share; the ways in are switched on afterwards.
    token = _token_from(_invite(client, master_key_header, email="kay@example.com")["accept_link"])
    _mail_on(test_config, monkeypatch)
    monkeypatch.setattr(test_config, "oauth_google_client_id", "google-id")
    monkeypatch.setattr(test_config, "oauth_google_client_secret", "google-secret")

    refused = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})

    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == (
        "This link cannot set a password for this address. Accept without one, then sign in with Google, "
        'or choose a password with "Forgot your password?" on the sign-in screen.'
    )


def test_an_admin_can_reinvite_an_address_whose_lapsed_invitation_offered_owner(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    result = _invite(client, master_key_header, email="olga@example.com", role="owner")
    client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{result['invitation_id']}", headers=master_key_header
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


def test_an_expired_link_says_expired_every_time(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    result = _invite(client, master_key_header, email="eli@example.com")
    invitation = db_session.get(Invitation, uuid.UUID(result["invitation_id"]))
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db_session.commit()
    token = _token_from(result["accept_link"])

    first = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})
    second = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})

    assert first.status_code == second.status_code == 400
    assert first.json()["detail"] == second.json()["detail"]
    assert "expired" in second.json()["detail"]
    assert "Ask whoever invited you" in second.json()["detail"]


def test_an_unknown_link_answers_in_a_sentence_with_a_next_step(client: TestClient) -> None:
    response = client.post(f"{API_ROOT}/invitations/validate", json={"token": "not-a-real-token"})

    assert response.status_code == 404
    assert response.json()["detail"].startswith("This invitation link is not valid")
    assert "Ask whoever invited you" in response.json()["detail"]


def test_a_deactivated_account_cannot_be_invited(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    seed_member: SeedMember,
) -> None:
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

    assert invited.status_code == 409
    # Refused without the reason: the admin asking may be another tenant's.
    assert invited.json()["detail"] == "dee@example.com cannot hold a membership in this organization"


@pytest.mark.parametrize("name", ["Acme\r\nBcc: x@example.com", "Acme\x07", "Acme\u2028Bcc: x@example.com"])
def test_an_organization_name_with_a_control_character_is_refused(
    client: TestClient, master_key_header: dict[str, str], name: str
) -> None:
    created = client.post(f"{API_ROOT}/organizations", json={"name": name}, headers=master_key_header)
    renamed = client.patch(f"{API_ROOT}/organizations/me", json={"name": name}, headers=master_key_header)

    assert created.status_code == 400, created.text
    assert renamed.status_code == 400, renamed.text


# ---------- invitation mail limits ----------


def _mail_on(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> list[MailEnvelope]:
    """Configure a deployment whose email reaches the invitee, and collect what it delivers.

    Only the socket is replaced, so readiness, rendering and the off-loaded send all run.
    """
    delivered: list[MailEnvelope] = []
    monkeypatch.setattr(test_config, "mail_transport", "smtp")
    monkeypatch.setattr(test_config, "smtp_host", "smtp.example.test")
    monkeypatch.setattr(test_config, "mail_from_email", "otari@example.test")
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    monkeypatch.setattr(SmtpTransport, "deliver", lambda self, envelope: delivered.append(envelope))
    return delivered


def test_an_organization_over_its_invitation_mail_limit_gets_the_links_instead(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh tenant on an open-signup deployment once mailed 300 invitations in two seconds."""
    _mail_on(test_config, monkeypatch)
    monkeypatch.setattr(test_config, "invitation_mail_limit_per_organization", 2)

    result = _bulk_invite(client, master_key_header, ["a@example.com", "b@example.com", "c@example.com"])

    sent = [row for row in result["invited"] if row["mail_sent"]]
    held = [row for row in result["invited"] if not row["mail_sent"]]
    assert len(sent) == 2
    assert len(held) == 1
    # Still invited, with the link to share by hand, and said why.
    assert held[0]["mail_limited"] is True
    assert held[0]["accept_link"].startswith("https://otari.example.com/accept-invitation#token=")
    assert all(row["mail_limited"] is False for row in sent)
    single = _invite(client, master_key_header, email="d@example.com")
    assert single["mail_sent"] is False
    assert single["mail_limited"] is True


def test_revoking_and_reinviting_cannot_flood_one_address(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mail_on(test_config, monkeypatch)
    monkeypatch.setattr(test_config, "invitation_mail_limit_per_address", 2)

    outcomes = []
    for _ in range(3):
        result = _invite(client, master_key_header, email="victim@example.com")
        outcomes.append((result["mail_sent"], result["mail_limited"]))
        revoked = client.delete(
            f"{API_ROOT}/organizations/me/member-invitations/{result['invitation_id']}", headers=master_key_header
        )
        assert revoked.status_code == 200, revoked.text

    assert outcomes == [(True, False), (True, False), (False, True)]


# ---------- reissuing a link ----------


def _reissue(client: TestClient, headers: dict[str, str], invitation_id: str) -> Any:
    return client.post(f"{API_ROOT}/organizations/me/member-invitations/{invitation_id}/reissue", headers=headers)


def test_inviting_an_address_already_invited_says_how_to_send_a_new_link(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _invite(client, master_key_header, email="lost@example.com")

    again = _invite_raw(client, master_key_header, email="lost@example.com")

    assert again.status_code == 409, again.text
    assert "Reissue it" in again.json()["detail"]


def test_reissuing_gives_a_new_link_and_kills_the_old_one(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    """On a deployment with no mail, the link is gone once the invite dialog closes; reissuing gets a new one."""
    first = _invite(client, master_key_header, email="lost@example.com", role="admin")

    reissued = _reissue(client, master_key_header, first["invitation_id"])

    assert reissued.status_code == 200, reissued.text
    body = reissued.json()
    assert body["invitation_id"] == first["invitation_id"]
    assert body["role"] == "admin"
    assert body["mail_sent"] is False
    assert body["accept_link"] != first["accept_link"]
    old = client.post(f"{API_ROOT}/invitations/validate", json={"token": _token_from(first["accept_link"])})
    assert old.status_code == 404, old.text
    accepted = client.post(
        f"{API_ROOT}/invitations/accept", json={"token": _token_from(body["accept_link"]), "password": PASSWORD}
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["role"] == "admin"


def test_reissuing_emails_the_new_link_where_mail_is_configured(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _invite(client, master_key_header, email="lost@example.com")
    _mail_on(test_config, monkeypatch)

    reissued = _reissue(client, master_key_header, first["invitation_id"])

    assert reissued.status_code == 200, reissued.text
    assert reissued.json()["mail_sent"] is True
    assert reissued.json()["accept_link"] is None


def test_an_invitation_that_expired_after_it_was_opened_can_still_be_revoked_or_reissued(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """Opening an expired link records the expiry, and the roster then lost the invitation to act on."""
    first = _invite(client, master_key_header, email="late@example.com")
    invitation = db_session.get(Invitation, uuid.UUID(first["invitation_id"]))
    assert invitation is not None
    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db_session.commit()
    opened = client.post(f"{API_ROOT}/invitations/validate", json={"token": _token_from(first["accept_link"])})
    assert opened.status_code == 400, opened.text

    row = _roster_row(client, master_key_header, "late@example.com")
    assert row["status"] == "invited"
    assert row["invitation_id"] == first["invitation_id"]
    assert datetime.fromisoformat(row["invitation_expires_at"]) < datetime.now(UTC)

    reissued = _reissue(client, master_key_header, first["invitation_id"])
    assert reissued.status_code == 200, reissued.text
    row = _roster_row(client, master_key_header, "late@example.com")
    assert datetime.fromisoformat(row["invitation_expires_at"]) > datetime.now(UTC)

    invitation.expires_at = datetime.now(UTC) - timedelta(hours=1)
    invitation.status = "expired"
    db_session.commit()
    revoked = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{first['invitation_id']}", headers=master_key_header
    )
    assert revoked.status_code == 200, revoked.text
    assert all(row["email"] != "late@example.com" for row in _members(client, master_key_header))


def test_revoking_or_reissuing_a_used_invitation_is_refused_in_the_inviters_words(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    result = _invite(client, master_key_header, email="done@example.com")
    accepted = client.post(f"{API_ROOT}/invitations/accept", json={"token": _token_from(result["accept_link"])})
    assert accepted.status_code == 200, accepted.text

    revoked = client.delete(
        f"{API_ROOT}/organizations/me/member-invitations/{result['invitation_id']}", headers=master_key_header
    )
    reissued = _reissue(client, master_key_header, result["invitation_id"])

    assert revoked.status_code == reissued.status_code == 400
    assert revoked.json()["detail"] == "This invitation was already accepted, so it cannot be revoked or reissued."
    assert "Ask whoever invited you" not in reissued.json()["detail"]


def test_an_admin_cannot_reissue_an_owner_invitation(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    result = _invite(client, master_key_header, email="olga@example.com", role="owner")
    client.cookies.set(SESSION_COOKIE_NAME, _admin_session(client, master_key_header, db_session))

    reissued = client.post(f"{API_ROOT}/organizations/me/member-invitations/{result['invitation_id']}/reissue")

    assert reissued.status_code == 400, reissued.text


# ---------- the invitee's way in ----------


def test_a_deactivated_invitee_cannot_use_a_link_issued_before_the_deactivation(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    result = _invite(client, master_key_header, email="dee@example.com")
    token = _token_from(result["accept_link"])
    identity = db_session.execute(select(User).where(col(User.email) == "dee@example.com")).scalar_one()
    identity.is_active = False
    db_session.commit()

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token})
    accept = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})

    assert preview.status_code == accept.status_code == 400
    # Refused as a link that is no longer valid, without the reason.
    assert "deactivated" not in preview.json()["detail"]
    assert _roster_row(client, master_key_header, "dee@example.com")["status"] == "invited"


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

    assert result["mail_sent"] is False
    assert result["accept_link"] is not None


def test_a_deployment_that_cannot_deliver_offers_no_password_reset_as_a_way_in(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reset link that reaches no mailbox is no way in, so the page must not offer one."""
    _invite(client, master_key_header, email="new@example.com")
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Second"}, headers=master_key_header)
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="new@example.com")["accept_link"])

    monkeypatch.setattr(test_config, "oauth_google_client_id", "google-id")
    monkeypatch.setattr(test_config, "oauth_google_client_secret", "google-secret")
    monkeypatch.setattr(test_config, "mail_transport", "none")
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).json()

    assert (preview["next_step"], preview["ways_in"]) == ("use_another_way_in", ["provider"])


def test_two_organizations_inviting_one_new_address_tell_it_how_to_get_in(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither link may set a password, so the page has to say which way in exists instead."""
    _invite(client, master_key_header, email="new@example.com")
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Second"}, headers=master_key_header)
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="new@example.com")["accept_link"])

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).json()
    assert (preview["next_step"], preview["ways_in"]) == ("use_another_way_in", [])

    monkeypatch.setattr(test_config, "oauth_google_client_id", "google-id")
    monkeypatch.setattr(test_config, "oauth_google_client_secret", "google-secret")
    _mail_on(test_config, monkeypatch)
    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).json()
    assert preview["ways_in"] == ["provider", "password_reset"]

    accepted = client.post(f"{API_ROOT}/invitations/accept", json={"token": token})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["next_step"] == "use_another_way_in"
    assert accepted.json()["ways_in"] == ["provider", "password_reset"]


def test_an_invitee_who_can_already_sign_in_is_told_so(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    first = _invite(client, master_key_header, email="kim@example.com")
    claimed = client.post(
        f"{API_ROOT}/invitations/accept", json={"token": _token_from(first["accept_link"]), "password": PASSWORD}
    )
    assert claimed.json()["next_step"] == "sign_in"
    # Proved since, as a reset by email would, so another organization may invite it.
    identity = db_session.execute(select(User).where(col(User.email) == "kim@example.com")).scalar_one()
    identity.email_proven_at = identity.email_verified_at
    db_session.commit()
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Second"}, headers=master_key_header)
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="kim@example.com")["accept_link"])

    preview = client.post(f"{API_ROOT}/invitations/validate", json={"token": token}).json()

    assert (preview["next_step"], preview["ways_in"]) == ("sign_in", [])


def test_the_refusal_for_an_address_recorded_elsewhere_does_not_mention_the_other_organization(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    home = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).json()["organization"]["id"]
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Mallory"}, headers=master_key_header)
    _switch(client, master_key_header, created.json()["id"])
    token = _token_from(_invite(client, master_key_header, email="lin@example.com")["accept_link"])
    claimed = client.post(f"{API_ROOT}/invitations/accept", json={"token": token, "password": PASSWORD})
    assert claimed.status_code == 200, claimed.text
    _switch(client, master_key_header, home)

    refused = _invite_raw(client, master_key_header, email="lin@example.com")

    assert refused.status_code == 409, refused.text
    assert "organization's invitation" not in refused.json()["detail"]
    assert "another organization" not in refused.json()["detail"]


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
