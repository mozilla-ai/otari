"""Auto-join over the sign-in routes themselves, not the service beneath them.

`test_organization_domains.py` calls ``DomainAutoJoinListener.join`` directly, which
proves the rule and nothing about the wiring: delete any one of the three call
sites and that suite stays green while the feature dies on that route. These
tests sign in over HTTP instead, once per credential, so a missing call is a
failure rather than a silence.

The shape is the same each time. Ada is a member of the organization the
deployment boots (call it A) because every sign-in route refuses an address no
identity holds. The claim is on a *second* organization (B), so a membership
appearing in B is auto-join's doing and nothing else's, and Ada staying pointed
at A is the "never moves the pointer" rule observed from outside.
"""

import re
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlmodel import col

from _mail_support import RecordingTransport, configure_mail, token_in
from _roster_support import SeedMember
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.tenancy import DOMAIN_VERIFICATION_TXT_PREFIX, OrganizationMember
from gateway.repositories.identity import DashboardSessionRepository
from gateway.services.tenancy import organization_domain_service as domain_service
from gateway.services.tenancy.provisioning_service import DEFAULT_WORKSPACE_NAME

from .webauthn_helpers import SoftwareAuthenticator, challenge_of

ORIGIN = "http://testserver"
RP_ID = "testserver"
PASSWORD = "a-real-password"  # pragma: allowlist secret
ADDRESS = "ada@acme.example"
DOMAIN = "acme.example"

_TOKEN_IN_LINK = re.compile(r"token=([\w-]+)")


@pytest.fixture
def mail_configured(
    test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch, recorded_mail: RecordingTransport
) -> None:
    """What ``POST /api/v1/auth/signup`` needs before it will send anything.

    Both settings, because the route refuses on either alone: the transport
    decides whether mail can go out and ``public_base_url`` is what the verify
    link is built from. ORIGIN rather than any old URL, so the same fixture
    serves the passkey test, whose relying party has to be the host TestClient
    answers on.
    """
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "public_base_url", ORIGIN)


@pytest.fixture
def claiming_organization(
    client: TestClient,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    """A *second* organization that has claimed and proven ``DOMAIN``. Returns its id.

    The operator is switched back to the organization the deployment booted
    before this returns, so the rest of the test reads the booted organization
    rather than Beta.

    NOTE: This does not decide where a seeded member lands. ``seed_member``
    resolves the operator's organization once at its own setup, so the member
    goes there whatever the pointer says afterwards.
    """
    home = _active_organization(client, master_key_header)
    created = client.post(f"{API_ROOT}/organizations", json={"name": "Beta"}, headers=master_key_header)
    assert created.status_code == 201, created.text
    beta = str(created.json()["id"])
    assert beta != home

    _switch_to(client, master_key_header, beta)
    claim = client.post(f"{API_ROOT}/organizations/me/domains", json={"domain": DOMAIN}, headers=master_key_header)
    assert claim.status_code == 201, claim.text
    record = claim.json()["verification_record"]
    assert record.startswith(DOMAIN_VERIFICATION_TXT_PREFIX)

    async def _resolve(domain: str) -> list[str]:
        return [record] if domain == DOMAIN else []

    monkeypatch.setattr(domain_service, "resolve_txt_records", _resolve)
    verified = client.post(
        f"{API_ROOT}/organizations/me/domains/{claim.json()['id']}/verify",
        headers=master_key_header,
    )
    assert verified.status_code == 200, verified.text
    assert verified.json()["verified_at"] is not None

    _switch_to(client, master_key_header, home)
    assert _active_organization(client, master_key_header) == home
    return beta


def _active_organization(client: TestClient, master_key_header: dict[str, str]) -> str:
    response = client.get(f"{API_ROOT}/organizations/me", headers=master_key_header)
    assert response.status_code == 200, response.text
    return str(response.json()["organization"]["id"])


def _switch_to(client: TestClient, master_key_header: dict[str, str], organization_id: str) -> None:
    response = client.post(
        f"{API_ROOT}/organizations/me/switch",
        json={"organization_id": organization_id},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text


def _seeded_identity(
    client: TestClient,
    master_key_header: dict[str, str],
    seed_member: SeedMember,
    *,
    not_in: str,
) -> str:
    """Put ADDRESS into the operator's own organization, and answer with its identity id.

    A member written into the claiming organization would be the very membership
    these tests exist to observe auto-join creating, so ``not_in`` guards
    against it.

    NOTE: The guard reads the operator's pointer, which ``seed_member`` does
    not consult, so it proves the fixtures ran in the expected order rather
    than where the member landed. Asserting the membership's own organization
    would be the stronger check and needs a session this helper does not hold.
    """
    assert _active_organization(client, master_key_header) != not_in
    return str(seed_member(email=ADDRESS).user_id)


def _claim_password(
    client: TestClient,
    recorded_mail: RecordingTransport,
) -> None:
    """Sign up on the rostered address and verify it, so a password sign-in works."""
    signed_up = client.post(f"{API_ROOT}/auth/signup", json={"email": ADDRESS, "password": PASSWORD})
    assert signed_up.status_code == 200, signed_up.text
    token = token_in(recorded_mail.last)
    assert client.post(f"{API_ROOT}/auth/verify-email", json={"token": token, "password": PASSWORD}).status_code == 200


def _memberships(client: TestClient) -> list[dict[str, Any]]:
    """The organizations the currently-signed-in caller belongs to."""
    response = client.get(f"{API_ROOT}/organizations/me/memberships")
    assert response.status_code == 200, response.text
    data: list[dict[str, Any]] = response.json()["data"]
    return data


def _assert_joined(client: TestClient, signed_in: Any, *, beta: str, home: str) -> None:
    """Assert the sign-in is what produced the membership in ``beta``, and a workspace to work in.

    ``home`` is asserted to be a different organization, so a regression that
    put Ada into the claiming organization by some other route (the fixture
    leaving the operator switched into it, say) fails here rather than passing
    vacuously.

    The workspace is read last, because reaching it means switching Ada into the
    claiming organization: ``GET /workspaces`` answers for the caller's active
    organization, and for a plain member it lists only the workspaces they belong
    to, which is what makes it an assertion about membership. Switching after the
    pointer assertion leaves that assertion reading the sign-in's own answer.
    """
    assert beta != home
    assert signed_in.status_code == 200, signed_in.text
    joined = {row["organization"]["id"] for row in _memberships(client)}
    assert beta in joined, f"auto-join did not run on this route; memberships were {joined}"
    # The pointer is untouched: auto-join adds a membership, it does not decide
    # where the caller lands.
    assert signed_in.json()["active_organization_id"] == home

    switched = client.post(f"{API_ROOT}/organizations/me/switch", json={"organization_id": beta})
    assert switched.status_code == 200, switched.text
    workspaces = client.get(f"{API_ROOT}/workspaces")
    assert workspaces.status_code == 200, workspaces.text
    granted = [row["name"] for row in workspaces.json()["data"]]
    assert granted == [DEFAULT_WORKSPACE_NAME], f"the admission granted no workspace; saw {granted}"


def test_a_password_sign_in_joins_the_organization_that_proved_the_domain(
    client: TestClient,
    master_key_header: dict[str, str],
    mail_configured: None,
    claiming_organization: str,
    recorded_mail: RecordingTransport,
    seed_member: SeedMember,
) -> None:
    home = _active_organization(client, master_key_header)
    _seeded_identity(client, master_key_header, seed_member, not_in=claiming_organization)
    _claim_password(client, recorded_mail)
    client.cookies.clear()

    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": ADDRESS, "password": PASSWORD})

    _assert_joined(client, signed_in, beta=claiming_organization, home=home)


def test_an_address_claimed_through_an_invitation_link_does_not_auto_join(
    client: TestClient,
    master_key_header: dict[str, str],
    claiming_organization: str,
) -> None:
    """A link claim is the inviting organization recording the address, which any organization can do.

    Otherwise an admin anywhere could invite ``anyone@acme.example``, choose its
    password through the link they were handed back, and sign in to the
    organization that proved ``acme.example``.
    """
    invited = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": ADDRESS, "role": "member"},
        headers=master_key_header,
    )
    assert invited.status_code == 201, invited.text
    token = _TOKEN_IN_LINK.search(invited.json()["accept_link"])
    assert token
    accepted = client.post(f"{API_ROOT}/invitations/accept", json={"token": token.group(1), "password": PASSWORD})
    assert accepted.status_code == 200, accepted.text
    client.cookies.clear()

    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": ADDRESS, "password": PASSWORD})

    assert signed_in.status_code == 200, signed_in.text
    joined = {row["organization"]["id"] for row in _memberships(client)}
    assert claiming_organization not in joined


def test_an_oauth_sign_in_joins_the_organization_that_proved_the_domain(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    claiming_organization: str,
    seed_member: SeedMember,
) -> None:
    from gateway.models.identity import EmailAssertion, ProviderIdentity

    # An OAuth redirect URI must be https or a loopback address.
    monkeypatch.setattr(test_config, "public_base_url", "https://testserver")
    monkeypatch.setattr(test_config, "oauth_google_client_id", "google-id")
    monkeypatch.setattr(test_config, "oauth_google_client_secret", "google-secret")

    async def _exchange(
        _config: GatewayConfig, provider: str, *, code: str, state: str, browser_token: str | None, db: Any
    ) -> ProviderIdentity:
        return ProviderIdentity(
            provider=provider,
            subject="ada-subject",
            email=ADDRESS,
            full_name="Ada",
            email_verified=EmailAssertion.VERIFIED,
        )

    monkeypatch.setattr("gateway.api.routes.auth_oauth.exchange_code", _exchange)
    home = _active_organization(client, master_key_header)
    _seeded_identity(client, master_key_header, seed_member, not_in=claiming_organization)
    client.cookies.clear()

    signed_in = client.post(f"{API_ROOT}/auth/oauth/google/callback", json={"code": "the-code", "state": "s"})

    _assert_joined(client, signed_in, beta=claiming_organization, home=home)


def test_a_passkey_sign_in_joins_the_organization_that_proved_the_domain(
    client: TestClient,
    master_key_header: dict[str, str],
    mail_configured: None,
    claiming_organization: str,
    recorded_mail: RecordingTransport,
    seed_member: SeedMember,
) -> None:
    home = _active_organization(client, master_key_header)
    _seeded_identity(client, master_key_header, seed_member, not_in=claiming_organization)
    _claim_password(client, recorded_mail)
    client.cookies.clear()

    # Ada registers a passkey against her own session, then signs in with it
    # alone: the passkey route is the one under test, not the password.
    assert client.post(f"{API_ROOT}/auth/session", json={"email": ADDRESS, "password": PASSWORD}).status_code == 200
    authenticator = SoftwareAuthenticator(rp_id=RP_ID, origin=ORIGIN)
    options = client.post(f"{API_ROOT}/auth/webauthn/register/options")
    assert options.status_code == 200, options.text
    registered = client.post(
        f"{API_ROOT}/auth/webauthn/register",
        json={"credential": authenticator.register(challenge_of(options.json()))},
    )
    assert registered.status_code == 201, registered.text
    client.cookies.clear()

    challenge = client.post(f"{API_ROOT}/auth/webauthn/authenticate/options")
    assert challenge.status_code == 200, challenge.text
    signed_in = client.post(
        f"{API_ROOT}/auth/webauthn/authenticate",
        json={"credential": authenticator.authenticate(challenge_of(challenge.json()))},
    )

    _assert_joined(client, signed_in, beta=claiming_organization, home=home)


def test_a_membership_does_not_survive_a_sign_in_that_fails_after_it_is_staged(
    client: TestClient,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    test_db: Session,
    mail_configured: None,
    claiming_organization: str,
    recorded_mail: RecordingTransport,
    seed_member: SeedMember,
) -> None:
    """The transactional claim, which nothing else exercises.

    Auto-join stages the membership and the sign-in commits it. If the session
    row fails after that, the membership has to go with it: a caller who was
    told their sign-in failed must not have quietly gained access to a tenant.
    """
    user_id = _seeded_identity(client, master_key_header, seed_member, not_in=claiming_organization)
    _claim_password(client, recorded_mail)
    client.cookies.clear()

    # Fails the first attempt only, rather than patching and then calling
    # ``monkeypatch.undo()``: undo is all-or-nothing across the fixture, so it
    # would also unwind the mail settings and the stubbed resolver this test is
    # standing on.
    attempts = {"count": 0}

    add_session = DashboardSessionRepository.add

    async def _fails_once(self: DashboardSessionRepository, **kwargs: Any) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise SQLAlchemyError("the session row could not be written")
        await add_session(self, **kwargs)

    monkeypatch.setattr(DashboardSessionRepository, "add", _fails_once)
    refused = client.post(f"{API_ROOT}/auth/session", json={"email": ADDRESS, "password": PASSWORD})
    assert refused.status_code == 500, refused.text

    # Read on a connection of its own, so what is asserted is what committed
    # rather than anything the request's own session still held.
    stranded = (
        test_db.execute(
            select(OrganizationMember).where(
                col(OrganizationMember.user_id) == uuid.UUID(user_id),
                col(OrganizationMember.organization_id) == uuid.UUID(claiming_organization),
            )
        )
        .scalars()
        .all()
    )
    assert list(stranded) == [], "the failed sign-in left a membership behind"

    # And the same sign-in, once it can complete, does create it: the assertion
    # above is about the rollback, not about auto-join being broken here.
    healthy = client.post(f"{API_ROOT}/auth/session", json={"email": ADDRESS, "password": PASSWORD})
    assert healthy.status_code == 200, healthy.text
    assert claiming_organization in {row["organization"]["id"] for row in _memberships(client)}
