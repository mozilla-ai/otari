"""Writing the rows a member is made of, for a test that needs one before its subject runs.

A test whose subject is something else should not drive an endpoint to get a member, because
that couples the two and the test then fails when the endpoint changes. These functions write
the rows instead.

NOTE: The member holds the address and nothing else, deliberately: no password,
``email_verified_at`` unset and ``email_proven_at`` unset. An address is recorded as proved only
where whoever controls it took part, and nobody does here. Two unset columns are the point rather
than an oversight to fix.

``tests/integration/test_seed_member_helper.py`` holds what is written here against what the
application writes, so neither can drift into a state the other never produces.
"""

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlmodel import col

from gateway.core.config import API_ROOT
from gateway.core.tokens import generate_token, hash_token
from gateway.models.organizations import OrganizationInvitation
from gateway.models.tenancy import OrganizationMember, OrganizationMemberRole
from gateway.models.tenancy import User as TenancyUser
from gateway.models.users import User as AttributionUser
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME
from gateway.services.password_service import hash_password


@dataclass(frozen=True)
class SeededMember:
    """The identity and membership rows one seeded member is made of."""

    user_id: uuid.UUID
    organization_member_id: uuid.UUID


class SeedMember(Protocol):
    """What a member-seeding fixture hands the test that asks for one.

    Named so a call site is checked against the keyword-only signature, which
    ``Callable[..., SeededMember]`` erases.
    """

    def __call__(self, *, email: str, role: OrganizationMemberRole = "member") -> SeededMember: ...


def write_member_rows(
    session: Session,
    *,
    email: str,
    organization_id: uuid.UUID,
    role: OrganizationMemberRole = "member",
) -> SeededMember:
    """Write the three rows a member at ``email`` is made of, and commit.

    NOTE: Rows are written on ``session`` and committed, so a caller holding an open write on the
    organization row elsewhere will block against itself.

    NOTE: Each call mints an identity, so one address may be seeded once per test. Seeding it twice
    is a mistake rather than a case to handle, and is refused.
    """
    address = email.strip().lower()
    # Matched the way the application matches an address, because the unique
    # index is case-sensitive and an exact match would miss a row it holds.
    held = session.scalars(select(TenancyUser).where(func.lower(col(TenancyUser.email)) == address)).first()
    assert held is None, f"{address} already has an identity, so seeding it again would conflict"

    user = TenancyUser(
        email=address,
        full_name=None,
        active_organization_id=organization_id,
        default_organization_id=organization_id,
    )
    session.add(user)
    session.flush()
    membership = OrganizationMember(organization_id=organization_id, user_id=user.id, role=role, status="active")
    session.add(membership)
    # Keys, budgets and usage hang off this row rather than off the identity,
    # and nothing joins the two, so a member without one cannot own a key.
    session.add(AttributionUser(user_id=str(user.id), alias=address))
    session.commit()
    return SeededMember(user_id=user.id, organization_member_id=membership.id)


def operator_organization_id(client: TestClient, headers: dict[str, str]) -> uuid.UUID:
    """The organization the deployment's own key acts in.

    NOTE: The request that resolves it also provisions the tenancy root on a deployment that has
    none, so a caller wanting the operator's organization must ask before setting a dashboard
    session cookie, which outranks the master key and would answer for its own organization.
    """
    response = client.get(f"{API_ROOT}/organizations/me", headers=headers)
    assert response.status_code == 200, response.text
    return uuid.UUID(response.json()["organization"]["id"])


@contextmanager
def opened_session(database_url: str) -> Iterator[Session]:
    """A session on the database at ``database_url``, disposing its engine on the way out.

    For a test that drives an application through its own client and holds no session of its own.
    """
    engine = create_engine(database_url)
    try:
        with sessionmaker(bind=engine)() as session:
            yield session
    finally:
        engine.dispose()


def seed_member_with_a_password(
    session: Session,
    seed_member: "SeedMember",
    *,
    email: str,
    password: str,
    full_name: str | None = None,
    role: OrganizationMemberRole = "member",
) -> SeededMember:
    """Leave a member who can sign in with a password, for a test whose subject is not how they got one.

    Nothing founds an organization for a seeded member, so removing the membership leaves an identity
    holding none.
    """
    seeded = seed_member(email=email, role=role)
    identity = session.get(TenancyUser, seeded.user_id)
    assert identity is not None
    identity.hashed_password = hash_password(password)
    identity.email_verified_at = datetime.now(UTC)
    if full_name is not None:
        identity.full_name = full_name
    session.commit()
    return seeded


def write_invitation_row(
    session: Session,
    *,
    organization_id: uuid.UUID,
    email: str,
    role: OrganizationMemberRole = "member",
    workspace_assignments: Sequence[dict[str, Any]] = (),
) -> str:
    """Write one live invitation to this address, and return its token.

    The row is written here rather than through the endpoint because a deployment that can email keeps
    only the token's hash, so a test driving the endpoint would have no token to answer with. A test
    that needs a deployment which cannot email takes the link the endpoint hands back instead.
    """
    token = generate_token()
    now = datetime.now(UTC)
    session.add(
        OrganizationInvitation(
            organization_id=organization_id,
            email=email,
            role=role,
            token_hash=hash_token(token),
            expires_at=now + timedelta(days=7),
            workspace_assignments=list(workspace_assignments),
            send_count=1,
            last_send_requested_at=now,
        )
    )
    session.commit()
    return token


def session_from_an_invitation(client: TestClient, *, email: str, password: str, token: str) -> str:
    """Make an account at ``email`` from its own invitation, sign it in, and return the session cookie.

    This is the journey the dashboard sends an invitee on. The token proves the address, so the
    account is verified as it is created and no verification email is owed. Accepting is left to the caller,
    because signing in is not joining.

    The client's own cookies are cleared, so a later request speaks for whoever it carries rather than
    for this account.

    NOTE: The caller must have configured a deployment that can email. A link carried by hand proves no
    mailbox, so signup refuses it and no account is made.
    """
    signed_up = client.post(f"{API_ROOT}/auth/signup", json={"email": email, "password": password, "invite": token})
    assert signed_up.status_code == 200, signed_up.text
    assert signed_up.json()["verified"] is True, signed_up.text
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": email, "password": password})
    assert signed_in.status_code == 200, signed_in.text
    cookie: str = signed_in.cookies[SESSION_COOKIE_NAME]
    client.cookies.clear()
    return cookie


def invited_identity_for_the_operator(
    client: TestClient,
    headers: dict[str, str],
    database_url: str,
    *,
    email: str,
) -> str:
    """Leave an unclaimed identity that the operator's organization wants only as an invitee.

    Returns the invitation's id, which the endpoint is driven for. An invitation writes no identity,
    so the member rows are seeded and the membership removed to leave one behind. The invitation is
    then the only reason the deployment lets the address be claimed.
    """
    seeded = seed_member_for_the_operator(client, headers, database_url, email=email)
    removed = client.delete(f"{API_ROOT}/organizations/me/members/{seeded.organization_member_id}", headers=headers)
    assert removed.status_code == 200, removed.text
    invited = client.post(
        f"{API_ROOT}/organizations/me/member-invitations",
        json={"email": email, "role": "member"},
        headers=headers,
    )
    assert invited.status_code == 201, invited.text
    return str(invited.json()["invitation"]["id"])


def seed_member_for_the_operator(
    client: TestClient,
    headers: dict[str, str],
    database_url: str,
    *,
    email: str,
    role: OrganizationMemberRole = "member",
) -> SeededMember:
    """Put a member at ``email`` into the organization the deployment's own key acts in.

    For a test that drives an application through its own client. A test that already holds a
    session on the same database calls :func:`write_member_rows` instead.
    """
    organization_id = operator_organization_id(client, headers)
    with opened_session(database_url) as session:
        return write_member_rows(session, email=email, organization_id=organization_id, role=role)
