"""The signed-in identity reading itself: ``GET /api/v1/auth/profile``.

The membership context (``GET /api/v1/organizations/me``) publishes the same
``caller``, but it 404s for an identity with no active membership. These pin
that the profile read answers for that identity too, and that it matches the
context's ``caller`` wherever both answer.
"""

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from _roster_support import SeededMember, SeedMember, seed_member_with_a_password
from gateway.core.config import API_ROOT

PASSWORD = "correct-horse-battery"  # pragma: allowlist secret


def _member_with_a_password(db_session: Session, seed_member: SeedMember, *, email: str) -> SeededMember:
    """Leave a member who can sign in, with a name to read back."""
    return seed_member_with_a_password(
        db_session, seed_member, email=email, password=PASSWORD, full_name="Grace Hopper"
    )


def test_an_identity_with_no_organization_can_still_read_who_it_is(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session: Session,
    seed_member: SeedMember,
) -> None:
    seeded = _member_with_a_password(db_session, seed_member, email="grace@example.com")
    removed = client.delete(
        f"{API_ROOT}/organizations/me/members/{seeded.organization_member_id}",
        headers=master_key_header,
    )
    assert removed.status_code == 200, removed.text

    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "grace@example.com", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text

    assert client.get(f"{API_ROOT}/organizations/me").status_code == 404
    response = client.get(f"{API_ROOT}/auth/profile")
    assert response.status_code == 200, response.text
    profile = response.json()
    assert profile["email"] == "grace@example.com"
    assert profile["full_name"] == "Grace Hopper"
    assert profile["has_password"] is True
    assert profile["claims_deployment"] is False


def test_the_profile_is_the_caller_the_membership_context_carries(
    client: TestClient,
    db_session: Session,
    seed_member: SeedMember,
) -> None:
    _member_with_a_password(db_session, seed_member, email="grace@example.com")
    signed_in = client.post(f"{API_ROOT}/auth/session", json={"email": "grace@example.com", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text

    context = client.get(f"{API_ROOT}/organizations/me")
    assert context.status_code == 200, context.text
    profile = client.get(f"{API_ROOT}/auth/profile")
    assert profile.status_code == 200, profile.text
    assert profile.json() == context.json()["caller"]


def test_the_profile_needs_a_credential(client: TestClient) -> None:
    assert client.get(f"{API_ROOT}/auth/profile").status_code == 401
