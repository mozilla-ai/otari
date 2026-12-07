"""Address-policy refusals precede account lookups and write no tenancy state."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from _mail_support import RecordingTransport, configure_mail
from gateway.api.deps.ports import get_signup_address_port, get_signup_invite_port
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.tenancy import Organization, User, Workspace
from gateway.repositories.tenancy import UserRepository

PASSWORD = "a-real-password"  # pragma: allowlist secret


class AddressPolicy:
    def __init__(self, *, allows: bool) -> None:
        self.allows = allows
        self.seen: list[str] = []

    async def allows_address(self, address: str) -> bool:
        self.seen.append(address)
        return self.allows


class EntitlingInvitation:
    def __init__(self) -> None:
        self.asked = False

    async def allows_an_account(self, token: str, *, claimed_address: str) -> bool:
        self.asked = True
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("invited", [False, True])
async def test_refusal_precedes_lookup_and_writes_nothing(
    client: TestClient,
    async_db: AsyncSession,
    test_config: GatewayConfig,
    master_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
    existing: bool,
    invited: bool,
) -> None:
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "open_signup", True)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    if existing:
        response = client.post(
            f"{API_ROOT}/organizations/me/members",
            json={"email": "ada@example.com", "role": "member"},
            headers=master_key_header,
        )
        assert response.status_code == 201, response.text

    async def counts() -> tuple[int, int, int]:
        users = (await async_db.execute(select(func.count()).select_from(User))).scalar_one()
        organizations = (await async_db.execute(select(func.count()).select_from(Organization))).scalar_one()
        workspaces = (await async_db.execute(select(func.count()).select_from(Workspace))).scalar_one()
        return users, organizations, workspaces

    before = await counts()
    recorded_mail.sent.clear()
    policy = AddressPolicy(allows=False)
    app = client.app
    assert isinstance(app, FastAPI)
    monkeypatch.setitem(app.dependency_overrides, get_signup_address_port, lambda: policy)
    invitation = EntitlingInvitation()
    monkeypatch.setitem(app.dependency_overrides, get_signup_invite_port, lambda: invitation)

    async def unexpected_lookup(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A refused address must not reach the identity lookup")

    monkeypatch.setattr(UserRepository, "get_by_email", unexpected_lookup)
    response = client.post(
        f"{API_ROOT}/auth/signup",
        json={"email": "Ada@Example.com", "password": PASSWORD, "invite": "tok" if invited else None},
    )
    assert response.status_code == 400, response.text
    assert response.json() == {
        "detail": "Try a different email address. This one appears to be temporary.",
        "code": "disposable_email_address",
    }
    assert response.headers["Otari-Error-Code"] == "disposable_email_address"
    assert policy.seen == ["ada@example.com"]
    assert await counts() == before
    assert not invitation.asked
    assert recorded_mail.sent == []


def test_allowing_policy_preserves_open_signup(
    client: TestClient,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    recorded_mail: RecordingTransport,
) -> None:
    configure_mail(monkeypatch, test_config)
    monkeypatch.setattr(test_config, "open_signup", True)
    monkeypatch.setattr(test_config, "public_base_url", "https://otari.example.com")
    policy = AddressPolicy(allows=True)
    app = client.app
    assert isinstance(app, FastAPI)
    monkeypatch.setitem(app.dependency_overrides, get_signup_address_port, lambda: policy)
    response = client.post(f"{API_ROOT}/auth/signup", json={"email": "ada@example.com", "password": PASSWORD})
    assert response.status_code == 200, response.text
    assert policy.seen == ["ada@example.com"]
    assert len(recorded_mail.sent) == 1
