"""A linked provider sign-in that proves an unproved address erases consent given before the proof."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.identity import EmailAssertion, OAuthIdentityLink, ProviderIdentity
from gateway.models.tenancy import Organization, OrganizationMember, User
from gateway.repositories.identity import IdentityRepositories
from gateway.services.identity import IdentityService
from gateway.services.mail import Mailer
from gateway.services.tenancy import OrganizationService

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            yield db
    finally:
        await engine.dispose()


class _NoPolicy:
    async def resolve(self, external: ProviderIdentity) -> None:
        raise AssertionError("a linked sign-in must not reach the identity provider policy")


class _NoDomainClaims:
    async def get_verified_by_domain(self, domain: str) -> None:
        return None


class _NoBootstrapOperator:
    async def user_id(self) -> None:
        return None


class _NoSignInListener:
    async def account_signed_in(self, account: User) -> None:
        return None


async def test_proving_a_linked_address_erases_earlier_ip_consent(session: AsyncSession) -> None:
    now = datetime.now(UTC)
    organization = Organization(name="Acme", slug="acme")
    session.add(organization)
    await session.flush()
    account = User(
        email="ada@example.com",
        hashed_password="unproved-password-hash",  # pragma: allowlist secret
        active_organization_id=organization.id,
        email_verified_at=now,
        email_proven_at=None,
        ip_consented_at=now,
        consent_ip="203.0.113.9",
        consent_country="DE",
    )
    session.add(account)
    await session.flush()
    account_id = account.id
    session.add(OrganizationMember(organization_id=organization.id, user_id=account.id, role="member", status="active"))
    session.add(
        OAuthIdentityLink(
            provider="google",
            subject="provider-subject",
            user_id=account.id,
            asserted_email="ada@example.com",
            email_assertion=EmailAssertion.VERIFIED,
        )
    )
    await session.commit()

    uow = UnitOfWork(session)
    service = IdentityService(
        uow,
        IdentityRepositories.on(uow),
        identity_provider=_NoPolicy(),
        domain_claims=_NoDomainClaims(),
        organizations=OrganizationService(session, membership_listener=None, uow=uow),
        bootstrap_operator=_NoBootstrapOperator(),
        sign_in_listener=_NoSignInListener(),
        session_ttl_hours=1,
        terms_url=None,
        mailer=Mailer(GatewayConfig(mail_transport="none")),
        open_signup=False,
        password_reset_expiry_hours=2,
    )
    signed_in = await service.sign_in_with_oauth(
        ProviderIdentity(
            provider="google",
            subject="provider-subject",
            email="ada@example.com",
            full_name=None,
            email_verified=EmailAssertion.VERIFIED,
        )
    )
    assert signed_in.password_removed is True

    session.expire_all()
    refreshed = await session.get(User, account_id)
    assert refreshed is not None
    assert (refreshed.ip_consented_at, refreshed.consent_ip, refreshed.consent_country) == (None, None, None), (
        "IP consent stored before the mailbox proof survived the proof"
    )
