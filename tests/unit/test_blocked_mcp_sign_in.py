"""An MCP sign-in must not mint a usable access token for a blocked account."""

import uuid
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.identity import BlockedEmail
from gateway.models.tenancy import Organization, OrganizationMember, User
from gateway.repositories.identity import (
    BlockedEmailRepository,
    DashboardSessionRepository,
    PersonalAccessTokenRepository,
)
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.identity import EmailBlocklist, PersonalAccessTokenService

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


async def _service(session: AsyncSession) -> PersonalAccessTokenService:
    uow = UnitOfWork(session)
    return PersonalAccessTokenService(
        uow,
        PersonalAccessTokenRepository(uow),
        UserRepository(uow),
        DashboardSessionRepository(uow),
        OrganizationMemberRepository(uow),
        EmailBlocklist(uow, BlockedEmailRepository(uow)),
    )


async def test_a_blocked_account_cannot_obtain_a_working_mcp_access_token(session: AsyncSession) -> None:
    organization = Organization(name="Acme", slug="acme")
    session.add(organization)
    await session.flush()
    account = User(email="ada@spam.example", active_organization_id=organization.id)
    session.add(account)
    await session.flush()
    session.add(OrganizationMember(organization_id=organization.id, user_id=account.id, role="member", status="active"))
    session.add(BlockedEmail(pattern="spam.example", reason=None, created_by_user_id=uuid.uuid4()))
    await session.commit()

    service = await _service(session)
    signed_in = await service.sign_in_client(
        account.id,
        organization_id=organization.id,
        client_id="mcp-test",
        name="Claude Code (MCP)",
        lifetime=timedelta(days=1),
    )

    assert signed_in is None or await service.authenticate(signed_in.access_token) is None, (
        "a blocked account was given an MCP access token that authenticates"
    )
