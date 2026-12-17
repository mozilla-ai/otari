"""Replaying a rotated-out refresh token ends the whole MCP sign-in, however many rotations ago it was."""

from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.core.unit_of_work import UnitOfWork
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


async def test_a_refresh_token_replayed_after_two_rotations_ends_the_sign_in(session: AsyncSession) -> None:
    organization = Organization(name="Acme", slug="acme")
    session.add(organization)
    await session.flush()
    account = User(email="ada@example.com", active_organization_id=organization.id)
    session.add(account)
    await session.flush()
    session.add(OrganizationMember(organization_id=organization.id, user_id=account.id, role="member", status="active"))
    await session.commit()

    service = await _service(session)
    signed_in = await service.sign_in_client(
        account.id,
        organization_id=organization.id,
        client_id="mcp-test",
        name="Claude Code (MCP)",
        lifetime=timedelta(days=30),
    )
    assert signed_in is not None
    first = await service.renew("mcp-test", signed_in.refresh_token)
    assert first is not None
    second = await service.renew("mcp-test", first.refresh_token)
    assert second is not None

    replayed = await service.renew("mcp-test", signed_in.refresh_token)
    assert replayed is None
    assert await service.renew("mcp-test", second.refresh_token) is None, (
        "replaying an older rotated refresh token left the sign-in alive"
    )
