"""Which addresses the deployment's email blocklist matches, read on SQLite."""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.identity import EmailAssertion, OAuthIdentityLink
from gateway.models.tenancy import User
from gateway.repositories.identity import BlockedEmailRepository, IdentityRepositories
from gateway.services.identity import EmailBlocklist, KeyOwnerBlocklist

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def store() -> AsyncIterator[tuple[UnitOfWork, BlockedEmailRepository]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            yield uow, BlockedEmailRepository(uow)
    finally:
        await engine.dispose()


async def _block(store: tuple[UnitOfWork, BlockedEmailRepository], *patterns: str) -> None:
    uow, repository = store
    async with uow:
        for pattern in patterns:
            await repository.add(pattern=pattern, reason=None, created_by_user_id=uuid.uuid4())


async def test_an_address_is_matched_by_its_own_entry_or_by_an_entry_for_a_domain_above_it(
    store: tuple[UnitOfWork, BlockedEmailRepository],
) -> None:
    await _block(store, "ada@example.com", "blocked.test")
    blocklist = EmailBlocklist(*store)

    matched = await blocklist.blocked_among(
        ["Ada@Example.com", "grace@example.com", "bob@sub.blocked.test", "eve@other.test"]
    )

    assert matched == {"Ada@Example.com", "bob@sub.blocked.test"}


async def test_a_value_with_no_domain_is_never_matched(
    store: tuple[UnitOfWork, BlockedEmailRepository],
) -> None:
    await _block(store, "example.com")
    blocklist = EmailBlocklist(*store)

    assert await blocklist.blocked_among(["not-an-address"]) == set()
    assert await blocklist.blocked_among([]) == set()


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


async def test_a_key_owner_is_matched_by_the_address_of_the_identity_it_names(session: AsyncSession) -> None:
    blocked, unrelated, no_address = User(email="Farmed@Mail.Spam.Example"), User(email="ada@fine.example"), User()
    session.add_all([blocked, unrelated, no_address])
    await session.flush()
    await BlockedEmailRepository(session).add(pattern="spam.example", reason=None, created_by_user_id=uuid.uuid4())
    uow = UnitOfWork(session)
    owners = KeyOwnerBlocklist(uow, IdentityRepositories.on(uow))

    assert await owners.blocks(str(blocked.id)) is True
    assert await owners.blocks(str(unrelated.id)) is False
    assert await owners.blocks(str(no_address.id)) is False


async def test_a_key_owner_reached_through_a_provider_is_matched_by_its_asserted_address(
    session: AsyncSession,
) -> None:
    sso, linked, unlinked = User(), User(email="ada@fine.example"), User()
    session.add_all([sso, linked, unlinked])
    await session.flush()
    session.add_all(
        [
            OAuthIdentityLink(
                provider="google",
                subject="sso-subject",
                user_id=sso.id,
                asserted_email="Ada@Mail.Spam.Example",
                email_assertion=EmailAssertion.VERIFIED,
            ),
            OAuthIdentityLink(
                provider="google",
                subject="linked-subject",
                user_id=linked.id,
                asserted_email="ada@mail.spam.example",
                email_assertion=EmailAssertion.VERIFIED,
            ),
            OAuthIdentityLink(
                provider="google",
                subject="unlinked-subject",
                user_id=unlinked.id,
                asserted_email=None,
                email_assertion=EmailAssertion.UNASSERTED,
            ),
        ]
    )
    await session.flush()
    await BlockedEmailRepository(session).add(pattern="spam.example", reason=None, created_by_user_id=uuid.uuid4())
    uow = UnitOfWork(session)
    owners = KeyOwnerBlocklist(uow, IdentityRepositories.on(uow))

    assert await owners.blocks(str(sso.id)) is True
    assert await owners.blocks(str(linked.id)) is True
    assert await owners.blocks(str(unlinked.id)) is False


async def test_a_key_owner_that_names_no_identity_is_never_matched(session: AsyncSession) -> None:
    await BlockedEmailRepository(session).add(pattern="spam.example", reason=None, created_by_user_id=uuid.uuid4())
    uow = UnitOfWork(session)
    owners = KeyOwnerBlocklist(uow, IdentityRepositories.on(uow))

    assert await owners.blocks("a-service-user") is False
    assert await owners.blocks(str(uuid.uuid4())) is False
    assert await owners.blocks(None) is False
    assert await owners.blocks("") is False
