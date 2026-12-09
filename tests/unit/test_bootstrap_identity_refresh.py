"""The bootstrap identity is read past the session's identity map.

``load_bootstrap_identity`` refreshes the marker with ``populate_existing`` so a
handover committed after this session first read it is seen. The identity behind
it was resolved with ``db.get``, which answers from the identity map, and the
session factory sets ``expire_on_commit=False``. A session that loaded the
operator before another request gave it a password therefore kept reading
``hashed_password = None``, which is what decides whether the master key is still
a dashboard login.
"""

import hashlib
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, col

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.models.platform import BOOTSTRAP_IDENTITY_KEY, RuntimeSetting
from gateway.models.tenancy import User
from gateway.services.tenancy.provisioning_service import load_bootstrap_identity
from gateway.services.tenancy.user_service import operator_has_password

pytestmark = pytest.mark.asyncio

_PASSWORD_HASH = "sha256:" + hashlib.sha256(b"claimed").hexdigest()


@pytest_asyncio.fixture
async def sessions() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def test_a_session_holding_the_unclaimed_operator_sees_a_password_another_request_set(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as setup:
        operator = User()
        setup.add(operator)
        await setup.flush()
        setup.add(RuntimeSetting(key=BOOTSTRAP_IDENTITY_KEY, value=str(operator.id)))
        await setup.commit()
        operator_id = operator.id

    async with sessions() as db:
        loaded = await load_bootstrap_identity(db)
        assert loaded is not None and loaded.id == operator_id
        assert await operator_has_password(db) is False

        async with sessions() as claiming:
            await claiming.execute(
                update(User).where(col(User.id) == operator_id).values(hashed_password=_PASSWORD_HASH)
            )
            await claiming.commit()

        assert await operator_has_password(db) is True
