"""Locking a provider key on SQLite takes the write lock without touching the row."""

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, col

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.models.provider_keys import OrgProviderKey
from gateway.repositories.tenancy import OrgProviderKeyRepository


@pytest.mark.asyncio
async def test_locking_a_key_leaves_its_update_time() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            stamped = datetime(2020, 1, 1, tzinfo=UTC)
            key = OrgProviderKey(
                organization_id=uuid.uuid4(), provider="openai", name="main", encrypted_api_key="x", updated_at=stamped
            )
            db.add(key)
            await db.commit()
            updated = select(col(OrgProviderKey.updated_at))
            before = (await db.execute(updated)).scalar_one()

            assert await OrgProviderKeyRepository(db).lock(key.id) is True
            await db.commit()

            assert (await db.execute(updated)).scalar_one() == before
    finally:
        await engine.dispose()
