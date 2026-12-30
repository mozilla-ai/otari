"""A region the database refuses, read off the error rather than its message.

SQLite names the table and its columns in a duplicate key, and names no constraint
at all, so a guard that matches PostgreSQL's index name lets the duplicate through
here. PostgreSQL names that index; `tests/integration/test_hosted_region_conflict.py`
holds that side.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.providers import (
    HostedProviderRegionRepository,
    HostedProviderRepository,
    HostedRegionConflict,
)

pytestmark = pytest.mark.asyncio


@dataclass
class Store:
    """A Unit of Work with one stored provider to hang regions on."""

    uow: UnitOfWork
    provider_id: Any


@pytest_asyncio.fixture
async def store() -> AsyncIterator[Store]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            async with uow:
                provider = await HostedProviderRepository(uow).insert(provider="openai", name="openai")
            yield Store(uow=uow, provider_id=provider.id)
    finally:
        await engine.dispose()


def _regions(store: Store) -> HostedProviderRegionRepository:
    return HostedProviderRegionRepository(store.uow)


async def test_a_duplicate_slug_is_a_conflict(store: Store) -> None:
    async with store.uow:
        await _regions(store).insert(hosted_provider_id=store.provider_id, slug="us", label="United States")

    with pytest.raises(HostedRegionConflict) as raised:
        async with store.uow:
            await _regions(store).insert(hosted_provider_id=store.provider_id, slug="us", label="Again")

    assert raised.value.slug == "us"


async def test_a_refusal_that_is_not_a_duplicate_slug_is_not_a_conflict(store: Store) -> None:
    """A missing required column fails the step as it came rather than reading as a conflict."""
    with pytest.raises(IntegrityError) as raised:
        async with store.uow:
            await _regions(store).insert(hosted_provider_id=store.provider_id, slug="us")

    assert not isinstance(raised.value, HostedRegionConflict)


async def test_locking_providers_leaves_when_they_were_edited(store: Store) -> None:
    """The write that stands in for a lock on SQLite is not an edit."""
    providers = HostedProviderRepository(store.uow)

    async with store.uow:
        await providers.lock(store.provider_id)
        await providers.lock_all()

    async with store.uow:
        [row] = await providers.list_all(fresh=True)
        assert row.updated_at is None
