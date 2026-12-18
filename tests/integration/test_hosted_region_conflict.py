"""A duplicate region slug on PostgreSQL, where the refusal names the index.

The SQLite half is `tests/unit/test_hosted_regions_repository.py`; the two dialects
name the refusal differently, and the repository reads both from the error itself.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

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
async def store(async_db: AsyncSession) -> AsyncIterator[Store]:
    uow = UnitOfWork(async_db)
    async with uow:
        provider = await HostedProviderRepository(uow).insert(provider="openai", name="openai")
    yield Store(uow=uow, provider_id=provider.id)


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
