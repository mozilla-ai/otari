"""Catalog cleanup spares a pricing override a live slugged provider key still serves."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
import pytest_asyncio
from any_llm.types.model import Model
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.api.deps import build_hosted_provider_service
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.pricing import ModelPricing, OrganizationModelPricing
from gateway.models.provider_keys import OrgProviderKey
from gateway.models.providers import HostedProvider, HostedProviderModel
from gateway.models.tenancy import Organization
from gateway.services.model_discovery_service import ProviderDiscovery

pytestmark = pytest.mark.asyncio

_DIAL = "gateway.services.providers._hosted_provider_service.test_provider_credentials"


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as open_session:
            yield open_session
    finally:
        await engine.dispose()


async def test_cleanup_keeps_an_override_served_by_a_live_slugged_key(
    session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _dial(impl_name: str, **_: object) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id="gpt-4o", object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr(_DIAL, _dial)

    organization = Organization(name="Acme", slug="acme")
    session.add(organization)
    await session.flush()

    session.add_all(
        [
            HostedProvider(name="openai", provider="openai", enabled=True),
            HostedProviderModel(provider="openai", model="gpt-4o", enabled=True),
            # The deployment still prices the slugged key's model, so the sweep classifies that
            # row as removed. The override stays while the key is live.
            ModelPricing(
                model_key="synthetic:model",
                effective_at=datetime(2026, 1, 1, tzinfo=UTC),
                input_price_per_million=Decimal("1"),
                output_price_per_million=Decimal("2"),
                pricing_tiers=[],
                unit="token",
                origin="config",
            ),
            OrgProviderKey(
                organization_id=organization.id,
                provider="openai",
                name="Synthetic",
                slug="synthetic",
                encrypted_api_key="sealed",
                last4="1234",
            ),
        ]
    )
    override = OrganizationModelPricing(
        organization_id=organization.id,
        model_key="synthetic:model",
        input_price_per_million=Decimal("1"),
        output_price_per_million=Decimal("2"),
        pricing_tiers=[],
        unit="token",
        origin="api",
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
    )
    session.add(override)
    await session.commit()

    service = build_hosted_provider_service(UnitOfWork(session), config=GatewayConfig())
    result = await service.refresh_catalog(apply=True, remove=True)

    remaining = (
        await session.execute(select(OrganizationModelPricing).where(OrganizationModelPricing.id == override.id))
    ).scalar_one_or_none()
    assert remaining is not None, "the live slugged key still serves this model, so its override must stay"
    assert result.removed_override_rows == 0
