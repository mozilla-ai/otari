"""An organization's price override stays on a selector the deployment already prices."""

import asyncio
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.config import GatewayConfig
from gateway.models.pricing import ModelPricing, OrganizationModelPricing
from gateway.models.provider_keys import OrgProviderKey, OrgProviderKeyModel
from gateway.models.tenancy import Organization, Workspace
from gateway.services.catalog import offering_input_rate, reset_selector_index
from gateway.services.selector_index_service import rebuild_selector_index


def test_organization_override_rate_reaches_the_selector_index(tmp_path: Path) -> None:
    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'overrides.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            org_id = uuid.uuid4()
            workspace_id = uuid.uuid4()
            key_id = uuid.uuid4()
            now = datetime.now(UTC)
            async with sessions() as session:
                session.add(Organization(id=org_id, name="Acme", slug="acme"))
                session.add(Workspace(id=workspace_id, organization_id=org_id, name="default"))
                session.add(
                    OrgProviderKey(
                        id=key_id,
                        organization_id=org_id,
                        provider="openai",
                        name="acme-openai",
                        api_base="https://api.example.com/v1",
                    )
                )
                session.add(
                    OrgProviderKeyModel(
                        organization_id=org_id,
                        org_provider_key_id=key_id,
                        model="gpt-4o",
                        enabled=True,
                    )
                )
                session.add(
                    ModelPricing(
                        model_key="openai:gpt-4o",
                        effective_at=now,
                        input_price_per_million=Decimal("2.50"),
                        output_price_per_million=Decimal("10.00"),
                    )
                )
                session.add(
                    OrganizationModelPricing(
                        organization_id=org_id,
                        model_key="openai:gpt-4o",
                        effective_from=now,
                        input_price_per_million=Decimal("1.00"),
                        output_price_per_million=Decimal("4.00"),
                        origin="api",
                    )
                )
                await session.commit()

            config = GatewayConfig(
                master_key="k",
                providers={},
                model_discovery=False,
                models_dev_metadata=False,
            )
            reset_selector_index()
            try:
                async with sessions() as session:
                    await rebuild_selector_index(session, config, model_provider=None)
                assert offering_input_rate("openai:gpt-4o", organization_id=org_id) == 1.0
            finally:
                reset_selector_index()
        finally:
            await engine.dispose()

    asyncio.run(main())
