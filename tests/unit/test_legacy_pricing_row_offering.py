"""A legacy provider/model price row does not list the model at a rate settlement does not charge."""

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.model import Model
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.config import GatewayConfig
from gateway.models.pricing import OPERATOR_ORIGIN, ModelPricing, OrganizationModelPricing
from gateway.models.tenancy import Organization
from gateway.services.alias_service import reset_alias_cache
from gateway.services.catalog import reset_selector_index
from gateway.services.merged_catalog_service import apply_organization_pricing, build_merged_catalog
from gateway.services.pricing_service import reset_pricing_cache, resolve_model_pricing
from gateway.services.selector_index_service import models_by_identity

NOW = datetime.now(UTC)
PAST = NOW - timedelta(days=1)
LATER = NOW + timedelta(days=10)


@pytest.mark.parametrize("discovered", [False, True], ids=["priced only", "discovered"])
@pytest.mark.parametrize(
    ("rows", "billed"),
    [
        pytest.param({"openai/gpt-4o": (PAST, "1.00"), "openai:gpt-4o": (PAST, "2.00")}, 2.0, id="both in force"),
        pytest.param({"openai/gpt-4o": (PAST, "1.00"), "openai:gpt-4o": (LATER, "99.00")}, 1.0, id="canonical later"),
        pytest.param({"openai/gpt-4o": (PAST, "1.00")}, 1.0, id="legacy only"),
    ],
)
def test_a_model_is_listed_once_at_the_rate_settlement_bills(
    tmp_path: Path, discovered: bool, rows: dict[str, tuple[datetime, str]], billed: float
) -> None:
    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'legacy.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            async with sessions() as session:
                for model_key, (effective_at, price) in rows.items():
                    session.add(
                        ModelPricing(
                            model_key=model_key,
                            effective_at=effective_at,
                            input_price_per_million=Decimal(price),
                            output_price_per_million=Decimal(price),
                        )
                    )
                await session.commit()

            config = GatewayConfig(master_key="k", providers={}, model_discovery=discovered, models_dev_metadata=False)
            discovery = AsyncMock(
                return_value=[("openai", Model(id="gpt-4o", object="model", created=1, owned_by="openai"))]
            )
            reset_alias_cache()
            reset_selector_index()
            reset_pricing_cache()
            try:
                with patch("gateway.services.merged_catalog_service.discover_all_models", discovery):
                    async with sessions() as session:
                        merged = await build_merged_catalog(
                            session,
                            config,
                            auth=(None, True),
                            session_identity=None,
                            model_provider=None,
                            withhold_alias_targets=False,
                        )
                        settled = await resolve_model_pricing(session, "openai", "gpt-4o")
                assert settled is not None
                assert float(settled.pricing.input_price_per_million) == billed
                assert len(merged.models) == 1
                listed = models_by_identity(config, merged.models_dev, list(merged.models.values()))
                row = next(row for row in listed if row.id == "openai/gpt-4o")
                assert row.pricing is not None
                assert row.pricing.input_price_per_million == billed
            finally:
                reset_alias_cache()
                reset_selector_index()
                reset_pricing_cache()
        finally:
            await engine.dispose()

    asyncio.run(main())


def test_a_model_listed_under_its_legacy_spelling_shows_the_organization_override(tmp_path: Path) -> None:
    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'override.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            async with sessions() as session:
                organization = Organization(name="Acme", slug="acme")
                session.add(organization)
                for model_key, effective_at, price in (("openai/gpt-4o", PAST, "1"), ("openai:gpt-4o", LATER, "99")):
                    session.add(
                        ModelPricing(
                            model_key=model_key,
                            effective_at=effective_at,
                            input_price_per_million=Decimal(price),
                            output_price_per_million=Decimal(price),
                        )
                    )
                await session.flush()
                session.add(
                    OrganizationModelPricing(
                        organization_id=organization.id,
                        model_key="openai:gpt-4o",
                        input_price_per_million=Decimal("0.5"),
                        output_price_per_million=Decimal("0.5"),
                        effective_from=PAST,
                        origin=OPERATOR_ORIGIN,
                    )
                )
                await session.commit()
                organization_id = organization.id

            config = GatewayConfig(master_key="k", providers={}, model_discovery=False, models_dev_metadata=False)
            async with sessions() as session:
                merged = await build_merged_catalog(
                    session,
                    config,
                    auth=(None, True),
                    session_identity=None,
                    model_provider=None,
                    withhold_alias_targets=False,
                )
                models = list(merged.models.values())
                await apply_organization_pricing(session, config, models, {}, organization_id)
                settled = await resolve_model_pricing(session, "openai", "gpt-4o", organization_id=organization_id)
            assert settled is not None
            assert settled.pricing.input_price_per_million == Decimal("0.5")
            [model] = models
            assert model.pricing is not None
            assert model.pricing.input_price_per_million == 0.5
        finally:
            await engine.dispose()

    asyncio.run(main())
