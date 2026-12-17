"""A legacy provider/model price row does not list the model at a rate settlement does not charge."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.model import Model
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.config import GatewayConfig
from gateway.models.pricing import ModelPricing
from gateway.services.alias_service import reset_alias_cache
from gateway.services.catalog import reset_selector_index
from gateway.services.merged_catalog_service import build_merged_catalog
from gateway.services.pricing_service import reset_pricing_cache, resolve_model_pricing
from gateway.services.selector_index_service import models_by_identity


@pytest.mark.parametrize("discovered", [False, True], ids=["priced only", "discovered"])
def test_legacy_pricing_row_does_not_become_a_second_offering(tmp_path: Path, discovered: bool) -> None:
    async def main() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'legacy.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            now = datetime.now(UTC)
            async with sessions() as session:
                session.add(
                    ModelPricing(
                        model_key="openai/gpt-4o",
                        effective_at=now,
                        input_price_per_million=Decimal("1.00"),
                        output_price_per_million=Decimal("3.00"),
                    )
                )
                session.add(
                    ModelPricing(
                        model_key="openai:gpt-4o",
                        effective_at=now,
                        input_price_per_million=Decimal("2.00"),
                        output_price_per_million=Decimal("6.00"),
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
                assert settled.pricing.input_price_per_million == Decimal("2.00")
                listed = models_by_identity(config, merged.models_dev, list(merged.models.values()))
                row = next(row for row in listed if row.id == "openai/gpt-4o")
                assert row.pricing is not None
                assert row.pricing.input_price_per_million == 2.0
                assert "openai/gpt-4o" not in merged.models
            finally:
                reset_alias_cache()
                reset_selector_index()
                reset_pricing_cache()
        finally:
            await engine.dispose()

    asyncio.run(main())
