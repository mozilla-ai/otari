"""The current price page agrees with the rate in force when spellings and dates disagree."""

import asyncio
import tempfile
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401
from gateway.models.pricing import ModelPricing
from gateway.services.pricing_service import current_rates_page, find_model_pricing, rates_in_force


def test_a_scheduled_canonical_rate_does_not_hide_a_legacy_rate_in_force() -> None:
    """A canonical row dated later does not replace the legacy rate that applies today."""

    now = datetime.now(UTC)

    async def scenario(sessions: async_sessionmaker[AsyncSession]) -> None:
        async with sessions() as session:
            session.add(
                ModelPricing(
                    model_key="openai/gpt-4o",
                    effective_at=now - timedelta(days=1),
                    input_price_per_million=Decimal("5"),
                    output_price_per_million=Decimal("5"),
                )
            )
            session.add(
                ModelPricing(
                    model_key="openai:gpt-4o",
                    effective_at=now + timedelta(days=10),
                    input_price_per_million=Decimal("99"),
                    output_price_per_million=Decimal("99"),
                )
            )
            session.add(
                ModelPricing(
                    kind="search",
                    model_key="openai:gpt-4o",
                    effective_at=now - timedelta(days=1),
                    input_price_per_million=Decimal("0"),
                    output_price_per_million=Decimal("0"),
                )
            )
            await session.commit()

            lookup = await find_model_pricing(session, "openai", "gpt-4o", as_of=now)
            assert lookup is not None
            assert lookup.model_key == "openai/gpt-4o"
            assert lookup.input_price_per_million == Decimal("5")

            in_force = await rates_in_force(session, as_of=now, limit=10)
            assert [row.model_key for row in in_force] == ["openai/gpt-4o"]

            rows, count = await current_rates_page(session, skip=0, limit=10, as_of=now)
            # A tool priced under the same name is not a spelling of the model, so it stays listed.
            assert [(row.kind, row.model_key, row.input_price_per_million) for row in rows] == [
                ("model", "openai/gpt-4o", Decimal("5")),
                ("search", "openai:gpt-4o", Decimal("0")),
            ]
            assert count == 2

    async def main(directory: str) -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{directory}/prices.db")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            await scenario(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            await engine.dispose()

    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(main(directory))


def test_a_legacy_slash_key_with_a_colon_in_the_model_is_shadowed_by_its_canonical_twin() -> None:
    """A colon in the model id does not keep a legacy slash key beside its canonical row."""

    now = datetime.now(UTC)
    canonical = "bedrock:anthropic.claude-v2:0"
    legacy = "bedrock/anthropic.claude-v2:0"

    async def scenario(sessions: async_sessionmaker[AsyncSession]) -> None:
        async with sessions() as session:
            session.add(
                ModelPricing(
                    model_key=canonical,
                    effective_at=now - timedelta(days=1),
                    input_price_per_million=Decimal("3"),
                    output_price_per_million=Decimal("3"),
                )
            )
            session.add(
                ModelPricing(
                    model_key=legacy,
                    effective_at=now - timedelta(days=1),
                    input_price_per_million=Decimal("99"),
                    output_price_per_million=Decimal("99"),
                )
            )
            await session.commit()

            lookup = await find_model_pricing(session, "bedrock", "anthropic.claude-v2:0", as_of=now)
            assert lookup is not None
            assert lookup.model_key == canonical
            assert lookup.input_price_per_million == Decimal("3")

            in_force = await rates_in_force(session, as_of=now, limit=10)
            assert [row.model_key for row in in_force] == [canonical]

            rows, count = await current_rates_page(session, skip=0, limit=10, as_of=now)
            assert [row.model_key for row in rows] == [canonical]
            assert count == 1

    async def main(directory: str) -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{directory}/prices.db")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            await scenario(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            await engine.dispose()

    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(main(directory))


def test_a_model_scheduled_under_both_spellings_is_listed_once() -> None:
    """Where neither spelling has taken effect, the page shows the queued canonical row alone."""

    now = datetime.now(UTC)

    async def scenario(sessions: async_sessionmaker[AsyncSession]) -> None:
        async with sessions() as session:
            for model_key, price in (("openai/gpt-4o", "5"), ("openai:gpt-4o", "7")):
                session.add(
                    ModelPricing(
                        model_key=model_key,
                        effective_at=now + timedelta(days=10),
                        input_price_per_million=Decimal(price),
                        output_price_per_million=Decimal(price),
                    )
                )
            await session.commit()

            rows, count = await current_rates_page(session, skip=0, limit=10, as_of=now)
            assert [row.model_key for row in rows] == ["openai:gpt-4o"]
            assert count == 1

    async def main(directory: str) -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{directory}/prices.db")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            await scenario(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            await engine.dispose()

    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(main(directory))
