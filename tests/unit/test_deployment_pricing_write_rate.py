"""What a new version written by ``DeploymentPricingService.write_rate`` takes from the version before it."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.pricing import API_ORIGIN, LISTED_ORIGIN, SEED_ORIGIN, ModelPricing
from gateway.repositories.pricing import ModelPricingRepository, OrganizationModelPricingRepository
from gateway.services.pricing import DeploymentPricingService

KEY = "otari:vendor/model"
PAST = datetime.now(UTC) - timedelta(days=1)
LATER = datetime.now(UTC) + timedelta(days=10)
TIER = {"min_input_tokens": 200_000, "input_price_per_million": 9.0}


@pytest_asyncio.fixture
async def uow(tmp_path: Path) -> AsyncIterator[UnitOfWork]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'prices.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(ModelPricing.__table__.create)  # type: ignore[attr-defined]
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        yield UnitOfWork(db)
    await engine.dispose()


def _service(uow: UnitOfWork) -> DeploymentPricingService:
    return DeploymentPricingService(
        uow, pricing=ModelPricingRepository(uow), overrides=OrganizationModelPricingRepository(uow)
    )


async def _stored(uow: UnitOfWork, **given: Any) -> None:
    async with uow:
        ModelPricingRepository(uow).add_version(
            KEY,
            given.pop("effective_at", PAST),
            **{
                "input_price_per_million": Decimal(3),
                "output_price_per_million": Decimal(15),
                "cache_read_price_per_million": None,
                "cache_write_price_per_million": None,
                "pricing_tiers": [],
                "unit": "token",
                "origin": API_ORIGIN,
                **given,
            },
        )


async def _reprice(uow: UnitOfWork, **given: Any) -> ModelPricing:
    return await _service(uow).write_rate(
        KEY, **{"input_price_per_million": 4, "output_price_per_million": 20, "cache_rates": {}, **given}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [API_ORIGIN, LISTED_ORIGIN, SEED_ORIGIN])
async def test_only_an_operators_tiers_outlive_new_base_rates(uow: UnitOfWork, origin: str) -> None:
    """A listing's or a seed's absolute prices would bill over the operator's."""
    flex = {"when": {"service_tier": {"equals": "flex"}}, "price": 1}
    await _stored(
        uow,
        origin=origin,
        pricing_tiers=[TIER],
        rates={
            "text": {
                "input": {
                    "price": 3,
                    "reasoning": 7,
                    "overrides": [{"when": {"context": {"gte": 200_000}}, "price": 9}, flex],
                },
                "output": {"price": 15},
            },
            "audio": {"input": {"price": 40}},
        },
    )

    row = await _reprice(uow)

    operators = origin == API_ORIGIN
    assert row.pricing_tiers == ([TIER] if operators else [])
    given = row.rates["text"]["input"]
    assert given.get("reasoning") == (7 if operators else None)
    assert [o["price"] for o in given.get("overrides", [])] == ([1, 9] if operators else [])
    assert row.rates["audio"] == {"input": {"price": 40}}


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [API_ORIGIN, LISTED_ORIGIN])
async def test_a_video_reprice_stays_on_the_video_price(uow: UnitOfWork, origin: str) -> None:
    await _stored(
        uow,
        origin=origin,
        unit="second",
        input_price_per_million=Decimal(100_000),
        output_price_per_million=Decimal(0),
        rates={"video": {"output": {"price": 0.1, "unit": "second"}}, "web_search": {"price": 10}},
    )

    row = await _reprice(uow, input_price_per_million=200_000, output_price_per_million=0)

    assert row.rates == {
        "video": {"output": {"price": Decimal("0.2"), "unit": "second"}},
        "web_search": {"price": 10},
    }


@pytest.mark.asyncio
async def test_a_change_of_unit_drops_the_old_units_prices(uow: UnitOfWork) -> None:
    await _stored(
        uow,
        unit="second",
        input_price_per_million=Decimal(100_000),
        output_price_per_million=Decimal(0),
        rates={"video": {"output": {"price": 0.1, "unit": "second"}}},
    )

    row = await _reprice(uow, unit="token")

    assert list(row.rates) == ["text"]


@pytest.mark.asyncio
async def test_a_scheduled_version_lends_nothing_to_a_price_written_now(uow: UnitOfWork) -> None:
    await _stored(uow, cache_read_price_per_million=Decimal("0.1"))
    await _stored(
        uow,
        effective_at=LATER,
        unit="request",
        cache_read_price_per_million=Decimal("0.5"),
        pricing_tiers=[TIER],
    )

    row = await _reprice(uow)

    assert (row.unit, row.cache_read_price_per_million, row.pricing_tiers) == ("token", Decimal("0.1"), [])
