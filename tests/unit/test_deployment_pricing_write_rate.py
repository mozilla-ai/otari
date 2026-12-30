"""What a new version of a price keeps from the version before it, written through either route:
``POST /pricing`` or the hosted ``PATCH`` behind ``DeploymentPricingService.write_rate``.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from gateway.api.routes.pricing import SetPricingRequest, set_pricing
from gateway.core.config import GatewayConfig
from gateway.core.metered_pricing import billable_usage
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.pricing import (
    API_ORIGIN,
    LISTED_ORIGIN,
    SEED_ORIGIN,
    ModelPricing,
    OrganizationModelPricing,
)
from gateway.repositories.pricing import ModelPricingRepository, OrganizationModelPricingRepository
from gateway.services.pricing import DeploymentPricingService, PriceFacts, price_usage
from gateway.services.pricing._slot_pricing import search_rate
from gateway.services.pricing._video_pricing import price_video
from gateway.services.pricing_service import is_free_pricing, price_in_effect
from gateway.types.price_unit import PriceUnit

KEY = "otari:vendor/model"
PAST = datetime.now(UTC) - timedelta(days=1)
LATER = datetime.now(UTC) + timedelta(days=10)
TIER = {"min_input_tokens": 200_000, "input_price_per_million": 9.0}
FLEX = {"service_tier": {"equals": "flex"}}
ROUTES = ["post", "patch"]
CACHE_FIELDS = ("cache_read_price_per_million", "cache_write_price_per_million")
NO_CACHE: dict[str, Any] = dict.fromkeys(CACHE_FIELDS)

# A token price with every detail a write can leave unsaid.
EVERY_DETAIL: dict[str, Any] = {
    "cache_read_price_per_million": Decimal("0.3"),
    "cache_write_price_per_million": Decimal("3.75"),
    "pricing_tiers": [TIER],
    "rates": {
        "text": {
            "input": {
                "price": 3,
                "reasoning": 7,
                "cache": {"read": 0.3, "write": 3.75},
                "overrides": [{"when": {"context": {"gte": 200_000}}, "price": 9}, {"when": FLEX, "price": 1}],
            },
            "output": {"price": 15},
        },
        "image": {"input": {"price": 2, "unit": "hour"}},
        "audio": {"input": {"price": 40}},
        "video": {"output": {"price": 0.1, "unit": "second"}},
        "web_search": {"price": 10},
        "multipliers": [{"when": FLEX, "factor": 0.5}],
    },
}


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'prices.db'}")
    async with engine.begin() as conn:
        for model in (ModelPricing, OrganizationModelPricing):
            await conn.run_sync(model.__table__.create)  # type: ignore[attr-defined]
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


async def _stored(db: AsyncSession, **given: Any) -> None:
    db.add(
        ModelPricing(
            model_key=KEY,
            **{
                "effective_at": PAST,
                "input_price_per_million": Decimal(3),
                "output_price_per_million": Decimal(15),
                "unit": "token",
                "origin": API_ORIGIN,
                **given,
            },
        )
    )
    await db.commit()


async def _reprice(
    db: AsyncSession, route: str, *, price: float = 4, output: float = 20, unit: PriceUnit = "token", **said: Any
) -> ModelPricing:
    """Write a new pair and only what ``said`` names, and answer the version then in force.

    The ``column`` route moves the two columns of the stored row and says nothing about its block.
    """
    if route == "column":
        stored = await price_in_effect(db, [KEY], datetime.now(UTC))
        assert stored is not None
        stored.input_price_per_million, stored.output_price_per_million = Decimal(price), Decimal(output)
        stored.origin = API_ORIGIN
        await db.commit()
    elif route == "post":
        request = SetPricingRequest(
            model_key=KEY, input_price_per_million=price, output_price_per_million=output, unit=unit, **said
        )
        await set_pricing(request, db, GatewayConfig(master_key="k", providers={}))
    else:
        uow = UnitOfWork(db)
        service = DeploymentPricingService(
            uow, pricing=ModelPricingRepository(uow), overrides=OrganizationModelPricingRepository(uow)
        )
        await service.write_rate(
            KEY, input_price_per_million=price, output_price_per_million=output, cache_rates=said, unit=unit
        )
    row = await price_in_effect(db, [KEY], datetime.now(UTC))
    assert row is not None
    await db.refresh(row)
    return row


async def _patched_without_a_unit(db: AsyncSession, price: float) -> ModelPricing:
    uow = UnitOfWork(db)
    service = DeploymentPricingService(
        uow, pricing=ModelPricingRepository(uow), overrides=OrganizationModelPricingRepository(uow)
    )
    await service.write_rate(KEY, input_price_per_million=price, output_price_per_million=0, cache_rates={})
    row = await price_in_effect(db, [KEY], datetime.now(UTC))
    assert row is not None
    await db.refresh(row)
    return row


def _details(row: ModelPricing) -> set[str]:
    text = row.rates.get("text", {}).get("input", {})
    found = {
        "tiers": bool(row.pricing_tiers),
        "cache read": row.cache_read_price_per_million is not None,
        "cache write": row.cache_write_price_per_million is not None,
        "reasoning": "reasoning" in text,
        "multipliers": "multipliers" in row.rates,
        "audio": "audio" in row.rates,
        "video": "video" in row.rates,
        "web search": "web_search" in row.rates,
        "unknown unit": "image" in row.rates,
    }
    return {name for name, there in found.items() if there}


CACHE = {"cache read", "cache write"}
ALL = {"tiers", "reasoning", "multipliers", "audio", "video", "web search", "unknown unit"} | CACHE
# What each route keeps of a price nobody chose, in the same unit.
UNCHOSEN = {"post": CACHE | {"tiers"}, "patch": CACHE}
NOTHING: dict[str, set[str]] = {"post": set(), "patch": set()}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("origin", "unit", "kept"),
    [
        pytest.param(API_ORIGIN, "token", {"post": ALL, "patch": ALL}, id="operator-same-unit"),
        pytest.param(
            API_ORIGIN, "request", {"post": {"web search"}, "patch": {"web search"}}, id="operator-unit-changed"
        ),
        pytest.param(SEED_ORIGIN, "token", UNCHOSEN, id="seed-same-unit"),
        pytest.param(SEED_ORIGIN, "request", NOTHING, id="seed-unit-changed"),
        pytest.param(LISTED_ORIGIN, "token", UNCHOSEN, id="listed-same-unit"),
        pytest.param(LISTED_ORIGIN, "request", NOTHING, id="listed-unit-changed"),
    ],
)
async def test_what_a_write_leaves_unsaid(
    db: AsyncSession, route: str, origin: str, unit: PriceUnit, kept: dict[str, set[str]]
) -> None:
    await _stored(db, origin=origin, **EVERY_DETAIL)

    row = await _reprice(db, route, unit=unit)

    assert (row.unit, row.input_price_per_million, row.output_price_per_million) == (unit, Decimal(4), Decimal(20))
    assert _details(row) == kept[route]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("origin", [SEED_ORIGIN, LISTED_ORIGIN])
async def test_cached_tokens_bill_at_the_cache_rate_kept_over_a_price_nobody_chose(
    db: AsyncSession, route: str, origin: str
) -> None:
    await _stored(db, origin=origin, **EVERY_DETAIL)

    row = await _reprice(db, route)

    tokens = billable_usage(
        input_tokens=100_000,
        output_tokens=0,
        cache_read_tokens=60_000,
        cache_write_tokens=40_000,
        cache_tokens_included=True,
    )
    charge = price_usage(row, tokens=tokens, units={}, facts=PriceFacts())
    assert charge is not None and charge.cost == Decimal("0.168")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("origin", [SEED_ORIGIN, LISTED_ORIGIN])
async def test_a_flex_request_bills_at_the_operators_price(db: AsyncSession, route: str, origin: str) -> None:
    """A seed's or a listing's multiplier would scale the new rates."""
    await _stored(db, origin=origin, **EVERY_DETAIL)

    row = await _reprice(db, route)

    # Below the tier's threshold, which ``POST`` keeps.
    tokens = billable_usage(input_tokens=100_000, output_tokens=100_000, cache_tokens_included=True)
    charge = price_usage(row, tokens=tokens, units={}, facts=PriceFacts(service_tier="flex"))
    assert charge is not None and charge.cost == Decimal("2.4")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("origin", [SEED_ORIGIN, LISTED_ORIGIN])
async def test_a_seeded_price_rewritten_to_nothing_is_free(db: AsyncSession, route: str, origin: str) -> None:
    """Cache rates and ``POST``'s tiers are kept unless cleared."""
    await _stored(db, origin=origin, **EVERY_DETAIL)
    cleared = NO_CACHE | ({"pricing_tiers": None} if route == "post" else {})

    row = await _reprice(db, route, price=0, output=0, **cleared)

    tokens = billable_usage(
        input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=500_000, cache_tokens_included=True
    )
    charge = price_usage(row, tokens=tokens, units={}, facts=PriceFacts(service_tier="flex"))
    assert charge is not None and charge.cost == 0
    assert is_free_pricing(row)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_a_minute_is_not_billed_at_the_token_prices_tier(db: AsyncSession, route: str) -> None:
    await _stored(db, cache_read_price_per_million=Decimal("0.3"), pricing_tiers=[TIER])

    row = await _reprice(db, route, price=100_000, output=0, unit="minute")

    charge = price_usage(
        row,
        tokens=None,
        units={},
        quantities={"minute": 2},
        slot=("audio", "input"),
        facts=PriceFacts(context=300_000),
    )
    assert charge is not None and charge.cost == Decimal("0.2")
    assert (row.cache_read_price_per_million, row.cache_write_price_per_million, row.pricing_tiers) == (None, None, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("origin", "others"),
    [
        pytest.param(API_ORIGIN, {"web_search": {"price": 10}}, id="operator"),
        pytest.param(LISTED_ORIGIN, {}, id="listed"),
    ],
)
async def test_a_video_reprice_stays_on_the_video_price(
    db: AsyncSession, route: str, origin: str, others: dict[str, Any]
) -> None:
    await _stored(
        db,
        origin=origin,
        unit="second",
        input_price_per_million=Decimal(100_000),
        output_price_per_million=Decimal(0),
        rates={"video": {"output": {"price": 0.1, "unit": "second"}}, "web_search": {"price": 10}},
    )

    row = await _reprice(db, route, price=200_000, output=0, unit="second")

    assert row.rates == {"video": {"output": {"price": Decimal("0.2"), "unit": "second"}}, **others}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_a_scheduled_version_lends_nothing_to_a_price_written_now(db: AsyncSession, route: str) -> None:
    await _stored(db, cache_read_price_per_million=Decimal("0.1"))
    await _stored(db, effective_at=LATER, cache_read_price_per_million=Decimal("0.5"), pricing_tiers=[TIER])

    row = await _reprice(db, route)

    assert (row.cache_read_price_per_million, row.pricing_tiers) == (Decimal("0.1"), [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("in_force", "named", "expected"),
    [
        pytest.param(None, None, "second", id="the-first-scheduled-version"),
        pytest.param(None, "minute", "minute", id="a-named-unit-wins"),
        pytest.param("character", None, "character", id="the-version-in-force-wins"),
    ],
)
async def test_a_patch_with_no_unit_before_the_first_version_takes_only_its_unit(
    db: AsyncSession, in_force: PriceUnit | None, named: PriceUnit | None, expected: str
) -> None:
    await _stored(db, effective_at=LATER, unit="minute")
    await _stored(db, effective_at=LATER - timedelta(days=1), unit="second", pricing_tiers=[TIER])
    if in_force is not None:
        await _stored(db, unit=in_force)

    row = await _patched_without_a_unit(db, 20) if named is None else await _reprice(db, "patch", price=20, unit=named)

    assert (row.unit, row.input_price_per_million) == (expected, Decimal(20))
    assert not row.pricing_tiers


@pytest.mark.asyncio
async def test_a_patch_with_no_unit_and_no_version_at_all_is_per_token(db: AsyncSession) -> None:
    assert (await _patched_without_a_unit(db, 20)).unit == "token"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_speech_audio_follows_the_text_price_on_every_reprice(db: AsyncSession, route: str) -> None:
    """The stored row is read back each time, since the next reprice starts from it."""
    await _stored(
        db,
        unit="character",
        input_price_per_million=Decimal(40),
        output_price_per_million=Decimal(0),
        rates={"audio": {"input": {"price": 40, "unit": "character"}}},
    )
    for price in (4, 5, 0):
        row = await _reprice(db, route, price=price, output=0, unit="character")

        assert row.rates["audio"]["input"]["price"] == row.rates["text"]["input"]["price"] == price
        assert is_free_pricing(row) is (price == 0)


@pytest.mark.asyncio
async def test_a_seeded_override_edited_by_column_drops_the_seeds_details(db: AsyncSession) -> None:
    override = OrganizationModelPricing(
        organization_id=uuid.uuid4(),
        model_key=KEY,
        input_price_per_million=Decimal(3),
        output_price_per_million=Decimal(15),
        unit="token",
        origin=SEED_ORIGIN,
        rates=EVERY_DETAIL["rates"],
    )
    db.add(override)
    await db.commit()

    override.input_price_per_million = Decimal(4)
    override.origin = API_ORIGIN
    await db.commit()

    assert set(override.rates) == {"text"}


def _price(price: float, unit: str | None = None) -> dict[str, Any]:
    return {"price": price} if unit is None else {"price": price, "unit": unit}


def _block(modality: str, unit: str | None = None, **directions: float) -> dict[str, Any]:
    return {modality: {direction.rstrip("_"): _price(price, unit) for direction, price in directions.items()}}


# What one request of each kind bills after the reprice to 4 and 20, per million of the stored unit.
TOKENS = {"chat": "2.4", "drawn": "2"}
REQUESTS = dict.fromkeys(("chat", "drawn", "images", "transcription", "speech"), "0.000004")
CHARACTERS = {"speech": "4"}
IMAGES = {"images": "0.000008"}
SECONDS = {"transcription": "0.00024"}
MINUTES = {"transcription": "0.000004"}
VIDEO_SECOND = {"video": "0.00004"}
SEARCHES = {"search": "0.004"}
# What an operator's row bills besides, from the other prices it keeps.
IMAGE_TOKENS = {"drawn": "4"}
SEARCH = {"search": "10"}

MIXED = {
    "text": {"input": _price(3), "output": _price(15)},
    **_block("image", output=40),
    **_block("audio", input=40),
    **_block("video", "second", output=0.5),
    "web_search": _price(10),
}


def _shape(name: str, block: dict[str, Any], bills: dict[str, str], besides: dict[str, str] | None = None) -> Any:
    return pytest.param(block, bills, besides or {}, id=name)


SHAPES = [
    *(
        _shape(f"text-{name}-{unit}", _block("text", unit, **prices), bills)
        for unit, bills in ((None, TOKENS), ("token", TOKENS), ("request", REQUESTS), ("character", CHARACTERS))
        for name, prices in (("in", {"input": 3}), ("out", {"output": 15}), ("both", {"input": 3, "output": 15}))
    ),
    *(
        _shape(f"image-{name}-{unit}", _block("image", unit, **prices), bills, besides)
        for unit, bills, besides in (
            (None, TOKENS, IMAGE_TOKENS),
            ("token", TOKENS, IMAGE_TOKENS),
            ("request", REQUESTS, None),
            ("image", IMAGES, None),
            ("megapixel", IMAGES, None),
        )
        for name, prices in (("out", {"output": 40}), ("both", {"input": 2, "output": 40}))
    ),
    *(
        _shape(f"audio-{name}-{unit}", _block("audio", unit, **prices), bills)
        for unit, bills in (
            (None, TOKENS),
            ("token", TOKENS),
            ("request", REQUESTS),
            ("character", CHARACTERS),
            ("second", SECONDS),
            ("minute", MINUTES),
        )
        for name, prices in (("in", {"input": 40}), ("out", {"output": 80}), ("both", {"input": 40, "output": 80}))
    ),
    *(
        _shape(f"video-{name}-{unit}", _block("video", unit, **prices), bills)
        for unit, bills in (
            (None, TOKENS),
            ("token", TOKENS),
            ("request", REQUESTS),
            ("second", VIDEO_SECOND),
            ("minute", MINUTES),
        )
        for name, prices in (("out", {"output": 50}), ("both", {"input": 5, "output": 50}))
    ),
    _shape("search-None", {"web_search": _price(10)}, TOKENS, SEARCH),
    _shape("search-web_search", {"web_search": _price(10, "web_search")}, SEARCHES),
    _shape("every-price", MIXED, TOKENS, IMAGE_TOKENS | {"video": "5"} | SEARCH),
    _shape("image+audio", _block("image", output=40) | _block("audio", input=30), TOKENS, IMAGE_TOKENS),
    _shape("image+search", _block("image", output=40) | {"web_search": _price(10)}, TOKENS, IMAGE_TOKENS | SEARCH),
    _shape("audio+search", _block("audio", input=40, output=80) | {"web_search": _price(10)}, TOKENS, SEARCH),
    _shape(
        "video-second+search",
        _block("video", "second", output=0.5) | {"web_search": _price(10)},
        VIDEO_SECOND,
        SEARCH,
    ),
    _shape(
        "audio-character+search",
        _block("audio", "character", input=40) | {"web_search": _price(10)},
        CHARACTERS,
        SEARCH,
    ),
]


def _bills(row: ModelPricing) -> dict[str, Decimal]:
    def usage(**kwargs: Any) -> Any:
        return price_usage(row, facts=PriceFacts(), **{"units": {}, **kwargs})

    chat = billable_usage(input_tokens=100_000, output_tokens=100_000, cache_tokens_included=True)
    drawn = billable_usage(
        input_tokens=0, output_tokens=100_000, image_output_tokens=100_000, cache_tokens_included=True
    )
    charges = {
        "chat": usage(tokens=chat),
        "drawn": usage(tokens=drawn),
        "images": usage(
            tokens=None, units={"images": 2}, quantities={"image": 2, "megapixel": 2}, slot=("image", "output")
        ),
        "transcription": usage(tokens=None, quantities={"second": 60, "minute": 1}, slot=("audio", "input")),
        "speech": usage(tokens=None, quantities={"character": 1_000_000}, slot=("text", "input")),
        "video": price_video(row, 10),
    }
    billed = {name: charge.cost for name, charge in charges.items() if charge is not None}
    if (search := search_rate(row)) is not None:
        billed["search"] = search.cost(1000)
    return billed


@pytest.mark.asyncio
@pytest.mark.parametrize("route", [*ROUTES, "column"])
@pytest.mark.parametrize("origin", [API_ORIGIN, SEED_ORIGIN])
@pytest.mark.parametrize(("block", "bills", "besides"), SHAPES)
async def test_a_reprice_of_any_shape_of_block_bills_the_new_price(
    db: AsyncSession, route: str, origin: str, block: dict[str, Any], bills: dict[str, str], besides: dict[str, str]
) -> None:
    stored = ModelPricing(model_key=KEY, effective_at=PAST, rates=block, origin=origin)
    db.add(stored)
    await db.commit()

    row = await _reprice(db, route, unit=stored.unit)

    expected = bills | (besides if origin == API_ORIGIN else {})
    assert _bills(row) == {name: Decimal(cost) for name, cost in expected.items()}


@pytest.mark.asyncio
async def test_a_post_keeps_the_details_of_a_row_stored_under_the_slash_spelling(db: AsyncSession) -> None:
    db.add(
        ModelPricing(
            model_key=KEY.replace(":", "/", 1),
            effective_at=PAST,
            input_price_per_million=Decimal(3),
            output_price_per_million=Decimal(15),
            cache_read_price_per_million=Decimal("0.3"),
            pricing_tiers=[TIER],
            origin=API_ORIGIN,
        )
    )
    await db.commit()

    row = await _reprice(db, "post")

    assert (row.model_key, row.cache_read_price_per_million, row.pricing_tiers) == (KEY, Decimal("0.3"), [TIER])
