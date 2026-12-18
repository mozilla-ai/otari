"""The slot's unit chooses which quantity is priced, and a quantity no slot prices is never billed
in another unit.
"""

from collections.abc import Iterator, Mapping
from decimal import Decimal
from typing import Any

from gateway.core.metered_pricing import (
    Direction,
    UnitRate,
    charge_unit,
    quantize_cost,
    slot_price,
    to_decimal,
    unit_rate,
    web_search_rate,
)
from gateway.models.pricing import ModelPricing
from gateway.services.pricing._charge import UsageCharge
from gateway.types.models_dev import ModelsDevCachePrices, ModelsDevPricing, parse_pricing
from gateway.types.price_unit import PRICE_UNITS, PriceUnit

Quantities = Mapping[PriceUnit, int | Decimal]

UNIT_METER: dict[PriceUnit, str] = {
    "token": "tokens",
    "request": "requests",
    "image": "images",
    "character": "characters",
    "megapixel": "megapixels",
    "second": "seconds",
    "minute": "minutes",
    "web_search": "searches",
}


def slot_rate(rate: ModelPricing | None, modality: str, direction: Direction) -> UnitRate | None:
    if rate is None or not rate.rates:
        return None
    pricing, _ = parse_pricing(rate.rates, units=PRICE_UNITS, path="rates")
    price = slot_price(pricing, modality, direction)
    return None if price is None else unit_rate(price)


def search_rate(rate: ModelPricing | None) -> UnitRate | None:
    if rate is None or not rate.rates:
        return None
    pricing, _ = parse_pricing(rate.rates, units=PRICE_UNITS, path="rates")
    return web_search_rate(pricing)


def block_is_free(rates: Mapping[str, Any] | None) -> bool:
    """An absent block holds no price, so it is free; the columns beside it decide."""
    if not rates:
        return True
    pricing, _ = parse_pricing(rates, units=PRICE_UNITS, path="rates")
    return all(price is None or price == 0 for price in _block_prices(pricing))


def _block_prices(pricing: ModelsDevPricing) -> Iterator[Decimal | None]:
    slots = [price for modality in pricing.modalities.values() for price in (modality.input, modality.output)]
    for slot in [*slots, pricing.web_search]:
        if slot is None:
            continue
        yield to_decimal(slot.price)
        yield to_decimal(slot.reasoning)
        yield from _cache_prices(slot.cache)
        yield from _cache_prices(slot.explicit_cache)
        for override in slot.overrides:
            yield to_decimal(override.price)
            yield to_decimal(override.reasoning)
            yield from _cache_prices(override.cache)
            yield from _cache_prices(override.explicit_cache)


def _cache_prices(cache: ModelsDevCachePrices | None) -> Iterator[Decimal | None]:
    if cache is None:
        return
    yield to_decimal(cache.read)
    yield to_decimal(cache.write)
    yield to_decimal(cache.storage)
    for _ttl, write in cache.write_ttls:
        yield to_decimal(write)


def estimate_slot_cost(
    rate: ModelPricing | None, modality: str, direction: Direction, quantities: Quantities
) -> Decimal:
    found = slot_rate(rate, modality, direction)
    if found is None or (quantity := quantities.get(found.unit)) is None:
        return Decimal(0)
    return quantize_cost(found.cost(max(Decimal(quantity), Decimal(0))))


def price_slot(
    rate: ModelPricing | None, modality: str, direction: Direction, quantities: Quantities
) -> UsageCharge | None:
    """A charge of nothing carries no meter and no line; a fractional quantity, as seconds and
    megapixels are, is reported as the number it is.
    """
    found = slot_rate(rate, modality, direction)
    if found is None or (quantity := quantities.get(found.unit)) is None:
        return None
    meter = UNIT_METER[found.unit]
    charge = charge_unit(found, meter, quantity)
    cost = quantize_cost(charge.cost)
    if not cost:
        return UsageCharge(Decimal(0), {}, [])
    reported = int(quantity) if Decimal(quantity) == int(quantity) else float(quantity)
    return UsageCharge(cost, {meter: reported}, charge.lines)
