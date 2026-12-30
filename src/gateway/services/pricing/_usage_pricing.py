"""``require_pricing`` asks ``can_price`` the same rule as settlement, so a rate the gate admits is
one settlement prices.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from math import ceil, isfinite

from any_llm.types.completion import CompletionUsage

from gateway.core.metered_pricing import (
    RATE_FIELDS,
    BillableUsage,
    ChargeLine,
    Direction,
    billable_usage_of,
    effective_rates,
    meter_cost,
    price_at_rates,
    price_request,
    priced_per_request,
    quantize_cost,
    to_decimal,
)
from gateway.models.pricing import MAX_REPORTED_UNITS, UNIT_METERS, ModelPricing
from gateway.services.pricing._charge import UsageCharge
from gateway.services.pricing._price_rules import NO_FACTS, AppliedRate, PriceFacts, apply_rules
from gateway.services.pricing._slot_pricing import Quantities, block_is_free, price_slot, slot_rate
from gateway.types.price_unit import PriceUnit

__all__ = [
    "MEASURED_UNITS",
    "METERS",
    "Meter",
    "Slot",
    "UsageCharge",
    "billed_search_units",
    "can_price",
    "estimate_settles",
    "has_completion_meter",
    "meter_for",
    "price_completion",
    "price_usage",
    "request_rate",
    "validated_units",
]

_REQUESTS, _SEARCH_UNITS, _IMAGES = UNIT_METERS

Slot = tuple[str, Direction]

MEASURED_UNITS: frozenset[PriceUnit] = frozenset({"image", "character", "megapixel", "second", "minute", "web_search"})


@dataclass(frozen=True)
class Meter:
    """The request meter needs no report: it settles one request for an attempt that reported
    neither.
    """

    reads: tuple[str, ...]
    tokens: bool
    needs_report: bool
    settles_completion: bool
    charge: Callable[[ModelPricing, dict[str, int], BillableUsage | None], UsageCharge | None]

    def admits(self, meter: str | None, *, reports_tokens: bool) -> bool:
        return not self.needs_report or meter in self.reads or (self.tokens and reports_tokens)


def validated_units(raw: Mapping[str, object]) -> dict[str, int]:
    """A key that names no meter is dropped, so a newer reporter's meter is ignored rather than
    refused.
    """
    counts: dict[str, int] = {}
    for meter, count in raw.items():
        if meter not in UNIT_METERS:
            continue
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= MAX_REPORTED_UNITS:
            raise ValueError(f"The {meter} count must be a whole number from 0 to {MAX_REPORTED_UNITS}")
        counts[meter] = count
    return counts


def price_usage(
    rate: ModelPricing | None,
    *,
    tokens: BillableUsage | None,
    units: Mapping[str, object],
    quantities: Quantities | None = None,
    slot: Slot | None = None,
    facts: PriceFacts = NO_FACTS,
) -> UsageCharge | None:
    counts = validated_units(units)
    if rate is None:
        return None
    context = tokens.total_input_tokens if tokens is not None else facts.context
    applied = apply_rules(rate, replace(facts, context=context))
    rate = applied.rate
    if slot is not None and _measured_slot(rate, slot) is not None:
        return _explained(price_slot(rate, *slot, quantities or {}), applied, path=".".join(slot))
    row = meter_for(rate)
    return _explained(row.charge(rate, counts, tokens) if row is not None else None, applied)


def _explained(charge: UsageCharge | None, applied: AppliedRate, *, path: str | None = None) -> UsageCharge | None:
    if charge is None:
        return None
    return replace(charge, lines=applied.explain(charge.lines, path=path))


def has_completion_meter(rate: ModelPricing | None) -> bool:
    """A completion at a ``second`` or ``minute`` rate is unpriced: refused under
    ``require_pricing``, else served with no cost, never billed as tokens.
    """
    if rate is None:
        return False
    row = meter_for(rate)
    return row is not None and row.settles_completion


def estimate_settles(rate: ModelPricing | None) -> bool:
    """A rate in a unit no completion meter reads settles nothing, so the row keeps no cost and the
    needs-pricing view still lists it.
    """
    return rate is None or has_completion_meter(rate)


def price_completion(
    rate: ModelPricing, usage: CompletionUsage | None, *, succeeded: bool, facts: PriceFacts = NO_FACTS
) -> tuple[Decimal, dict[str, int], list[ChargeLine], dict[str, Decimal]] | None:
    """A per-request rate settles nothing for a failed call; any other rate the token meters read
    settles reported usage, failed calls included.
    """
    tokens = billable_usage_of(usage) if usage is not None else None
    context = tokens.total_input_tokens if tokens is not None else facts.context
    token_rates: dict[str, Decimal] = {}
    applied = apply_rules(rate, replace(facts, context=context))
    rate = applied.rate
    if priced_per_request(rate):
        priced = price_request(rate) if succeeded else None
    elif tokens is None or not has_completion_meter(rate):
        priced = None
    else:
        rates = effective_rates(rate, tokens.total_input_tokens)
        priced = price_at_rates(rates, tokens)
        token_rates = rates.token_rates(tokens)
    if priced is None:
        return None
    cost, meters, lines = priced
    return cost, meters, applied.explain(lines), token_rates


def can_price(
    rate: ModelPricing | None,
    *,
    meter: str | None,
    reports_tokens: bool,
    slot: Slot | None = None,
    measures: frozenset[PriceUnit] = frozenset(),
) -> bool:
    """A rate the endpoint's report cannot meet is refused before dispatch rather than settled
    unpriced.
    """
    input_rate = to_decimal(rate.input_price_per_million) if rate is not None else None
    if rate is None or input_rate is None:
        return False
    if slot is not None and (found := _measured_slot(rate, slot)) is not None:
        return found in measures
    row = meter_for(rate)
    if row is None:
        return False
    return row.admits(meter, reports_tokens=reports_tokens) or (row.tokens and _free(rate, input_rate))


def _measured_slot(rate: ModelPricing, slot: Slot) -> PriceUnit | None:
    found = slot_rate(rate, *slot)
    return found.unit if found is not None and found.unit in MEASURED_UNITS else None


def request_rate(rate: ModelPricing | None) -> Decimal:
    return (_request_rate(rate) if rate is not None else None) or Decimal(0)


def billed_search_units(billed_units: Mapping[str, float] | None) -> int:
    """A fraction rounds up because the provider billed it, and a request that reports none bills
    one unit.
    """
    reported = billed_units.get("search_units") if billed_units else None
    if reported is None or not isfinite(reported) or reported <= 0:
        return 1
    return min(ceil(reported), MAX_REPORTED_UNITS)


def _request_rate(rate: ModelPricing) -> Decimal | None:
    # ``input_price_per_million`` is USD per million requests.
    per_million = to_decimal(rate.input_price_per_million)
    return meter_cost(1, per_million) if per_million is not None else None


def _image_rate(rate: ModelPricing) -> Decimal | None:
    # ``input_price_per_million`` is USD per million images, as a request rate is per million requests.
    per_million = to_decimal(rate.input_price_per_million)
    return meter_cost(1, per_million) if per_million is not None else None


def _per_unit(meter: str, count: int, unit_rate: Decimal | None) -> UsageCharge | None:
    # An unusable rate prices nothing: settling it at $0 would serve the attempt free.
    if unit_rate is None:
        return None
    cost = quantize_cost(count * unit_rate)
    if not cost:
        return UsageCharge(Decimal(0), {}, [])
    line_meter = "request" if meter == _REQUESTS else meter
    line: ChargeLine = {"meter": line_meter, "units": count, "unit_rate": float(unit_rate), "cost": float(cost)}
    return UsageCharge(cost, {meter: count}, [line])


def _charge_tokens(rate: ModelPricing, _: dict[str, int], tokens: BillableUsage | None) -> UsageCharge | None:
    input_rate = to_decimal(rate.input_price_per_million)
    if input_rate is None:
        return None
    if tokens is None or (tokens.total_input_tokens <= 0 and tokens.completion_tokens <= 0):
        return UsageCharge(Decimal(0), {}, []) if _free(rate, input_rate) else None
    rates = effective_rates(rate, tokens.total_input_tokens)
    cost, meters, lines = price_at_rates(rates, tokens)
    return UsageCharge(cost, meters, lines, rates.token_rates(tokens))


def _free(rate: ModelPricing, input_rate: Decimal) -> bool:
    """The columns hold only the text slot, so the block is read too: free text with priced audio
    output still prices audio.
    """
    if input_rate != 0:
        return False
    others = [to_decimal(getattr(rate, name)) for name in RATE_FIELDS if name != "input_price_per_million"]
    for tier in getattr(rate, "pricing_tiers", None) or []:
        others.extend(to_decimal(tier.get(name)) for name in RATE_FIELDS)
    return all(price is None or price == 0 for price in others) and block_is_free(getattr(rate, "rates", None))


def _charge_requests(rate: ModelPricing, counts: dict[str, int], _: BillableUsage | None) -> UsageCharge | None:
    meter = next((m for m in (_REQUESTS, _SEARCH_UNITS) if m in counts), _REQUESTS)
    return _per_unit(meter, counts.get(meter, 1), _request_rate(rate))


def _charge_images(rate: ModelPricing, counts: dict[str, int], _: BillableUsage | None) -> UsageCharge | None:
    return _per_unit(_IMAGES, counts[_IMAGES], _image_rate(rate)) if _IMAGES in counts else None


# An ``image`` rate on a completion is read in tokens, as it always was.
METERS: dict[PriceUnit, Meter] = {
    "token": Meter(reads=(), tokens=True, needs_report=True, settles_completion=True, charge=_charge_tokens),
    "request": Meter(
        reads=(_REQUESTS, _SEARCH_UNITS),
        tokens=False,
        needs_report=False,
        settles_completion=True,
        charge=_charge_requests,
    ),
    "image": Meter(reads=(_IMAGES,), tokens=False, needs_report=True, settles_completion=True, charge=_charge_images),
}


def meter_for(rate: ModelPricing) -> Meter | None:
    return METERS.get(rate.unit or "token")
