"""``cache_tokens_included`` has no default: True is OpenAI's shape (input counts cached), False
Anthropic's; a wrong guess misprices the prompt.
"""

import re
import typing
from dataclasses import dataclass
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal

from any_llm.types.completion import CompletionUsage

from gateway.core.usage import (
    cache_read_tokens_of,
    cache_tokens_in_prompt_of,
    cache_write_1h_tokens_of,
    cache_write_tokens_of,
    image_output_tokens_of,
)
from gateway.log_config import logger
from gateway.types.models_dev import ModelsDevPricing, ModelsDevUnitPrice, parse_pricing
from gateway.types.price_unit import PRICE_PER, PRICE_UNITS, PriceUnit, current_unit_name, models_dev_unit

RATE_FIELDS: tuple[str, ...] = (
    "input_price_per_million",
    "output_price_per_million",
    "cache_read_price_per_million",
    "cache_write_price_per_million",
)

TIER_THRESHOLD_FIELD = "min_input_tokens"

TOKENS_PER_PRICING_UNIT = Decimal(1_000_000)

# No price source carries a 1h rate, so a Claude model's is derived at twice input, against 1.25x
# for a 5m write.
CLAUDE_1H_CACHE_WRITE_INPUT_MULTIPLE = Decimal(2)

# A settled cost is rounded once, half-up, to the micro-dollar, the scale of ``usage_logs.cost``;
# rates keep 1e-8 USD per million tokens.
COST_SCALE = 6
COST_QUANTUM = Decimal(1).scaleb(-COST_SCALE)
RATE_SCALE = 8
RATE_QUANTUM = Decimal(1).scaleb(-RATE_SCALE)

ChargeLine = dict[str, typing.Any]
"""One auditable line of a row's ``pricing_breakdown``.

The numeric fields are ``float``: this is a JSON column rendered by the
dashboard, and JSON has no exact decimal. The line is the explanation, not the
amount; the amount is the row's ``cost`` column, which is exact.
"""


@dataclass(frozen=True)
class BillableUsage:
    total_input_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cache_write_1h_tokens: int
    image_output_tokens: int = 0
    """The completion tokens that are image, which bill at the rate's image output price where it has one."""


@dataclass(frozen=True)
class Rates:
    input_price_per_million: Decimal
    output_price_per_million: Decimal
    cache_read_price_per_million: Decimal | None
    cache_write_price_per_million: Decimal | None
    cache_write_1h_price_per_million: Decimal | None
    """``None`` when a 1h write bills at ``cache_write_price_per_million`` like any other write."""
    image_output_price_per_million: Decimal | None = None
    """``None`` when image output tokens bill at ``output_price_per_million`` like the rest."""

    def token_rates(self, usage: BillableUsage) -> dict[str, Decimal]:
        """Trace meters combine token types that settlement can price separately."""
        cache_read, cache_write = self.cache_read_price_per_million, self.cache_write_price_per_million
        return {
            "input": self.input_price_per_million,
            "output": _blended_rate(
                self.output_price_per_million,
                usage.completion_tokens,
                self.image_output_price_per_million,
                usage.image_output_tokens,
            ),
            "cache_read": self.input_price_per_million if cache_read is None else cache_read,
            "cache_write": _blended_rate(
                self.input_price_per_million if cache_write is None else cache_write,
                usage.cache_write_tokens,
                self.cache_write_1h_price_per_million,
                usage.cache_write_1h_tokens,
            ),
        }


def _blended_rate(base: Decimal, total: int, alternate: Decimal | None, alternate_tokens: int) -> Decimal:
    if alternate is None or not alternate_tokens or not total:
        return base
    return (base * (total - alternate_tokens) + alternate * alternate_tokens) / total


def to_decimal(value: typing.Any) -> Decimal | None:
    """Goes through ``str`` to avoid float binary error; NaN, infinities and negatives are rejected,
    as tier JSON has no constraint.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        candidate = value
    elif isinstance(value, int | float | str):
        try:
            candidate = Decimal(str(value))
        except ArithmeticError:
            return None
    else:
        return None
    return candidate if candidate.is_finite() and candidate >= 0 else None


def quantize_cost(value: Decimal) -> Decimal:
    """The only rounding in the cost path, half-up to the micro-dollar; UsdCost repeats it on the
    way into the column as a backstop.
    """
    return value.quantize(COST_QUANTUM, rounding=ROUND_HALF_UP)


def allocate_rounded_total(line_costs: list[Decimal | None]) -> tuple[Decimal | None, list[Decimal | None]]:
    """Lines are floored and leftover quanta go to the largest remainders, ties to the earlier line,
    so lines sum to the total exactly.
    """
    allocations: list[Decimal | None] = [None] * len(line_costs)
    priced = [(index, cost) for index, cost in enumerate(line_costs) if cost is not None]
    if not priced:
        return None, allocations
    total = quantize_cost(sum((cost for _, cost in priced), Decimal(0)))
    floored = {index: cost.quantize(COST_QUANTUM, rounding=ROUND_FLOOR) for index, cost in priced}
    remaining = int((total - sum(floored.values(), Decimal(0))) / COST_QUANTUM)
    by_remainder = sorted(priced, key=lambda entry: (entry[1] - floored[entry[0]], -entry[0]), reverse=True)
    for index, _ in by_remainder[:remaining]:
        floored[index] += COST_QUANTUM
    for index, amount in floored.items():
        allocations[index] = amount
    return total, allocations


def quantize_rate(value: Decimal) -> Decimal:
    return value.quantize(RATE_QUANTUM, rounding=ROUND_HALF_UP)


def billable_usage(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_tokens_included: bool,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    image_output_tokens: int = 0,
) -> BillableUsage:
    """Cache buckets exceeding input_tokens are contradictory, so attribution is dropped and the
    prompt bills at input rate, never under-charging.
    """
    prompt_tokens = max(input_tokens, 0)
    completion_tokens = max(output_tokens, 0)
    cache_read = max(cache_read_tokens, 0)
    cache_write = max(cache_write_tokens, 0)
    cache_write_1h = min(max(cache_write_1h_tokens, 0), cache_write)
    image_output = min(max(image_output_tokens, 0), completion_tokens)

    if not cache_tokens_included:
        return BillableUsage(
            total_input_tokens=prompt_tokens + cache_read + cache_write,
            completion_tokens=completion_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_1h_tokens=cache_write_1h,
            image_output_tokens=image_output,
        )

    if cache_read + cache_write > prompt_tokens:
        logger.warning(
            "Cache token count exceeds input tokens (input=%s, cache_read=%s, cache_write=%s); "
            "falling back to non-cache input pricing",
            prompt_tokens,
            cache_read,
            cache_write,
        )
        cache_read = 0
        cache_write = 0
        cache_write_1h = 0

    return BillableUsage(
        total_input_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cache_write_1h_tokens=cache_write_1h,
        image_output_tokens=image_output,
    )


def billable_usage_of(usage: CompletionUsage) -> BillableUsage:
    """A plain ``CompletionUsage`` reads as inclusive; ``GatewayUsage.cache_tokens_in_prompt``
    records the provider's convention.
    """
    return billable_usage(
        input_tokens=max(int(usage.prompt_tokens or 0), 0),
        output_tokens=max(int(usage.completion_tokens or 0), 0),
        cache_read_tokens=cache_read_tokens_of(usage),
        cache_write_tokens=cache_write_tokens_of(usage),
        cache_write_1h_tokens=cache_write_1h_tokens_of(usage),
        image_output_tokens=image_output_tokens_of(usage),
        cache_tokens_included=cache_tokens_in_prompt_of(usage),
    )


def _tier_threshold(tier: typing.Mapping[str, typing.Any]) -> int | None:
    """An unreadable or negative bound is not treated as zero, which would make a malformed entry a
    tier every request reaches.
    """
    raw = tier.get(TIER_THRESHOLD_FIELD, 0)
    if raw is None:
        return 0
    try:
        threshold = int(raw)
    except (TypeError, ValueError):
        return None
    return threshold if threshold >= 0 else None


def _applicable_tier(
    tiers: typing.Any,
    total_input_tokens: int,
) -> typing.Mapping[str, typing.Any] | None:
    """Thresholds compare against the whole request's billable input: crossing a cliff reprices the
    entire request, not only the tokens past it.
    """
    if not isinstance(tiers, list):
        return None
    reached: list[tuple[int, typing.Mapping[str, typing.Any]]] = []
    for tier in tiers:
        if not isinstance(tier, dict):
            continue
        threshold = _tier_threshold(tier)
        if threshold is not None and threshold <= total_input_tokens:
            reached.append((threshold, tier))
    if not reached:
        return None
    return max(reached, key=lambda item: item[0])[1]


_BEDROCK_VERSION_SUFFIX = re.compile(r"[0-9]+(?::|$)")


def _is_claude(pricing: typing.Any) -> bool:
    """A Bedrock id's ``:<n>`` version suffix (``...-v1:0``, ``...-v1:0:200k``) is not a provider
    colon; the provider half names an instance, not a vendor.
    """
    model_key = getattr(pricing, "model_key", None)
    if not isinstance(model_key, str):
        return False
    _, separator, model = model_key.partition(":")
    if not separator or _BEDROCK_VERSION_SUFFIX.match(model):
        return "claude" in model_key.lower()
    return "claude" in model.lower()


def effective_rates(pricing: typing.Any, total_input_tokens: int) -> Rates:
    """A tier overrides only the rate fields it names; a Claude model with cache writes priced above
    zero bills a 1h write at twice input.
    """
    values: dict[str, Decimal | None] = {field: to_decimal(getattr(pricing, field, None)) for field in RATE_FIELDS}

    tier = _applicable_tier(getattr(pricing, "pricing_tiers", None), total_input_tokens)
    if tier is not None:
        for field in RATE_FIELDS:
            override = to_decimal(tier.get(field))
            if override is not None:
                values[field] = override

    input_rate = values["input_price_per_million"]
    output_rate = values["output_price_per_million"]
    if input_rate is None or output_rate is None:
        # Defaulting to zero would bill the request at nothing and say so nowhere.
        raise ValueError("Pricing carries no usable input or output rate")
    cache_write_rate = values["cache_write_price_per_million"]
    return Rates(
        input_price_per_million=input_rate,
        output_price_per_million=output_rate,
        cache_read_price_per_million=values["cache_read_price_per_million"],
        cache_write_price_per_million=cache_write_rate,
        cache_write_1h_price_per_million=input_rate * CLAUDE_1H_CACHE_WRITE_INPUT_MULTIPLE
        if cache_write_rate and _is_claude(pricing)
        else None,
        image_output_price_per_million=_image_output_rate(pricing),
    )


def _image_output_rate(pricing: typing.Any) -> Decimal | None:
    """The columns hold text prices, so a model that draws images has its image output price in the
    block alone.
    """
    document = getattr(pricing, "rates", None)
    if not isinstance(document, typing.Mapping) or "image" not in document:
        return None
    price = slot_price(parse_pricing(document, units=PRICE_UNITS, path="rates")[0], "image", "output")
    rate = None if price is None else unit_rate(price)
    return rate.price if rate is not None and rate.unit == "token" else None


def meter_cost(tokens: int | Decimal, rate: Decimal) -> Decimal:
    """Multiplies before dividing so the only inexact step would be a product wider than the decimal
    context.
    """
    return (Decimal(tokens) * rate) / TOKENS_PER_PRICING_UNIT


def _charge_line(meter: str, units: int, rate: Decimal, cost: Decimal) -> ChargeLine:
    return {"meter": meter, "units": units, "rate_per_million": float(rate), "cost": float(cost)}


REQUESTS_UNIT: PriceUnit = "request"


def priced_per_request(pricing: typing.Any) -> bool:
    """A rate object without ``unit`` reads as token pricing, and a retired spelling of the unit
    reads as the current one.
    """
    return current_unit_name(getattr(pricing, "unit", None)) == REQUESTS_UNIT


def request_cost(pricing: typing.Any) -> Decimal:
    rate = to_decimal(getattr(pricing, "input_price_per_million", None))
    if rate is None:
        raise ValueError("Pricing carries no usable per-request rate")
    return meter_cost(1, rate)


def request_charge_line(cost: Decimal) -> ChargeLine:
    return {"meter": "request", "units": 1, "unit_rate": float(cost), "cost": float(cost)}


def price_request(pricing: typing.Any) -> tuple[Decimal, dict[str, int], list[ChargeLine]]:
    """A free request carries no charge line, so the breakdown never shows a billed meter explaining
    a charge that did not happen.
    """
    cost = quantize_cost(request_cost(pricing))
    return cost, {"requests": 1}, [request_charge_line(cost)] if cost else []


PriceKind = typing.Literal["price", "reasoning", "cache_read", "cache_write", "cache_storage"]
"""Which price of one slot a meter reads: the base price, or its reasoning, cache read, write or storage price."""

Direction = typing.Literal["input", "output"]


@dataclass(frozen=True)
class UnitRate:
    unit: PriceUnit
    price: Decimal

    def cost(self, quantity: int | Decimal) -> Decimal:
        return unit_cost(quantity, self.unit, self.price)

    def charge_line(self, meter: str, quantity: int | Decimal, cost: Decimal) -> ChargeLine:
        units = int(quantity) if Decimal(quantity) == int(quantity) else float(quantity)
        line: ChargeLine = {"meter": meter, "units": units, "unit": self.unit}
        if PRICE_PER[self.unit] == TOKENS_PER_PRICING_UNIT:
            line["rate_per_million"] = float(self.price)
        else:
            line["unit_rate"] = float(self.price / Decimal(PRICE_PER[self.unit]))
        line["cost"] = float(cost)
        return line


@dataclass(frozen=True)
class UnitCharge:
    cost: Decimal
    lines: list[ChargeLine]


def _quantity(value: int | Decimal) -> Decimal:
    quantity = Decimal(value)
    if not quantity.is_finite() or quantity < 0:
        raise ValueError(f"a quantity to price must be a finite non-negative number, not {value}")
    return quantity


def _estimated(value: int | Decimal) -> Decimal:
    """An estimated quantity, clamped at zero as a token count is, so a hostile value cannot hold a credit."""
    quantity = Decimal(value)
    if not quantity.is_finite():
        raise ValueError(f"an estimated quantity must be a finite number, not {value}")
    return max(quantity, Decimal(0))


def unit_cost(quantity: int | Decimal, unit: PriceUnit, price: Decimal) -> Decimal:
    """``quantity`` may be fractional, as seconds and megapixels are, but must be finite and non-
    negative.
    """
    return (_quantity(quantity) * price) / Decimal(PRICE_PER[unit])


def slot_price(pricing: ModelsDevPricing, modality: str, direction: Direction) -> ModelsDevUnitPrice | None:
    prices = pricing.modalities.get(modality)
    if prices is None:
        return None
    return prices.input if direction == "input" else prices.output


def unit_rate(
    price: ModelsDevUnitPrice, kind: PriceKind = "price", *, cache_write_ttl: str | None = None
) -> UnitRate | None:
    """A slot in a unit no meter knows prices nothing: a new upstream unit is never billed as
    tokens.
    """
    unit = models_dev_unit(price.unit)
    if unit is None:
        return None
    cache = price.cache
    value: object
    if kind == "price":
        value = price.price
    elif kind == "reasoning":
        value = price.reasoning
    elif cache is None:
        value = None
    elif kind == "cache_read":
        value = cache.read
    elif kind == "cache_storage":
        value = cache.storage
    else:
        # A TTL price that is no believable price reads as absent, so the TTL bills as a plain write.
        listed = next((write for ttl, write in cache.write_ttls if ttl == cache_write_ttl), None)
        value = listed if to_decimal(listed) is not None else cache.write
    rate = to_decimal(value)
    return None if rate is None else UnitRate(unit, rate)


def web_search_rate(pricing: ModelsDevPricing) -> UnitRate | None:
    if pricing.web_search is None:
        return None
    rate = to_decimal(pricing.web_search.price)
    return None if rate is None else UnitRate("web_search", rate)


def charge_unit(rate: UnitRate, meter: str, quantity: int | Decimal) -> UnitCharge:
    """Not rounded: a caller pricing several meters into one row sums exact amounts and applies
    quantize_cost once.
    """
    quantity = _quantity(quantity)
    cost = rate.cost(quantity)
    return UnitCharge(cost, [rate.charge_line(meter, quantity, cost)] if quantity else [])


def charge_unit_price(
    price: ModelsDevUnitPrice,
    quantity: int | Decimal,
    *,
    meter: str,
    kind: PriceKind = "price",
    cache_write_ttl: str | None = None,
) -> UnitCharge | None:
    rate = unit_rate(price, kind, cache_write_ttl=cache_write_ttl)
    return None if rate is None else charge_unit(rate, meter, quantity)


def estimate_unit_cost(
    price: ModelsDevUnitPrice, quantity: int | Decimal, *, cache_write_ttl: str | None = None
) -> Decimal:
    """Every unit could bill at the base, reasoning, cache read or cache write price, so the bound
    is the dearest of them.
    """
    kinds: tuple[PriceKind, ...] = ("price", "reasoning", "cache_read")
    if cache_write_ttl is not None:
        kinds = (*kinds, "cache_write")
    rates = [rate for kind in kinds if (rate := unit_rate(price, kind, cache_write_ttl=cache_write_ttl)) is not None]
    if not rates:
        return Decimal(0)
    dearest = max(rates, key=lambda rate: rate.price)
    return quantize_cost(dearest.cost(_estimated(quantity)))


def _price_meters(
    rates: Rates,
    usage: BillableUsage,
) -> tuple[Decimal, dict[str, int], list[ChargeLine]]:
    """A meter with no configured rate leaves its tokens in fresh input, so an unpriced cache meter
    costs the input rate, not nothing.
    """
    one_hour_write_tokens = usage.cache_write_1h_tokens if rates.cache_write_1h_price_per_million is not None else 0

    fresh_input_tokens = usage.total_input_tokens
    if rates.cache_read_price_per_million is not None:
        fresh_input_tokens -= usage.cache_read_tokens
    if rates.cache_write_price_per_million is not None:
        fresh_input_tokens -= usage.cache_write_tokens

    meters = {
        "total_input_tokens": usage.total_input_tokens,
        "fresh_input_tokens": fresh_input_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cache_write_1h_tokens": usage.cache_write_1h_tokens,
        "completion_tokens": usage.completion_tokens,
    }
    image_output_tokens = usage.image_output_tokens if rates.image_output_price_per_million is not None else 0
    if image_output_tokens:
        meters["image_output_tokens"] = image_output_tokens
    lines: list[ChargeLine] = []
    cost = Decimal(0)

    def charge(meter: str, units: int, rate: Decimal) -> None:
        nonlocal cost
        amount = meter_cost(units, rate)
        cost += amount
        if units:
            lines.append(_charge_line(meter, units, rate, amount))

    charge("input", fresh_input_tokens, rates.input_price_per_million)
    charge("output", usage.completion_tokens - image_output_tokens, rates.output_price_per_million)
    if rates.image_output_price_per_million is not None:
        charge("image_output", image_output_tokens, rates.image_output_price_per_million)
    if rates.cache_read_price_per_million is not None:
        charge("cache_read", usage.cache_read_tokens, rates.cache_read_price_per_million)
    if rates.cache_write_price_per_million is not None:
        charge("cache_write", usage.cache_write_tokens - one_hour_write_tokens, rates.cache_write_price_per_million)
    if rates.cache_write_1h_price_per_million is not None:
        charge("cache_write_1h", one_hour_write_tokens, rates.cache_write_1h_price_per_million)
    return cost, meters, lines


def price_billable_usage(
    pricing: typing.Any,
    usage: BillableUsage,
) -> tuple[Decimal, dict[str, int], list[ChargeLine]]:
    """Charge lines carry unrounded per-meter amounts, so a breakdown can differ from the row total
    by under half a micro-dollar.
    """
    return price_at_rates(effective_rates(pricing, usage.total_input_tokens), usage)


def price_at_rates(rates: Rates, usage: BillableUsage) -> tuple[Decimal, dict[str, int], list[ChargeLine]]:
    cost, meters, lines = _price_meters(rates, usage)
    return quantize_cost(cost), meters, lines


def calculate_metered_cost(
    pricing: typing.Any,
    usage: CompletionUsage,
) -> tuple[Decimal, dict[str, int], list[ChargeLine]]:
    return price_billable_usage(pricing, billable_usage_of(usage))


def calculate_token_cost(
    pricing: typing.Any,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_tokens_included: bool,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    quantize: bool = True,
) -> Decimal:
    """``quantize=False`` returns the exact amount; a caller summing sub-amounts into one row must
    round once or a batch shows a shortfall.
    """
    usage = billable_usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cache_write_1h_tokens=cache_write_1h_tokens,
        cache_tokens_included=cache_tokens_included,
    )
    cost, _, _ = _price_meters(effective_rates(pricing, usage.total_input_tokens), usage)
    return quantize_cost(cost) if quantize else cost


def estimate_metered_cost(
    pricing: typing.Any,
    *,
    estimated_input_tokens: int,
    estimated_output_tokens: int,
    cache_write_ttl: typing.Literal["5m", "1h"] | None = None,
    estimated_units: int | Decimal | None = None,
) -> Decimal:
    """The estimate must bound every rate a token could bill at, cache read included, since an
    under-bound is a budget hole.
    """
    if priced_per_request(pricing):
        return quantize_cost(request_cost(pricing))
    input_tokens = max(estimated_input_tokens, 0)
    unit = current_unit_name(getattr(pricing, "unit", None)) or "token"
    if unit != "token" and estimated_units is not None:
        rates = effective_rates(pricing, input_tokens)
        per_unit = [
            rates.input_price_per_million,
            rates.output_price_per_million,
            rates.cache_read_price_per_million,
        ]
        if cache_write_ttl is not None:
            per_unit.append(rates.cache_write_price_per_million)
        if cache_write_ttl == "1h":
            per_unit.append(rates.cache_write_1h_price_per_million)
        return quantize_cost(
            meter_cost(_estimated(estimated_units), max(rate for rate in per_unit if rate is not None))
        )
    output_tokens = max(estimated_output_tokens, 0)
    rates = effective_rates(pricing, input_tokens)

    # An unpriced meter bills at the input rate, so the input rate is the floor and every rate a
    # prompt token could attract raises it.
    candidate_rates = [rates.input_price_per_million]
    if rates.cache_read_price_per_million is not None:
        candidate_rates.append(rates.cache_read_price_per_million)
    if cache_write_ttl is not None and rates.cache_write_price_per_million is not None:
        candidate_rates.append(rates.cache_write_price_per_million)
    if cache_write_ttl == "1h" and rates.cache_write_1h_price_per_million is not None:
        candidate_rates.append(rates.cache_write_1h_price_per_million)
    per_input_token_rate = max(candidate_rates)

    # Any output token may be an image one, so it is held at the dearer of the two output prices.
    per_output_token_rate = max(
        rate for rate in (rates.output_price_per_million, rates.image_output_price_per_million) if rate is not None
    )
    estimate = meter_cost(input_tokens, per_input_token_rate) + meter_cost(output_tokens, per_output_token_rate)
    return quantize_cost(estimate)
