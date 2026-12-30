"""A stored rate as the ``cost`` block models.dev writes, and the six rate columns as its text view.

A price row's ``rates`` holds one ``cost`` block in the document's own shape:
each modality with its ``input`` and ``output`` price, each price with its
``unit``, ``cache``, ``reasoning`` and ``overrides``, ``web_search`` beside the
modalities, and ``multipliers`` beside them. A price in it is per what
:data:`~gateway.types.price_unit.PRICE_PER` says for its unit, as published.
The six columns (the four per-million rates, ``pricing_tiers`` and ``unit``) are
the one view of it an older reader has. :func:`rates_from_columns` writes a
block for a row given as columns, into the slot :data:`_SLOTS` gives the unit,
and :func:`columns_from_rates` reads the columns back out of any block, the
text prices first. A rate's numbers are written exactly and read as
``Decimal``, so money never rounds through a float; :func:`dump_rates` and
:func:`load_rates` are that encoding.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from gateway.types.models_dev import (
    ModelsDevCachePrices,
    ModelsDevCost,
    ModelsDevModalityCost,
    ModelsDevOverride,
    ModelsDevPricing,
    ModelsDevUnitPrice,
    Number,
    condition_problem,
    direction_cost,
    parse_pricing,
    pricing_document,
)
from gateway.types.price_unit import PRICE_PER, PRICE_UNITS, PriceUnit

# The field names of a ``pricing_tiers`` entry: the column shape, which a tier is spelled in.
TIER_THRESHOLD = "min_input_tokens"
TIER_RATES = {
    "input": "input_price_per_million",
    "output": "output_price_per_million",
    "cache_read": "cache_read_price_per_million",
    "cache_write": "cache_write_price_per_million",
}

# The modalities a block prices in, as models.dev prices them; a test pins the bundled catalog to this list.
MODALITIES = ("text", "image", "audio", "video")

RATES_DESCRIPTION = (
    "Every price of the row as a models.dev cost block: each modality's input and output price with its unit, "
    "cache and overrides, web_search beside the modalities, and multipliers. A price is per its unit as "
    "published (one image, one million tokens, one thousand searches). Given instead of the per-million fields, "
    "which are then read out of it; a row always reads back with both."
)

_MILLION = Decimal(1_000_000)
_COLUMN_PLACES = Decimal("0.00000001")
_COLUMN_LIMIT = Decimal(10) ** 10


@dataclass(frozen=True)
class RateColumns:
    """The six rate columns of a price row: the text view of its ``rates``."""

    unit: PriceUnit
    input_price_per_million: Decimal
    output_price_per_million: Decimal
    cache_read_price_per_million: Decimal | None = None
    cache_write_price_per_million: Decimal | None = None
    pricing_tiers: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class _Slot:
    """Where a unit's column rates sit in a block: ``modality`` ``None`` is the ``web_search`` field."""

    modality: str | None
    given: str
    made: str | None


# The slot a rate given as columns is written into. A per-image price is an
# image made, so the input column of an ``image`` rate is the output price and
# its output column has no slot. ``second`` and ``minute`` are stored ahead of
# their meter; audio is the modality that reports them.
_SLOTS: dict[PriceUnit, _Slot] = {
    "token": _Slot("text", "input", "output"),
    "character": _Slot("text", "input", "output"),
    "request": _Slot("text", "input", "output"),
    "image": _Slot("image", "output", None),
    "megapixel": _Slot("image", "output", None),
    "second": _Slot("audio", "input", "output"),
    "minute": _Slot("audio", "input", "output"),
    "web_search": _Slot(None, "input", None),
}

# The order the columns are read out of a block: the text prices first, then
# the one other slot that is priced.
_READ_ORDER: tuple[_Slot, ...] = (
    _Slot("text", "input", "output"),
    _Slot("image", "output", None),
    _Slot("audio", "input", "output"),
    _Slot("video", "output", None),
    _Slot(None, "input", None),
)


def rates_from_columns(columns: RateColumns) -> dict[str, Any]:
    """The ``cost`` block that says what ``columns`` say, in the slot the unit chooses.

    A per-million column becomes a price per the unit's published quantity.
    Each tier becomes an override on context, and the cache rates the input
    price's ``cache``. The output column of a one-price slot (``image``,
    ``megapixel``, ``web_search``) prices nothing that slot reports, so it is
    not carried.
    """
    return _block_at(columns, _SLOTS[columns.unit])


def _block_at(columns: RateColumns, slot: _Slot) -> dict[str, Any]:
    per = Decimal(PRICE_PER[columns.unit]) / _MILLION
    given_overrides: list[ModelsDevOverride] = []
    made_overrides: list[ModelsDevOverride] = []
    for tier in columns.pricing_tiers:
        when: Mapping[str, object] = {"context": {"gte": tier[TIER_THRESHOLD]}}
        cache = _cache(tier.get(TIER_RATES["cache_read"]), tier.get(TIER_RATES["cache_write"]), per)
        price = _published(tier.get(TIER_RATES["input"]), per)
        if price is not None or cache is not None:
            given_overrides.append(ModelsDevOverride(when=when, price=price, cache=cache))
        if (price := _published(tier.get(TIER_RATES["output"]), per)) is not None:
            made_overrides.append(ModelsDevOverride(when=when, price=price))
    given = ModelsDevUnitPrice(
        price=columns.input_price_per_million * per,
        unit=columns.unit,
        cache=_cache(columns.cache_read_price_per_million, columns.cache_write_price_per_million, per),
        overrides=tuple(given_overrides),
    )
    if slot.modality is None:
        return pricing_document(ModelsDevPricing(modalities=MappingProxyType({}), web_search=given))
    prices = {slot.given: given}
    if slot.made is not None:
        prices[slot.made] = ModelsDevUnitPrice(
            price=columns.output_price_per_million * per, unit=columns.unit, overrides=tuple(made_overrides)
        )
    modality = ModelsDevModalityCost(input=prices.get("input"), output=prices.get("output"))
    return pricing_document(ModelsDevPricing(modalities=MappingProxyType({slot.modality: modality})))


def rates_with_columns(
    block: Mapping[str, Any] | None, columns: RateColumns, *, keep_details: bool = True
) -> dict[str, Any]:
    """``block`` with the prices the columns are a view of rewritten from them.

    The other prices are kept while the unit is unchanged, one per a unit not
    known here included; a change of unit keeps only the web search price, which
    is per search. ``keep_details=False`` keeps nothing the columns do not say,
    for a block nobody chose.

    The columns are written where their unit is metered, so that no other price
    is overwritten: see :func:`_written_slots`.
    """
    if not block:
        return rates_from_columns(columns)
    slots, same_unit = _written_slots(block, columns.unit)
    fresh = {key: prices for slot in slots for key, prices in _block_at(columns, slot).items()}
    if not keep_details:
        return fresh
    if not same_unit:
        block = {key: value for key, value in block.items() if key == "web_search"}
    merged = dict(block)
    for key, prices in fresh.items():
        old = block.get(key)
        if key == "web_search":
            merged[key] = _merged_price(old if isinstance(old, Mapping) else None, prices)
        else:
            kept = dict(old) if isinstance(old, Mapping) else {}
            for direction, price in prices.items():
                kept[direction] = _merged_price(kept.get(direction), price)
            merged[key] = kept
    # A one-price slot holds no output price, so there is none to compare.
    held = [name for name in _RATE_FIELDS if slots[0].made is not None or name != TIER_RATES["output"]]
    try:
        read = columns_from_rates(readable_rates(merged))
        # What is read back is rounded to the column's places, so float noise is no difference.
        same = all(getattr(read, name) == _column(getattr(columns, name), Decimal(1)) for name in held)
    except ValueError:
        return fresh
    return merged if same and read.unit == columns.unit else fresh


def _written_slots(block: Mapping[str, Any], unit: PriceUnit) -> tuple[tuple[_Slot, ...], bool]:
    """The slots a write in ``unit`` rewrites, and whether ``block``'s columns are in ``unit``.

    The unit's own slot is the one its meter reads. Videos read video output by
    the second, so a block whose columns are read from there is rewritten there
    instead. Audio priced per character is rewritten too, beside the text input
    speech reads, whichever slot the columns are read from.
    """
    own = _SLOTS[unit]
    pricing, _ = parse_pricing(readable_rates(block), units=PRICE_UNITS, path="rates")
    written = [own]
    if unit == "character":
        audio = pricing.modalities.get("audio")
        speech = None if audio is None else audio.input
        if speech is not None and speech.price is not None and _unit_of(speech) == "character":
            written.append(_Slot("audio", "input", "output"))
    try:
        read = _column_slot(pricing)
    except ValueError:
        return tuple(written), True
    given, made = _prices_in(pricing, read)
    priced = given if given is not None and given.price is not None else made
    if _unit_of(priced) != unit:
        return (own,), False
    if (unit, read.modality) == ("second", "video"):
        return (read,), True
    if (unit, read.modality) == ("character", "audio"):
        return (own, read), True
    return tuple(written), True


def _merged_price(old: Mapping[str, Any] | None, fresh: Mapping[str, Any]) -> dict[str, Any]:
    """``old`` with what the columns say rewritten: price, unit, cache read and write, and the context overrides.

    The rest of ``old`` is in its unit, so where the columns moved the price to
    another unit the fresh price stands alone.
    """
    if not old or (old.get("unit") or "token") != (fresh.get("unit") or "token"):
        return dict(fresh)
    merged = {key: value for key, value in old.items() if key not in ("price", "unit")}
    merged.update({key: fresh[key] for key in ("price", "unit") if key in fresh})
    cache = {key: value for key, value in (old.get("cache") or {}).items() if key not in ("read", "write")}
    cache.update(fresh.get("cache") or {})
    merged.pop("cache", None)
    if cache:
        merged["cache"] = cache
    overrides = [o for o in old.get("overrides") or [] if not _on_context(o)] + list(fresh.get("overrides") or [])
    merged.pop("overrides", None)
    if overrides:
        merged["overrides"] = overrides
    return merged


# What a condition on context can say and a tier still be: from a size of it on.
_TIER_OPERATORS = ("gt", "gte")


def _on_context(override: Mapping[str, Any]) -> bool:
    """A rule on the size of the context starting at a size, which is all a tier can say.

    The columns keep no other operator: ``lt`` and ``lte`` say nothing a tier
    holds, and an operand that is not a number is not a size.
    """
    when = override.get("when")
    if not isinstance(when, Mapping) or set(when) != {"context"}:
        return False
    context = when["context"]
    if not isinstance(context, Mapping) or len(context) != 1:
        return False
    ((operator, operand),) = context.items()
    return operator in _TIER_OPERATORS and isinstance(operand, int | float) and not isinstance(operand, bool)


_RATE_FIELDS = tuple(TIER_RATES.values())


def columns_from_rates(document: Mapping[str, Any]) -> RateColumns:
    """The six columns a ``cost`` block gives: its text prices, else the one other slot it prices.

    The unit is the price's own, ``token`` where it gives none, and each price
    is scaled back to per million of it. The overrides on context become the
    tiers, each carrying the base rates it does not replace.

    Raises:
        ValueError: The block cannot be read, prices nothing a column can hold,
            prices text input and output in different units, or holds a rate
            no column can.
    """
    pricing, issues = parse_pricing(document, units=PRICE_UNITS, path="rates")
    if issues.count:
        raise ValueError(f"rates cannot be read: {'; '.join(issues.examples)}")
    if issues.unknown_units:
        raise ValueError(f"rates name a unit not known here: {', '.join(issues.unknown_units)}")
    return columns_from_pricing(pricing)


def columns_from_pricing(pricing: ModelsDevPricing) -> RateColumns:
    """The six columns a parsed ``cost`` block gives, as :func:`columns_from_rates` reads them from a document.

    Raises:
        ValueError: The block prices nothing a column can hold, prices text
            input and output in different units, or holds a rate no column can.
    """
    slot = _column_slot(pricing)
    given, made = _prices_in(pricing, slot)
    priced = [price for price in (given, made) if price is not None and price.price is not None]
    unit = _unit_of(priced[0])
    # An unpriced object that names a unit or carries a cache price is in a unit too; an empty one is not.
    in_a_unit = [p for p in (given, made) if p is not None and (p.price is not None or p.unit or p.cache)]
    if any(_unit_of(price) != unit for price in in_a_unit):
        raise ValueError(f"rates price {slot.modality} input and output in different units")
    return _columns(direction_cost(given, made), unit)


def column_paths(pricing: ModelsDevPricing) -> tuple[str, str | None]:
    """The paths of the prices the columns are read from: the input columns' price, and the output column's.

    A path is a modality and a direction (``text.input``), or ``web_search``.
    The output column of a one-price slot reads no price, so its path is ``None``.

    Raises:
        ValueError: The block prices nothing a column can hold.
    """
    slot = _column_slot(pricing)
    if slot.modality is None:
        return "web_search", None
    return f"{slot.modality}.{slot.given}", None if slot.made is None else f"{slot.modality}.{slot.made}"


def _column_slot(pricing: ModelsDevPricing) -> _Slot:
    """The slot the columns are read from: the text prices, else the first other slot that is priced."""
    for slot in _READ_ORDER:
        given, made = _prices_in(pricing, slot)
        if any(price is not None and price.price is not None for price in (given, made)):
            return slot
    raise ValueError("rates price nothing a rate column can hold: no text, image, audio, video or web_search price")


def dump_rates(document: Mapping[str, Any]) -> str:
    """``document`` as JSON, every number written exactly and in the order given."""
    return _dump(document)


def load_rates(text: str) -> dict[str, Any]:
    """The JSON object ``text`` holds, its numbers as ``Decimal``.

    Raises:
        ValueError: ``text`` is not a JSON object.
    """
    document = json.loads(text, parse_float=Decimal, parse_int=Decimal)
    if not isinstance(document, dict):
        raise ValueError("rates are not a JSON object")
    return document


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _numbers(value: Any) -> Any:
    """``value`` with each ``Decimal`` a row holds as the JSON number it was, for the untyped part of a block."""
    if isinstance(value, dict):
        return {key: _numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_numbers(item) for item in value]
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value


def _a_price(value: Any) -> Any:
    """``value`` where every leaf is a finite number, zero or more; the refusal names the first that is not."""
    if isinstance(value, dict):
        for item in value.values():
            _a_price(item)
    elif isinstance(value, bool) or not isinstance(value, (int, float, Decimal)) or not _finite(value) or value < 0:
        raise ValueError(f"a price is a finite number, zero or more, not {value!r}")
    return value


def stored_rates(document: Mapping[str, Any]) -> "RatesDocument":
    """A row's block as the wire shows it, its rules taken as stored.

    A block is held to models.dev's conditions when it is written, not when it
    is read back: a seeded row keeps the catalog's block whole, which may name
    a condition or a unit models.dev added after this version.
    """
    return RatesDocument.model_validate(readable_rates(document), context=_STORED)


def readable_rates(document: Mapping[str, Any]) -> dict[str, Any]:
    """``document`` without the prices per a unit not known here, which neither the wire model nor a
    column can hold.
    """

    def known(price: object) -> bool:
        return not isinstance(price, Mapping) or price.get("unit") in (None, *PRICE_UNITS)

    shown: dict[str, Any] = {}
    for key, value in document.items():
        if key == "web_search":
            if known(value):
                shown[key] = value
        elif key != "multipliers" and isinstance(value, Mapping):
            prices = {direction: price for direction, price in value.items() if known(price)}
            if prices or not value:
                shown[key] = prices
        else:
            shown[key] = value
    return shown


# The validation context of a block read back from a row.
_STORED = {"stored": True}


def _condition(when: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
    """``when`` when it is a condition models.dev's schema allows; the refusal names what is not."""
    if isinstance(info.context, Mapping) and info.context.get("stored"):
        return when
    if (problem := condition_problem(when)) is not None:
        raise ValueError(problem)
    return when


def _finite(value: int | float | Decimal) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class CacheRates(_Strict):
    """The cache prices of a price, in its unit."""

    read: float | None = Field(default=None, ge=0, allow_inf_nan=False, description="Price of a cached read.")
    write: float | dict[str, float] | None = Field(
        default=None, description="Price of a cache write: one price, or one per TTL with the default TTL first."
    )
    storage: float | None = Field(default=None, ge=0, allow_inf_nan=False, description="Price of cache storage.")
    explicit: "CacheRates | None" = Field(default=None, description="The prices of explicit caching, where apart.")

    @field_validator("write", mode="before")
    @classmethod
    def _writes_are_prices(cls, value: Any) -> Any:
        return value if value is None else _a_price(value)


class RateOverride(_Strict):
    """The prices that replace a price's own when a condition holds."""

    when: dict[str, Any] = Field(description="The condition, as models.dev writes it.")
    price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reasoning: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cache: CacheRates | None = None

    @field_validator("when", mode="before")
    @classmethod
    def _as_numbers(cls, value: Any) -> Any:
        return _numbers(value)

    @field_validator("when")
    @classmethod
    def _a_condition(cls, value: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
        return _condition(value, info)


class UnitRate(_Strict):
    """One price: of a modality's input or output, or of web search."""

    price: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, description="USD per the unit's published quantity."
    )
    unit: PriceUnit | None = Field(default=None, description="What the price is per; token when omitted.")
    reasoning: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, description="Price of reasoning tokens, where apart."
    )
    cache: CacheRates | None = None
    overrides: list[RateOverride] = Field(default_factory=list)


class ModalityRates(_Strict):
    """The input and output prices of one modality."""

    input: UnitRate | None = None
    output: UnitRate | None = None


class RateMultiplier(_Strict):
    """A factor applied to every price, or to the prices it names, when a condition holds."""

    when: dict[str, Any] = Field(description="The condition, as models.dev writes it.")
    factor: float | dict[str, Any] = Field(description="One factor for every price, or an object naming the prices.")

    @field_validator("when", "factor", mode="before")
    @classmethod
    def _as_numbers(cls, value: Any) -> Any:
        return _numbers(value)

    @field_validator("when")
    @classmethod
    def _a_condition(cls, value: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
        return _condition(value, info)

    @field_validator("factor", mode="before")
    @classmethod
    def _factors_are_prices(cls, value: Any) -> Any:
        return _a_price(value)


class RatesDocument(BaseModel):
    """A ``cost`` block on the wire: each other key is a modality (``text``, ``image``, ``audio``, ``video``)."""

    # Untyped in the schema on purpose: a typed index signature would hold
    # ``web_search`` and ``multipliers`` to the modality shape in a generated
    # client. Each modality is still read into :class:`ModalityRates` below.
    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, Any]

    web_search: UnitRate | None = None
    multipliers: list[RateMultiplier] = Field(default_factory=list)

    @model_validator(mode="after")
    def _modalities_have_the_shape(self, info: ValidationInfo) -> Self:
        for modality, prices in (self.__pydantic_extra__ or {}).items():
            if not isinstance(prices, ModalityRates):
                self.__pydantic_extra__[modality] = ModalityRates.model_validate(prices, context=info.context)
        return self

    @model_serializer(mode="wrap")
    def _as_given(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """The block as the document writes it: a field left out stays out, on the wire as in a row."""
        document: dict[str, Any] = _without_absent(handler(self))
        return document

    def document(self) -> dict[str, Any]:
        """The block as given, without the fields left out."""
        return self.model_dump()


def _without_absent(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            # A condition is untyped and kept as given, a null in it included.
            key: item if key == "when" else _without_absent(item)
            for key, item in value.items()
            if item is not None and not (key in ("overrides", "multipliers") and item == [])
        }
    if isinstance(value, list):
        return [_without_absent(item) for item in value]
    return value


def _prices_in(pricing: ModelsDevPricing, slot: _Slot) -> tuple[ModelsDevUnitPrice | None, ModelsDevUnitPrice | None]:
    if slot.modality is None:
        return pricing.web_search, None
    prices = pricing.modalities.get(slot.modality)
    if prices is None:
        return None, None
    given = getattr(prices, slot.given)
    made = None if slot.made is None else getattr(prices, slot.made)
    return given, made


def _unit_of(price: ModelsDevUnitPrice | None) -> PriceUnit:
    unit = "token" if price is None or price.unit is None else price.unit
    if unit not in PRICE_UNITS:
        raise ValueError(f"a price per {unit} is not in a unit a rate column holds")
    return unit


def _columns(cost: ModelsDevCost, unit: PriceUnit) -> RateColumns:
    per = Decimal(PRICE_PER[unit]) / _MILLION
    return RateColumns(
        unit=unit,
        input_price_per_million=_column(cost.rates.input, per) or Decimal(0),
        output_price_per_million=_column(cost.rates.output, per) or Decimal(0),
        cache_read_price_per_million=_column(cost.rates.cache_read, per),
        cache_write_price_per_million=_column(cost.rates.cache_write, per),
        pricing_tiers=tuple(
            {
                TIER_THRESHOLD: tier.size,
                **{
                    TIER_RATES[name]: float(rate)
                    for name in TIER_RATES
                    if (rate := _column(getattr(tier.rates, name), per)) is not None
                },
            }
            for tier in cost.tiers
        ),
    )


def _column(price: Number | None, per: Decimal) -> Decimal | None:
    """A published price as a per-million column, rounded as the column is; ``None`` stays absent."""
    if price is None:
        return None
    try:
        column = (Decimal(str(price)) / per).quantize(_COLUMN_PLACES)
    except InvalidOperation:
        raise ValueError(f"a rate of {price} per unit does not fit a rate column") from None
    if not 0 <= column < _COLUMN_LIMIT:
        raise ValueError(f"a rate of {price} per unit does not fit a rate column")
    if column == 0 and Decimal(str(price)) > 0:
        raise ValueError(f"a rate of {price} per unit is too small for a rate column, which holds eight decimals")
    return column


def _published(column: object, per: Decimal) -> Decimal | None:
    """A per-million column as a published price."""
    return None if column is None else Decimal(str(column)) * per


def _cache(read: object, write: object, per: Decimal) -> ModelsDevCachePrices | None:
    if read is None and write is None:
        return None
    return ModelsDevCachePrices(read=_published(read, per), write=_published(write, per))


def _dump(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _number_text(Decimal(repr(value)))
    if isinstance(value, Decimal):
        return _number_text(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, Mapping):
        return "{" + ",".join(f"{json.dumps(str(key))}:{_dump(item)}" for key, item in value.items()) + "}"
    if isinstance(value, Sequence):
        return "[" + ",".join(_dump(item) for item in value) + "]"
    raise TypeError(f"rates cannot hold a {type(value).__name__}")


def _number_text(number: Decimal) -> str:
    if not number.is_finite():
        raise ValueError("rates cannot hold a number that is not finite")
    return format(number.normalize(), "f")
