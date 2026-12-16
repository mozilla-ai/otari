"""Matching overrides merge field by field in order, then every matching multiplier applies; a rule
naming a key no fact answers is skipped.
"""

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from gateway.core.metered_pricing import ChargeLine
from gateway.log_config import logger
from gateway.models.pricing import ModelPricing
from gateway.repositories.pricing import transient_pricing
from gateway.types.models_dev import parse_pricing
from gateway.types.price_rates import column_paths, columns_from_pricing
from gateway.types.price_unit import PRICE_UNITS

_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DIRECTIONS = ("input", "output")
_COMPARISONS = ("gt", "gte", "lt", "lte")
# A one-hour cache write is priced from the input price.
_CACHE_METERS = {"cache_read": "read", "cache_write": "write"}

_CACHE_PRICE = {"write_ttls": "write"}

Condition = Mapping[str, Any]


@dataclass(frozen=True)
class PriceFacts:
    """A rule naming a key whose fact is ``None`` is skipped; ``websocket`` is false since Otari
    sends nothing over one.
    """

    context: int | None = None
    service_tier: str | None = None
    resolution: str | None = None
    quality: str | None = None
    style: str | None = None
    aspect_ratio: str | None = None
    duration: int | Decimal | None = None
    at: datetime | None = None
    input_video: bool | None = False
    websocket: bool | None = False
    batch: bool | None = False
    generate_audio: bool | None = None
    region: str | None = None

    def values(self) -> dict[str, object]:
        at = self.at or datetime.now(UTC)
        at = at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
        values: dict[str, object] = {
            "context": self.context,
            "service_tier": self.service_tier,
            "resolution": self.resolution,
            "quality": self.quality,
            "style": self.style,
            "aspect_ratio": self.aspect_ratio,
            "duration": self.duration,
            "date": at.date().isoformat(),
            "utc_days": _DAYS[at.weekday()],
            "utc_hours": at.strftime("%H:%M"),
        }
        unknown_when_none = {
            "input_video": self.input_video,
            "websocket": self.websocket,
            "batch": self.batch,
            "generate_audio": self.generate_audio,
            "region": self.region,
        }
        values.update({key: value for key, value in unknown_when_none.items() if value is not None})
        return values


# A request that says nothing about itself: its clock is read when it is priced.
NO_FACTS = PriceFacts()


@dataclass(frozen=True)
class ResolvedRates:
    document: dict[str, Any]
    rules: Mapping[str, tuple[Condition, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class AppliedRate:
    """``columns`` names the prices the rate columns were read from, or is ``None`` where the row
    kept its own.
    """

    rate: ModelPricing
    rules: Mapping[str, tuple[Condition, ...]] = field(default_factory=dict)
    columns: tuple[str, str | None] | None = None

    def explain(self, lines: Sequence[ChargeLine], *, path: str | None = None) -> list[ChargeLine]:
        """Without ``path``, each line bills at the price the columns were read from: ``output`` at
        output, cache at its cache price, the rest at input.
        """
        explained: list[ChargeLine] = []
        for line in lines:
            found = self.rules.get(path if path is not None else self._column_path(line) or "")
            explained.append({**line, "rules": [dict(rule) for rule in found]} if found else line)
        return explained

    def _column_path(self, line: ChargeLine) -> str | None:
        if line.get("meter") == "image_output":
            return "image.output"
        if self.columns is None:
            return None
        given, made = self.columns
        meter = line.get("meter")
        if meter == "output":
            return made
        return f"{given}.cache.{_CACHE_METERS[meter]}" if meter in _CACHE_METERS else given


def resolve_rates(document: Mapping[str, Any], facts: PriceFacts) -> ResolvedRates:
    values = facts.values()
    rules: dict[str, list[Condition]] = {}
    resolved: dict[str, Any] = {}
    for key, entry in document.items():
        if key == "multipliers":
            continue
        if key == "web_search":
            resolved[key] = _resolved_price(entry, values, rules, key)
        elif isinstance(entry, Mapping):
            resolved[key] = {
                direction: _resolved_price(price, values, rules, f"{key}.{direction}")
                if direction in _DIRECTIONS
                else copy.deepcopy(price)
                for direction, price in entry.items()
            }
        else:
            resolved[key] = copy.deepcopy(entry)
    multipliers = document.get("multipliers")
    for multiplier in multipliers if isinstance(multipliers, (list, tuple)) else ():
        if not isinstance(multiplier, Mapping) or not _a_factor(factor := multiplier.get("factor")):
            continue
        when = multiplier.get("when")
        if _holds(when, values) is not True:
            continue
        for path in dict.fromkeys(path for path, steps in _price_paths(resolved) if _reaches(factor, steps)):
            rules.setdefault(path, []).append(_plain(when))
        resolved = _scaled(resolved, factor)
    return ResolvedRates(resolved, {path: tuple(found) for path, found in rules.items()})


def apply_rules(rate: ModelPricing, facts: PriceFacts) -> AppliedRate:
    """A row with no block is priced by its columns as stored, and one whose block reads back in
    another unit than the row's keeps its columns.
    """
    if not rate.rates:
        return AppliedRate(rate)
    resolved = resolve_rates(rate.rates, facts)
    unit = rate.unit or "token"
    try:
        pricing, _ = parse_pricing(resolved.document, units=PRICE_UNITS, path="rates")
        columns = columns_from_pricing(pricing)
        paths = column_paths(pricing)
    except (TypeError, ValueError) as exc:
        # A price the rules made that no rate column can hold, such as a tiny multiplier's;
        # the token meters then bill the stored columns.
        logger.warning("The price of %s under its rules cannot be billed by its columns: %s", rate.model_key, exc)
        columns, paths = None, None
    if columns is None or columns.unit != unit:
        return AppliedRate(transient_pricing(rate, rates=resolved.document), resolved.rules)
    applied = transient_pricing(
        rate,
        rates=resolved.document,
        input_price_per_million=columns.input_price_per_million,
        output_price_per_million=columns.output_price_per_million,
        cache_read_price_per_million=columns.cache_read_price_per_million,
        cache_write_price_per_million=columns.cache_write_price_per_million,
        pricing_tiers=[dict(tier) for tier in columns.pricing_tiers],
    )
    return AppliedRate(applied, resolved.rules, paths)


def _resolved_price(price: object, values: Mapping[str, object], rules: dict[str, list[Condition]], path: str) -> Any:
    if not isinstance(price, Mapping):
        return copy.deepcopy(price)
    resolved = {key: copy.deepcopy(value) for key, value in price.items() if key != "overrides"}
    overrides = price.get("overrides")
    for override in overrides if isinstance(overrides, (list, tuple)) else ():
        if not isinstance(override, Mapping):
            continue
        when = override.get("when")
        if _holds(when, values) is not True:
            continue
        fields = {key: value for key, value in override.items() if key not in ("when", "unit", "overrides")}
        _merge(resolved, fields)
        for changed in dict.fromkeys(_changed_paths(fields, path)):
            rules.setdefault(changed, []).append(_plain(when))
    return resolved


def _changed_paths(fields: Mapping[str, Any], path: str) -> list[str]:
    changed: list[str] = []
    for key, value in fields.items():
        if key == "cache" and isinstance(value, Mapping):
            changed.extend(f"{path}.cache.{_CACHE_PRICE.get(name, name)}" for name in value)
        else:
            changed.append(path)
    return changed


def _merge(target: dict[str, Any], source: Mapping[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), Mapping):
            inner = dict(target[key])
            _merge(inner, value)
            target[key] = inner
        else:
            target[key] = copy.deepcopy(value)


def _holds(when: object, values: Mapping[str, object]) -> bool | None:
    """Every key is read before the answer is given, so a rule naming an unknown key anywhere is
    skipped, not decided by earlier keys.
    """
    if not isinstance(when, Mapping):
        return None
    held = True
    for key, condition in when.items():
        found: bool | None
        if key in ("all", "any"):
            if not isinstance(condition, (list, tuple)):
                return None
            each = [_holds(item, values) for item in condition]
            if any(item is None for item in each):
                return None
            found = all(each) if key == "all" else any(each)
        elif key == "not":
            inner = _holds(condition, values)
            found = None if inner is None else not inner
        elif key in values:
            found = _meets(values[key], condition)
        else:
            found = None
        if found is None:
            return None
        held = held and found
    return held


def _meets(value: object, condition: object) -> bool | None:
    if not isinstance(condition, Mapping) or len(condition) != 1:
        return None
    ((operator, operand),) = condition.items()
    if operator == "equals":
        return None if not _scalar(operand) else value is not None and _same(value, operand)
    if operator == "in":
        if not isinstance(operand, (list, tuple)) or not all(_scalar(item) for item in operand):
            return None
        return value is not None and any(_same(value, item) for item in operand)
    if operator in _COMPARISONS:
        if isinstance(operand, bool) or not isinstance(operand, (str, int, float, Decimal)):
            return None
        return _compares(value, operator, operand)
    if operator == "min_items":
        if isinstance(operand, bool) or not isinstance(operand, int) or operand < 0:
            return None
        return isinstance(value, (list, tuple)) and len(value) >= operand
    return None


def _scalar(value: object) -> bool:
    return isinstance(value, (str, bool, int, float, Decimal))


def _same(value: object, operand: object) -> bool:
    """Equal as the models.dev schema compares: text without regard to case."""
    if isinstance(value, bool) or isinstance(operand, bool):
        return isinstance(value, bool) and isinstance(operand, bool) and value == operand
    if (left := _decimal(value)) is not None and (right := _decimal(operand)) is not None:
        return left == right
    return isinstance(value, str) and isinstance(operand, str) and value.casefold() == operand.casefold()


def _compares(value: object, operator: str, operand: object) -> bool:
    left: Any
    right: Any
    if isinstance(value, str) and isinstance(operand, str):
        left, right = value, operand
    elif (left := _decimal(value)) is None or (right := _decimal(operand)) is None:
        return False
    if operator == "gt":
        return bool(left > right)
    if operator == "gte":
        return bool(left >= right)
    if operator == "lt":
        return bool(left < right)
    return bool(left <= right)


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _a_factor(factor: object) -> bool:
    if isinstance(factor, Mapping):
        return bool(factor) and all(_a_factor(item) for item in factor.values())
    number = _decimal(factor)
    return number is not None and number >= 0


def _price_paths(document: Mapping[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
    paths: list[tuple[str, tuple[str, ...]]] = []
    for key, entry in document.items():
        if key == "web_search":
            paths.append((key, (key, "price")))
        elif isinstance(entry, Mapping):
            for direction in _DIRECTIONS:
                price = entry.get(direction)
                if not isinstance(price, Mapping):
                    continue
                paths.append((f"{key}.{direction}", (key, direction, "price")))
                cache = price.get("cache")
                paths.extend(
                    (f"{key}.{direction}.cache.{_CACHE_PRICE.get(name, name)}", (key, direction, "cache", name))
                    for name in (cache if isinstance(cache, Mapping) else ())
                )
    return paths


def _reaches(factor: object, path: tuple[str, ...]) -> bool:
    for step in path:
        if not isinstance(factor, Mapping):
            return True
        if step not in factor:
            return False
        factor = factor[step]
    return True


def _scaled(node: Any, factor: object) -> Any:
    if isinstance(factor, Mapping):
        if not isinstance(node, Mapping):
            return node
        return {key: _scaled(value, factor[key]) if key in factor else value for key, value in node.items()}
    multiple = _decimal(factor)
    return node if multiple is None else _times(node, multiple)


def _times(node: Any, multiple: Decimal) -> Any:
    if isinstance(node, Mapping):
        return {key: value if key == "unit" else _times(value, multiple) for key, value in node.items()}
    number = _decimal(node)
    return node if number is None else number * multiple


def _plain(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value
