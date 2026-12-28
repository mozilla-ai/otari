"""A deployment-paid call takes only an operator-set override; an organization's own override could
set the deployment's cost to zero.
"""

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any, NamedTuple

from gateway.core.metered_pricing import quantize_cost
from gateway.models.pricing import ModelPricing, PriceSource
from gateway.services.pricing._price_rules import NO_FACTS, Condition, PriceFacts, apply_rules
from gateway.services.pricing._slot_pricing import search_rate
from gateway.types.tool_charges import (
    GATEWAY_TOOL_PRICING_PROVIDER,
    ORGANIZATION_KEY_LABEL_PREFIX,
    PROVIDER_WEB_SEARCH_TOOL,
    LabelCalls,
    RateKey,
    gateway_tool_pricing_key,
    is_provider_code_execution_key,
    is_provider_run,
)

# Anthropic and OpenAI list $10 per 1,000 searches, used when the operator set no rate, as
# models.dev prices a model.
# Tinfoil lists $0.05 per request that searched, once however many searches it ran
# (https://docs.tinfoil.sh/guides/web-search), read 2026-12-11.
# Code a provider runs in its own container is billed by container time, which no
# provider reports, so its list price is the least one session can cost: an
# estimate. OpenAI: $0.03 per 20-minute session of a 1 GB container, billed by the
# minute with a 5-minute minimum (https://developers.openai.com/api/docs/pricing),
# read 2026-12-16. Anthropic has none: its first 1,550 container hours per
# organization a month are free, which the response does not say, so most sessions
# cost nothing (https://platform.claude.com/docs/en/about-claude/pricing).
PROVIDER_TOOL_LIST_PRICES: Mapping[str, Decimal] = {
    "anthropic:web_search": Decimal("0.01"),
    "openai:web_search": Decimal("0.01"),
    "tinfoil:web_search": Decimal("0.05"),
    "openai:code_execution": Decimal("0.03") * 5 / 20,
}

# Gemini 2.5 and earlier bill Google Search grounding per prompt, however many queries ran; Gemini 3
# bills each query.
_PER_PROMPT_SEARCH_MODEL = re.compile(r"(?:^|/)gemini-[12][.-]")


def bills_searches_per_request(model: str) -> bool:
    return _PER_PROMPT_SEARCH_MODEL.search(model) is not None


def billed_provider_searches(model: str, searches: int) -> int:
    if bills_searches_per_request(model):
        return min(searches, 1)
    return searches


class ToolRate(NamedTuple):
    rate_key: RateKey
    unit_rate: Decimal
    source: PriceSource
    # True when an instance's rate is stored under its old ``<provider>:<instance>`` model-kind key.
    old_key: bool = False
    rules: tuple[Condition, ...] = ()


class ModelSearchRate(NamedTuple):
    unit_rate: Decimal
    source: PriceSource
    rules: tuple[Condition, ...] = ()


def model_search_rate(
    rate: ModelPricing | None, source: PriceSource, *, facts: PriceFacts = NO_FACTS
) -> ModelSearchRate | None:
    """The catalog prices a provider's search beside the model, per thousand, so it is used where
    the operator priced no ``<provider>:web_search`` row.
    """
    if rate is None:
        return None
    applied = apply_rules(rate, facts)
    found = search_rate(applied.rate)
    return None if found is None else ModelSearchRate(found.cost(1), source, applied.rules.get("web_search", ()))


class ToolRateLookup(NamedTuple):
    rate_keys: tuple[RateKey, ...]
    # True for a call the deployment pays for, which only the operator's override prices.
    operator_set_only: bool


class UnpricedToolLabel(NamedTuple):
    tool: str
    label: str
    rate_key: RateKey
    calls: int


class ToolCharges(NamedTuple):
    """Provider searches and code sessions count toward the model call's total,
    not the ``deployment_paid_tools`` split.
    """

    total: Decimal
    lines: list[dict[str, Any]]
    unit_rates: dict[str, Decimal]
    unpriced: list[UnpricedToolLabel]
    deployment_paid_total: Decimal
    deployment_paid_tools: dict[str, tuple[int, Decimal]]


def paid_by_the_deployment(label: str | None) -> bool:
    """Instance labels and ``builtin:builtin_fetch`` ran on the deployment's account;
    ``org:<provider>``, no label and ``otari:<tool>`` count as not.
    """
    return label is not None and not label.startswith(
        (ORGANIZATION_KEY_LABEL_PREFIX, f"{GATEWAY_TOOL_PRICING_PROVIDER}:")
    )


def tool_rate_lookup(entry: LabelCalls) -> ToolRateLookup | None:
    """Rate keys of ``None`` mean the tool's own ``otari:<tool>`` row; an empty tuple prices
    nothing.
    """
    if entry.calls <= 0 or entry.unreported_calls <= 0:
        return None
    rate_keys = entry.rate_keys if entry.rate_keys is not None else (gateway_tool_pricing_key(entry.tool),)
    return ToolRateLookup(rate_keys, _deployment_paid(entry))


def _deployment_paid(entry: LabelCalls) -> bool:
    return entry.deployment_paid if entry.deployment_paid is not None else paid_by_the_deployment(entry.label)


def charge_tool_calls(calls: Sequence[LabelCalls], rates: Mapping[ToolRateLookup, ToolRate | None]) -> ToolCharges:
    """A tool line carries ``unit_rate`` where a token line carries ``rate_per_million``, which
    tells the UI which unit convention applies.
    """
    # Keyed by tool, label and whose account ran the calls, so a line says whether the
    # organization's funds were charged for it.
    by_label: dict[tuple[str, str, bool], tuple[int, Decimal]] = {}
    paid_tools: dict[str, tuple[int, Decimal]] = {}
    rules: dict[tuple[str, str, bool], list[Condition]] = {}
    # None once a call had a reported cost, no rate, or a rate another call of the line did not
    # share.
    one_rate: dict[tuple[str, str, bool], Decimal | None] = {}
    per_request: set[tuple[str, str, bool]] = set()
    unpriced: dict[tuple[str, str, RateKey], UnpricedToolLabel] = {}
    for entry in calls:
        if entry.calls <= 0:
            continue
        label = entry.label if entry.label is not None else gateway_tool_pricing_key(entry.tool)
        lookup = tool_rate_lookup(entry)
        rate = rates.get(lookup) if lookup is not None else None
        cost = entry.reported_cost + entry.unreported_calls * (rate.unit_rate if rate is not None else Decimal(0))
        line = (entry.tool, label, _deployment_paid(entry))
        units, label_cost = by_label.get(line, (0, Decimal(0)))
        by_label[line] = (units + entry.calls, label_cost + cost)
        entry_rate = rate.unit_rate if rate is not None and entry.unreported_calls == entry.calls else None
        one_rate[line] = entry_rate if one_rate.get(line, entry_rate) == entry_rate else None
        if entry.per_request:
            per_request.add(line)
        if _deployment_paid(entry) and not is_provider_run(entry.label, entry.rate_keys):
            tool_key = gateway_tool_pricing_key(entry.tool)
            tool_calls, tool_cost = paid_tools.get(tool_key, (0, Decimal(0)))
            paid_tools[tool_key] = (tool_calls + entry.calls, tool_cost + cost)
        if rate is not None and entry.unreported_calls > 0:
            found = rules.setdefault(line, [])
            seen = list(found)
            found.extend(rule for rule in rate.rules if rule not in seen)
        if lookup is not None and lookup.rate_keys and rate is None:
            first = lookup.rate_keys[0]
            previous = unpriced.get((entry.tool, label, first))
            unpriced[(entry.tool, label, first)] = UnpricedToolLabel(
                entry.tool, label, first, entry.unreported_calls + (previous.calls if previous else 0)
            )

    # ``float`` for the JSON charge line; the returned total that settles the
    # row stays Decimal.
    lines: list[dict[str, Any]] = []
    for key, (units, cost) in sorted(by_label.items()):
        tool, label, paid = key
        charge_line: dict[str, Any] = {
            "meter": f"{tool}_calls",
            "label": label,
            "units": units,
            "unit_rate": float(cost / units),
            "cost": float(cost),
            "deployment_paid": paid,
            "rate_priced": one_rate[key] is not None,
        }
        if tool == PROVIDER_WEB_SEARCH_TOOL:
            charge_line["per"] = "request" if key in per_request else "search"
        elif is_provider_code_execution_key(label):
            charge_line["per"] = "session"
            charge_line["estimate"] = True
        if rules.get(key):
            charge_line["rules"] = [dict(rule) for rule in rules[key]]
        lines.append(charge_line)
    by_tool: dict[str, tuple[int, Decimal]] = {}
    for (tool, _label, _paid), (units, cost) in by_label.items():
        tool_units, tool_cost = by_tool.get(tool, (0, Decimal(0)))
        by_tool[tool] = (tool_units + units, tool_cost + cost)
    total = quantize_cost(sum((cost for _units, cost in by_tool.values()), Decimal(0)))
    unit_rates = {tool: cost / units for tool, (units, cost) in by_tool.items()}
    deployment_paid = sum((cost for (_tool, _label, paid), (_units, cost) in by_label.items() if paid), Decimal(0))
    return ToolCharges(
        total,
        lines,
        unit_rates,
        list(unpriced.values()),
        quantize_cost(deployment_paid),
        {key: (calls, quantize_cost(cost)) for key, (calls, cost) in sorted(paid_tools.items())},
    )
