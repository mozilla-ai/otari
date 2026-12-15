"""The web search lines of a settled row's ``pricing_breakdown``, as much of each as a trace shows."""

from collections.abc import Mapping, Sequence
from typing import Any

from gateway.core.metered_pricing import to_decimal
from gateway.types.traces import SearchChargeLine

_SEARCH_METER = "web_search_calls"


def search_charge_lines(breakdown: Sequence[Any]) -> tuple[SearchChargeLine, ...]:
    """Each well-formed web search line of ``breakdown``; a line missing a field it needs is left out.

    A row settled before lines said how they were priced reads as not rate-priced,
    billed per nothing, so no search node shows its rate.
    """
    lines: list[SearchChargeLine] = []
    for entry in breakdown:
        if not isinstance(entry, Mapping) or entry.get("meter") != _SEARCH_METER:
            continue
        label, units = entry.get("label"), entry.get("units")
        unit_rate, cost = to_decimal(entry.get("unit_rate")), to_decimal(entry.get("cost"))
        if not isinstance(label, str) or type(units) is not int or unit_rate is None or cost is None:
            continue
        per = entry.get("per")
        lines.append(
            SearchChargeLine(
                label=label,
                units=units,
                unit_rate=unit_rate,
                cost=cost,
                deployment_paid=entry.get("deployment_paid") is True,
                rate_priced=entry.get("rate_priced") is True,
                per=per if per in ("search", "request") else None,
            )
        )
    return tuple(lines)
