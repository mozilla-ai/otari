from collections.abc import Mapping, Sequence
from typing import Any

from gateway.core.metered_pricing import to_decimal
from gateway.types.tool_charges import is_provider_code_execution_key
from gateway.types.traces import SearchChargeLine

_SEARCH_METER = "web_search_calls"
_CODE_METER = "code_execution_calls"


def _listed(entry: Mapping[Any, Any]) -> bool:
    """A search line, or a line of code a model's provider ran; the gateway's own sandbox runs are not listed."""
    meter = entry.get("meter")
    if meter == _SEARCH_METER:
        return True
    label = entry.get("label")
    return meter == _CODE_METER and isinstance(label, str) and is_provider_code_execution_key(label)


def search_charge_lines(breakdown: Sequence[Any]) -> tuple[SearchChargeLine, ...]:
    """A row settled before lines recorded how they were priced reads as not rate-priced, so no
    search node shows its rate.
    """
    lines: list[SearchChargeLine] = []
    for entry in breakdown:
        if not isinstance(entry, Mapping) or not _listed(entry):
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
                per=per if per in ("search", "request", "session") else None,
                estimate=entry.get("estimate") is True,
            )
        )
    return tuple(lines)
