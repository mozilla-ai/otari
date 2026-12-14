"""What settlement charged for each web search a trace shows, read beside the token-cost estimate, never in it.

A figure is display only: it is never added to a span, turn or session total.
A node shows its line's per-search rate only where that rate is what the one
search cost:

- the line priced every call at one rate, none at a reported cost
  (``rate_priced``), and its provider bills each search (``per == "search"``);
- the line charged something, so an unpriced or free line shows nothing rather
  than a zero;
- the node is a call the provider bills: it succeeded, and for a provider-run
  search the provider is one whose every observed call is a billed search.

The model request a line settled on lists the line's units and cost, so a
charge no node can carry, or units the nodes do not add up to, stays visible.
"""

from collections.abc import Mapping, Sequence
from decimal import Decimal

from gateway.services.traces._charge_labels import charge_label_key
from gateway.services.traces._native_tools import is_native_tool
from gateway.types.tool_charges import PROVIDER_WEB_SEARCH_TOOL, provider_web_search_label
from gateway.types.trace_views import SearchCharge
from gateway.types.traces import SearchChargeLine, SpanRecord

# Providers whose every successful search observation is one search they bill.
# OpenAI is not: a web_search_call may only open or search a page, which is not
# billed, and its spans do not record which it did.
_BILLED_PER_OBSERVATION = frozenset({"anthropic"})


def _per_search_rate(line: SearchChargeLine) -> Decimal | None:
    if line.rate_priced and line.per == "search" and line.cost > 0 and line.unit_rate > 0:
        return line.unit_rate
    return None


def _charge(lines: Sequence[SearchChargeLine], label_key: str) -> SearchCharge | None:
    """The per-search charge of the one matching line, or None where there is not exactly one."""
    matching = [line for line in lines if charge_label_key(line.label) == label_key]
    if len(matching) != 1:
        return None
    rate = _per_search_rate(matching[0])
    return SearchCharge(amount=rate, label=matching[0].label) if rate is not None else None


def search_charges(
    spans: Sequence[SpanRecord], lines: Mapping[str, tuple[SearchChargeLine, ...]]
) -> tuple[dict[str, SearchCharge], dict[str, tuple[SearchChargeLine, ...]]]:
    """Each search node's charge, and each model request's charged search lines, by span id.

    ``lines`` holds the web search lines of each settled usage row, by the id of
    the model request span that row recorded.
    """
    attempts = {span.span_id: span for span in spans if span.kind == "llm" and span.origin == "gateway"}
    shown = {
        span_id: charged
        for span_id, found in lines.items()
        if span_id in attempts and (charged := tuple(line for line in found if line.cost > 0))
    }
    # A request's gateway-run tools settle on one of its rows, whichever attempt ran them.
    by_request: dict[str, list[SearchChargeLine]] = {}
    for span_id, attempt in attempts.items():
        if attempt.request_id is not None:
            by_request.setdefault(attempt.request_id, []).extend(lines.get(span_id, ()))
    charges: dict[str, SearchCharge] = {}
    for span in spans:
        if span.kind != "tool" or span.origin != "gateway" or span.outcome != "ok":
            continue
        charge: SearchCharge | None = None
        if is_native_tool(span):
            if (
                span.tool_name == PROVIDER_WEB_SEARCH_TOOL
                and span.provider in _BILLED_PER_OBSERVATION
                and span.parent_span_id in attempts
                and span.provider is not None
            ):
                charge = _charge(lines.get(span.parent_span_id or "", ()), provider_web_search_label(span.provider))
        elif isinstance(label := span.attributes.get("otari.tool.charge_label"), str) and span.request_id:
            charge = _charge(by_request.get(span.request_id, ()), label)
        if charge is not None:
            charges[span.span_id] = charge
    return charges, shown
