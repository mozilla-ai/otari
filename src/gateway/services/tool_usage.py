"""Per-request accounting for tools the gateway runs itself.

A gateway-run tool call (``otari_web_search`` → the tools domain's ``WebSearchBackend``,
``otari_code_execution`` → :class:`~gateway.services.sandbox_backend.SandboxBackend`,
or any MCP tool) costs the operator real money at a search provider, a sandbox,
or an MCP server, and until now none of it was recorded: the request's usage row
carried tokens only. :class:`ToolUsageTally` is the one place those calls are
counted, so settlement can price them onto the row that caused them.

One tally belongs to one request, never to a backend::

      route ──▶ ToolUsageTally() ──▶ backend(tally=…) ──▶ call_tool() ──▶ record
                      │
                      └──▶ settlement reads meters() ──▶ billing_meters["tools"]

Ownership matters because the streaming path tears the backend down while the
response is still being settled: ``_eager_backend_stream``'s ``finally`` runs as
the stream is exhausted, and ``streaming_generator`` only awaits ``on_complete``
afterwards. A tally stashed on the backend would be read after teardown.

Billable vs failed is decided on the ``[tool error]`` sentinel rather than on an
exception: ``MCPClientPool``, ``SandboxBackend`` and the web search and fetch backends
return the sentinel as a normal value. A failed call is counted and never billed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Protocol

from gateway.core.metered_pricing import to_decimal
from gateway.models.money import MAX_USD_COST
from gateway.types.tool_charges import (
    PROVIDER_WEB_SEARCH_TOOL,
    LabelCalls,
    RateKey,
    gateway_tool_pricing_key,
    provider_web_search_label,
)

# Every tool backend marks a recoverable failure by prefixing the string it hands
# back to the model. The tool loop's own error path uses the same prefix, so this
# is the single vocabulary for "the call ran but did not work".
TOOL_ERROR_SENTINEL = "[tool error]"

# What the model sees for a call :meth:`ToolUsageTally.admit` refused. It carries the
# sentinel, so the refused call is counted and never billed.
TOOL_BUDGET_EXCEEDED_TEXT = (
    f"{TOOL_ERROR_SENTINEL} budget_exceeded: this call would take the request past a spend limit, so it was not run"
)

# Bounds on what a caller-influenced name can write into the row. An MCP server
# can advertise any number of tools with any names; the row is JSON, not a
# schema, so the caps are enforced here.
MAX_TOOL_NAMES = 32
MAX_TOOL_NAME_CHARS = 64
# Reserved rather than a plausible tool name: MCP tool names come from a
# caller-supplied server, and a server with a tool literally named "other" would
# otherwise have its counts merged into the overflow bucket.
OVERFLOW_TOOL_NAME = "_other"


class ToolSpendGate(Protocol):
    """Holds one gateway-run call's price on the request's budgets before the call runs."""

    async def admit(self, call: LabelCalls) -> bool:
        """Whether ``call``, its calls with no reported cost, fits; calls that do not must not run."""
        ...


def _rate_keys_for(
    tool: str, rate_keys: tuple[RateKey, ...] | None, *, folded_in: bool = False
) -> tuple[RateKey, ...] | None:
    """The rate keys a call prices under, keeping its full ``otari:<tool>`` row when its name is not its meter.

    The meter name is capped and the excess folds into ``_other``, but an
    operator prices the tool under its whole name, so neither would match a row.
    """
    if rate_keys is None and (folded_in or len(tool) > MAX_TOOL_NAME_CHARS):
        return (gateway_tool_pricing_key(tool),)
    return rate_keys


def is_tool_error(result: str) -> bool:
    """True when a tool's return value is the recoverable-failure sentinel."""
    return result.startswith(TOOL_ERROR_SENTINEL)


def _usable_cost(value: Decimal | None) -> Decimal | None:
    cost = to_decimal(value)
    return cost if cost is not None and cost <= MAX_USD_COST else None


@dataclass(slots=True)
class _LabelTotals:
    calls: int = 0
    unreported_calls: int = 0
    reported_cost: Decimal = Decimal(0)
    per_request: bool = False


class ToolUsageTally:
    """Counts one request's gateway-run tool calls, split billable vs failed.

    Accumulates across every attempt of a request. A streaming request that
    falls back to a second provider re-runs its tool calls, and both runs cost
    money, so both are counted: the bill follows the work, not the winner.
    """

    __slots__ = ("_counts", "_labels", "_overflowed", "spend_gate")

    def __init__(self) -> None:
        self._counts: dict[str, dict[str, int]] = {}
        self._labels: dict[tuple[str, str | None, tuple[RateKey, ...] | None, bool | None], _LabelTotals] = {}
        self._overflowed = False
        # Set by the request that owns the tally, where a budget or ceiling applies to it.
        self.spend_gate: ToolSpendGate | None = None

    async def admit(
        self,
        tool: str,
        *,
        label: str | None = None,
        rate_keys: tuple[RateKey, ...] | None = None,
        deployment_paid: bool | None = None,
        calls: int = 1,
    ) -> bool:
        """Whether ``calls`` more calls of ``tool`` may run, each priced as :meth:`record_success` would record it.

        A backend asks before a billed call and answers a refusal with
        :data:`TOOL_BUDGET_EXCEEDED_TEXT`: settlement prices the call only after it
        ran, so without the hold one request could spend past its cap. The pages a
        search reads together are one hold, so ``calls`` is their number.
        """
        if self.spend_gate is None:
            return True
        call = LabelCalls(
            tool=(tool or OVERFLOW_TOOL_NAME)[:MAX_TOOL_NAME_CHARS],
            label=label,
            rate_keys=_rate_keys_for(tool, rate_keys),
            calls=calls,
            unreported_calls=calls,
            reported_cost=Decimal(0),
            deployment_paid=deployment_paid,
        )
        return await self.spend_gate.admit(call)

    def record_result(
        self,
        tool: str,
        text: str,
        *,
        label: str | None = None,
        rate_keys: tuple[RateKey, ...] | None = None,
        cost: Decimal | None = None,
        deployment_paid: bool | None = None,
    ) -> None:
        """Record a call that returned. A failed call is never billed, so the cost it reported is dropped."""
        if is_tool_error(text):
            self._record(tool, failed=True)
            return
        self.record_success(tool, label=label, rate_keys=rate_keys, cost=cost, deployment_paid=deployment_paid)

    def record_success(
        self,
        tool: str,
        *,
        label: str | None = None,
        rate_keys: tuple[RateKey, ...] | None = None,
        cost: Decimal | None = None,
        deployment_paid: bool | None = None,
    ) -> None:
        """Record a call that succeeded, such as a page read to enrich a search's hit.

        The call is kept under its label with its rate keys (see
        :class:`~gateway.types.tool_charges.LabelCalls`), and with the cost its
        provider reported, where ``None`` means it reported none and a rate
        prices the call. A cost that is negative, not finite, or more than a cost
        column holds is unusable: the call reads as unreported. ``deployment_paid``
        says whose account ran the call, which decides whose prices count and
        whether the organization's funds pay for it; ``None`` reads it off the label.
        """
        key = self._record(tool, failed=False)
        rate_keys = _rate_keys_for(tool, rate_keys, folded_in=self._folded_in(tool))
        totals = self._labels.setdefault((key, label, rate_keys, deployment_paid), _LabelTotals())
        totals.calls += 1
        reported = _usable_cost(cost)
        if reported is None:
            totals.unreported_calls += 1
        else:
            totals.reported_cost += reported

    def record_provider_searches(
        self, provider: str, searches: int, *, deployment_paid: bool, per_request: bool = False
    ) -> None:
        """Record searches a model's provider ran itself and bills per search, as Anthropic's search does.

        They are counted under ``web_search`` beside the gateway's own searches and
        priced under the ``<provider>:web_search`` label, at an operator's rate or,
        with default pricing, the provider's list price. ``deployment_paid`` is the
        model call's own, so whose overrides price them follows the credential that
        ran the call, as it does for the call's tokens. ``per_request`` marks a provider
        that bills the request once however many searches it ran, so ``searches`` is
        already that one.
        """
        if searches <= 0:
            return
        key = self._key(PROVIDER_WEB_SEARCH_TOOL)
        self._counts.setdefault(key, {"billed": 0, "errors": 0})["billed"] += searches
        label = provider_web_search_label(provider)
        totals = self._labels.setdefault((key, label, (label,), deployment_paid), _LabelTotals())
        totals.calls += searches
        totals.unreported_calls += searches
        totals.per_request = totals.per_request or per_request

    def copy(self) -> ToolUsageTally:
        """An independent tally holding the same calls, under the same spend gate."""
        clone = ToolUsageTally()
        clone._counts = {tool: dict(entry) for tool, entry in self._counts.items()}
        clone._labels = {key: replace(totals) for key, totals in self._labels.items()}
        clone._overflowed = self._overflowed
        clone.spend_gate = self.spend_gate
        return clone

    def record_failure(self, tool: str) -> None:
        """Record a call that raised. Counted, never billed."""
        self._record(tool, failed=True)

    def _record(self, tool: str, *, failed: bool) -> str:
        key = self._key(tool)
        entry = self._counts.setdefault(key, {"billed": 0, "errors": 0})
        entry["errors" if failed else "billed"] += 1
        return key

    def _key(self, tool: str) -> str:
        name = (tool or OVERFLOW_TOOL_NAME)[:MAX_TOOL_NAME_CHARS]
        if name in self._counts:
            return name
        if len(self._counts) >= MAX_TOOL_NAMES:
            self._overflowed = True
            return OVERFLOW_TOOL_NAME
        return name

    def _folded_in(self, tool: str) -> bool:
        """True when ``tool`` has no meter of its own, and so counts under ``_other``."""
        name = (tool or OVERFLOW_TOOL_NAME)[:MAX_TOOL_NAME_CHARS]
        return name != OVERFLOW_TOOL_NAME and name not in self._counts

    @property
    def overflowed(self) -> bool:
        """True when distinct tool names hit the cap and folded into ``other``."""
        return self._overflowed

    def is_empty(self) -> bool:
        return not self._counts

    def label_calls(self) -> list[LabelCalls]:
        """Successful calls per tool and label, the units settlement prices."""
        return [
            LabelCalls(
                tool=tool,
                label=label,
                rate_keys=rate_keys,
                calls=totals.calls,
                unreported_calls=totals.unreported_calls,
                reported_cost=totals.reported_cost,
                deployment_paid=deployment_paid,
                per_request=totals.per_request,
            )
            for (tool, label, rate_keys, deployment_paid), totals in self._labels.items()
        ]

    def meters(self) -> dict[str, dict[str, float]]:
        """The nested meter payload, sorted so a row's JSON is stable.

        Settlement adds a ``unit_rate`` per tool after pricing, which is why the
        value type is not int-only.
        """
        return {tool: dict(self._counts[tool]) for tool in sorted(self._counts)}
