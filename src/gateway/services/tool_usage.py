"""The tally belongs to the request, not a backend, since streaming tears the backend down before
settlement reads it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Protocol

from gateway.core.metered_pricing import to_decimal
from gateway.models.money import MAX_USD_COST
from gateway.types.tool_charges import (
    PROVIDER_CODE_EXECUTION_TOOL,
    PROVIDER_WEB_SEARCH_TOOL,
    LabelCalls,
    RateKey,
    gateway_tool_pricing_key,
    provider_code_execution_label,
    provider_web_search_label,
)

# The tool loop's own error path uses the same prefix, so this is the single vocabulary for the call
# ran but did not work.
TOOL_ERROR_SENTINEL = "[tool error]"

# It carries the sentinel, so the refused call is counted and never billed.
TOOL_BUDGET_EXCEEDED_TEXT = (
    f"{TOOL_ERROR_SENTINEL} budget_exceeded: this call would take the request past a spend limit, so it was not run"
)

# An MCP server can advertise any number of tools with any names and the row is JSON, so the caps
# are enforced here.
MAX_TOOL_NAMES = 32
MAX_TOOL_NAME_CHARS = 64
# Reserved rather than plausible: a server tool literally named other would have its counts merged
# into the overflow bucket.
OVERFLOW_TOOL_NAME = "_other"


class ToolSpendGate(Protocol):
    async def admit(self, call: LabelCalls) -> bool: ...


def _rate_keys_for(
    tool: str, rate_keys: tuple[RateKey, ...] | None, *, folded_in: bool = False
) -> tuple[RateKey, ...] | None:
    """The meter name is capped and the excess folds into _other, but operators price the tool under
    its whole name.
    """
    if rate_keys is None and (folded_in or len(tool) > MAX_TOOL_NAME_CHARS):
        return (gateway_tool_pricing_key(tool),)
    return rate_keys


def is_tool_error(result: str) -> bool:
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
    """Accumulates across every attempt: a fallback re-runs tool calls and both cost money, so the
    bill follows the work, not the winner.
    """

    __slots__ = ("_counts", "_labels", "_overflowed", "provider_code_execution_free", "spend_gate")

    def __init__(self) -> None:
        self._counts: dict[str, dict[str, int]] = {}
        self._labels: dict[tuple[str, str | None, tuple[RateKey, ...] | None, bool | None], _LabelTotals] = {}
        self._overflowed = False
        self.spend_gate: ToolSpendGate | None = None
        # Set by the request that owns the tally where Anthropic charges nothing for the code it runs.
        self.provider_code_execution_free = False

    async def admit(
        self,
        tool: str,
        *,
        label: str | None = None,
        rate_keys: tuple[RateKey, ...] | None = None,
        deployment_paid: bool | None = None,
        calls: int = 1,
    ) -> bool:
        """Settlement prices a call only after it ran, so without this hold one request could spend
        past its cap; pages a search reads together are one hold.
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
        """A failed call is never billed, so the cost it reported is dropped."""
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
        """A cost that is negative, not finite, or beyond the cost column is unusable and reads as
        unreported.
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
        """per_request marks a provider that bills the request once however many searches it ran;
        deployment_paid follows the credential that ran the call.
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

    def record_provider_code_executions(self, provider: str, sessions: int, *, deployment_paid: bool) -> None:
        """Record container sessions a model's provider ran code in, which it bills by container time.

        No provider reports that time, so each session is counted once and priced
        under the ``<provider>:code_execution`` label, at an operator's rate or, with
        default pricing, the provider's minimum charge for one session.
        """
        if sessions <= 0:
            return
        key = self._key(PROVIDER_CODE_EXECUTION_TOOL)
        self._counts.setdefault(key, {"billed": 0, "errors": 0})["billed"] += sessions
        label = provider_code_execution_label(provider)
        totals = self._labels.setdefault((key, label, (label,), deployment_paid), _LabelTotals())
        totals.calls += sessions
        totals.unreported_calls += sessions

    def copy(self) -> ToolUsageTally:
        clone = ToolUsageTally()
        clone._counts = {tool: dict(entry) for tool, entry in self._counts.items()}
        clone._labels = {key: replace(totals) for key, totals in self._labels.items()}
        clone._overflowed = self._overflowed
        clone.spend_gate = self.spend_gate
        clone.provider_code_execution_free = self.provider_code_execution_free
        return clone

    def record_failure(self, tool: str) -> None:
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
        name = (tool or OVERFLOW_TOOL_NAME)[:MAX_TOOL_NAME_CHARS]
        return name != OVERFLOW_TOOL_NAME and name not in self._counts

    @property
    def overflowed(self) -> bool:
        return self._overflowed

    def is_empty(self) -> bool:
        return not self._counts

    def label_calls(self) -> list[LabelCalls]:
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
        """Settlement adds a unit_rate per tool after pricing, so the value type is not int-only."""
        return {tool: dict(self._counts[tool]) for tool in sorted(self._counts)}
