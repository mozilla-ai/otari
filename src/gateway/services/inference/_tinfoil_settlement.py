"""Settle a request relayed to a Tinfoil enclave: its budget hold, and its organization's charge when deployment-paid.

Otari cannot read the request or its answer, so what a request is charged rests on
what Tinfoil reports in plaintext and on whether the enclave can have served it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from decimal import Decimal
from http import HTTPStatus
from typing import TYPE_CHECKING

from gateway.core.metered_pricing import billable_usage
from gateway.log_config import logger
from gateway.ports.billing_port import NO_TOOLS, ToolUse
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE
from gateway.services.inference._deployment_funding import DeploymentCharge
from gateway.services.pricing import ModelSearchRate, PriceFacts, ToolCharges, model_search_rate, price_usage
from gateway.services.pricing_service import ResolvedPricing, pricing_provenance
from gateway.services.tool_usage import ToolUsageTally
from gateway.types.tool_charges import LabelCalls

PriceToolCalls = Callable[[Sequence[LabelCalls], datetime, ModelSearchRate | None], Awaitable[ToolCharges]]
"""Prices tool calls on the request's session, as ``price_tool_calls`` does for the organization that sent it."""

_PROVIDER = "tinfoil"

if TYPE_CHECKING:
    from gateway.models.usage import UsageLog
    from gateway.services.log_writer import LogWriter
    from gateway.services.providers import RelayedResponse, TinfoilUsage

_SEALED_REFUSAL_NOTE = (
    "Tinfoil refused the request ({status}). Its reason is encrypted for the client; Otari cannot read it."
)


class TinfoilSettlement:
    """A relayed request's one settlement: its budget hold and, when deployment-paid, its organization's charge.

    The charge is staged on the session and lands with the commit that settles the
    budget, so the two move together. Until that commit returns, a failure discards
    the staged charge with its transaction, and the next attempt stages it again.
    Once a refund or a charge has committed, the request is settled and nothing
    settles it again.

    The budget's side is the caller's: ``reconcile`` settles the hold on a cost and
    a token count and commits, ``refund`` releases it and commits, ``savepoint``
    opens a savepoint on the same session for the charge, and ``discard`` ends a
    transaction a failed attempt left behind, so the next one runs. ``price_tools``
    prices the search Tinfoil ran, which is a tool charge beside the model's tokens.
    """

    def __init__(
        self,
        deployment_charge: DeploymentCharge | None,
        *,
        reconcile: Callable[[Decimal, int], Awaitable[None]],
        refund: Callable[[], Awaitable[None]],
        savepoint: Callable[[], AbstractAsyncContextManager[object]],
        discard: Callable[[], Awaitable[None]],
        price_tools: PriceToolCalls,
        label: str,
        hold: Decimal,
        hold_tokens: int,
        log_writer: LogWriter,
    ) -> None:
        self._reconcile = reconcile
        self._refund = refund
        self._savepoint = savepoint
        self._deployment_charge = deployment_charge
        self._label = label
        self._model = label.split(":", 1)[1]
        self._hold = hold
        self._hold_tokens = hold_tokens
        self._log_writer = log_writer
        self._discard = discard
        self._price_tools = price_tools
        self.settled = False

    async def charge(self, cost: Decimal | None, *, tokens: int, tools: Mapping[str, ToolUse] = NO_TOOLS) -> None:
        """Charge ``cost`` to the budget and, when deployment-paid, to the organization, in one commit."""
        if self.settled:
            return
        if self._deployment_charge is not None:
            await self._deployment_charge.settle(
                cost,
                tools=tools,
                model=self._model,
                description=self._label,
                expects_cost=True,
                savepoint=self._savepoint,
            )
        await self._reconcile(cost if cost is not None else Decimal(0), tokens)
        self.settled = True

    async def charge_hold(self) -> None:
        """Charge the whole hold, as for a request the enclave may have served and reported nothing for."""
        await self.charge(self._hold, tokens=self._hold_tokens)

    async def refund(self) -> None:
        """Release the hold and charge nothing."""
        if self.settled:
            return
        await self._refund()
        self.settled = True

    async def settle(
        self,
        upstream: RelayedResponse,
        *,
        usage_row: Callable[..., UsageLog],
        pricing_found: ResolvedPricing | None,
    ) -> None:
        """Settle the hold on what Tinfoil reported, or on the hold itself when it reported nothing.

        Without usage, a request is refunded only where the model cannot have run:
        a 4xx, which the enclave answers before serving, and a 5xx that is not
        encrypted to the client, which came from something in front of the enclave
        that could not decrypt the request. Anything else is charged its hold, in
        dollars and tokens: a stream the client hung up on or that was cut, and an
        encrypted 5xx, which the enclave can answer after doing billable work.
        """
        refunds = _refunds(upstream)
        try:
            row, cost, tokens, tools = await self._decide(
                upstream, refunds=refunds, usage_row=usage_row, pricing_found=pricing_found
            )
            if refunds:
                await self.refund()
            else:
                await self.charge(cost, tokens=tokens, tools=tools)
        except Exception as exc:
            if self.settled:
                logger.error("Settled a Tinfoil request for %s, then failed (%s)", self._label, type(exc).__name__)
                return
            # A malformed report, or a settlement whose commit failed, must not leave the hold for the
            # sweeper to release unbilled. What the failed attempt staged is discarded with its transaction,
            # and a request that was to be refunded is refunded again rather than charged.
            logger.error("Could not settle a Tinfoil request for %s (%s)", self._label, type(exc).__name__)
            await self._discard()
            if refunds:
                await self.refund()
                row = usage_row(
                    "error",
                    error_message=f"Tinfoil answered {upstream.status_code} and reported no usage",
                    status_code=upstream.status_code,
                )
            else:
                await self.charge_hold()
                row = usage_row(
                    "error",
                    cost=self._hold,
                    error_message="Could not settle Tinfoil's report; charged the reservation",
                    status_code=upstream.status_code,
                )
        await self.record(row)

    async def record(self, row: UsageLog) -> None:
        """Write a settled request's usage row; a failed write is logged and never changes what it cost."""
        try:
            await self._log_writer.put(row)
        except Exception as exc:
            logger.error(
                "Settled a Tinfoil request for %s, then failed to record it (%s)", self._label, type(exc).__name__
            )

    async def _decide(
        self,
        upstream: RelayedResponse,
        *,
        refunds: bool,
        usage_row: Callable[..., UsageLog],
        pricing_found: ResolvedPricing | None,
    ) -> tuple[UsageLog, Decimal | None, int, Mapping[str, ToolUse]]:
        """The usage row, and the cost, tokens and paid tools to charge unless the request is refunded."""
        usage = upstream.usage
        sealed = upstream.sealed
        status_code = upstream.status_code
        if refunds:
            row = usage_row(
                "error",
                error_message=(
                    _SEALED_REFUSAL_NOTE.format(status=status_code)
                    if sealed
                    else f"Tinfoil answered {status_code} without encrypting it"
                ),
                status_code=status_code,
            )
            return row, None, 0, NO_TOOLS
        if usage is None:
            logger.warning("Tinfoil reported no usage for %s (%s); charging the reservation", self._label, status_code)
            # An answer the enclave did not encrypt was never relayed, so the client was not served.
            served = upstream.complete and status_code < HTTPStatus.BAD_REQUEST and sealed
            row = usage_row(
                "success" if served else "error",
                cost=self._hold,
                error_message="Tinfoil reported no usage; charged the reservation",
                status_code=status_code,
            )
            return row, self._hold, self._hold_tokens, NO_TOOLS
        if usage.model is not None and usage.model != self._model:
            # The enclave refuses a body naming another model than the header, so this should not happen;
            # where it does, the admitted model's rate cannot be trusted to price it.
            logger.error(
                "Tinfoil reported usage for %s on a request admitted as %s; charging the hold", usage.model, self._label
            )
            row = usage_row(
                "error",
                cost=self._hold,
                error_message="Tinfoil reported usage for another model; charged the reservation",
                status_code=status_code,
            )
            return row, self._hold, self._hold_tokens, NO_TOOLS
        cost, row, tools = await self._priced_row(usage, pricing_found, usage_row, status_code)
        return row, cost, usage.total_tokens, tools

    async def _priced_row(
        self,
        usage: TinfoilUsage,
        pricing_found: ResolvedPricing | None,
        usage_row: Callable[..., UsageLog],
        status_code: int,
    ) -> tuple[Decimal | None, UsageLog, Mapping[str, ToolUse]]:
        """The usage row for a reported request, priced at the deployment's rate, or at Tinfoil's where none is set.

        A request that searched is one provider-run search, which Tinfoil bills once however many
        calls the model made. It is priced as the completion pipeline prices one, and itemized on the
        row; where nothing prices it, the request is charged at least what Tinfoil reports.
        """
        pricing = pricing_found.pricing if pricing_found is not None else None
        tokens = billable_usage(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cache_tokens_included=True,
            cache_read_tokens=usage.cached_prompt_tokens,
        )
        charge = price_usage(pricing, tokens=tokens, units={})
        row = usage_row(
            "success",
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            cache_read_tokens=usage.cached_prompt_tokens,
            status_code=status_code,
        )
        cost: Decimal | None
        paid_tools: Mapping[str, ToolUse] = NO_TOOLS
        if charge is None:
            cost = usage.cost_usd
        else:
            cost = charge.cost + (usage.other_cost_usd or Decimal(0))
            row.billing_meters, row.pricing_breakdown = dict(charge.meters) or None, list(charge.lines) or None
            if usage.web_search_calls:
                searched = await self._price_search(
                    row, pricing_found, facts=PriceFacts(context=tokens.total_input_tokens)
                )
                if searched is None:
                    # Tinfoil counts the search only in its own total, so with no price for it the request
                    # is charged at least that, whatever the deployment's rate for the tokens.
                    if usage.cost_usd is not None:
                        cost = max(cost, usage.cost_usd)
                else:
                    cost += searched[0]
                    paid_tools = searched[1]
        if cost is not None:
            row.cost = cost
            row.calculated_at = row.timestamp
            if row.tool_cost is None and not (charge is not None and usage.web_search_calls):
                # A search whose price lookup failed leaves the tool part unknown.
                row.tool_cost = Decimal(0)
            if self._deployment_charge is not None:
                row.deployment_paid_cost = cost
        if charge is not None and pricing_found is not None:
            row.pricing_source, row.pricing_reference, row.pricing_effective_at = pricing_provenance(pricing_found)
        return cost, row, paid_tools

    async def _price_search(
        self, row: UsageLog, pricing_found: ResolvedPricing | None, *, facts: PriceFacts
    ) -> tuple[Decimal, Mapping[str, ToolUse]] | None:
        """Itemize the request's one search on ``row``, returning what it costs and the tools it paid for.

        ``None`` when nothing prices it, or the lookup failed: the count stays on the row without a
        cost. Never raises, since the response has been served and accounting must not fail it.
        """
        tally = ToolUsageTally()
        tally.record_provider_searches(_PROVIDER, 1, deployment_paid=self._deployment_charge is not None)
        meters = tally.meters()
        row.billing_meters = {**(row.billing_meters or {}), TOOL_METER_NAMESPACE: meters}
        try:
            async with self._savepoint():
                charges = await self._price_tools(
                    tally.label_calls(),
                    row.timestamp,
                    model_search_rate(pricing_found.pricing, pricing_found.source, facts=facts)
                    if pricing_found is not None
                    else None,
                )
        except Exception as exc:
            logger.error("Could not price Tinfoil's web search for %s (%s)", self._label, type(exc).__name__)
            return None
        for tool_name, unit_rate in charges.unit_rates.items():
            if tool_name in meters:
                meters[tool_name]["unit_rate"] = float(unit_rate)
        row.pricing_breakdown = [*(row.pricing_breakdown or []), *charges.lines]
        row.tool_cost = charges.total
        if charges.unpriced:
            logger.warning(
                "Tinfoil's web search for %s has no price and no default; charging at least what Tinfoil reports",
                self._label,
            )
            return None
        tools = {
            name: ToolUse(calls=calls, amount=amount) for name, (calls, amount) in charges.deployment_paid_tools.items()
        }
        return charges.total, tools


def _refunds(upstream: RelayedResponse) -> bool:
    """Whether a request is refunded: no usage, and an answer the model cannot have run for."""
    if upstream.usage is not None:
        return False
    status_code = upstream.status_code
    refused = HTTPStatus.BAD_REQUEST <= status_code < HTTPStatus.INTERNAL_SERVER_ERROR
    never_decrypted = status_code >= HTTPStatus.INTERNAL_SERVER_ERROR and not upstream.sealed
    return refused or never_decrypted
