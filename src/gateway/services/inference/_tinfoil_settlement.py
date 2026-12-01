"""Settle a request relayed to a Tinfoil enclave: its budget hold, and its organization's charge when deployment-paid.

Otari cannot read the request or its answer, so what a request is charged rests on
what Tinfoil reports in plaintext and on whether the enclave can have served it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from decimal import Decimal
from http import HTTPStatus
from typing import TYPE_CHECKING

from gateway.core.metered_pricing import billable_usage
from gateway.log_config import logger
from gateway.ports.billing_port import NO_TOOLS
from gateway.services.inference._deployment_funding import DeploymentCharge
from gateway.services.pricing import price_usage
from gateway.services.pricing_service import ResolvedPricing, pricing_provenance

if TYPE_CHECKING:
    from gateway.models.usage import UsageLog
    from gateway.services.log_writer import LogWriter
    from gateway.services.providers import RelayedResponse, TinfoilUsage

_SEALED_REFUSAL_NOTE = (
    "Tinfoil refused the request ({status}); its reason is sealed to the client. "
    "A model header that differs from the encrypted request is a common cause."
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
    transaction a failed attempt left behind, so the next one runs.
    """

    def __init__(
        self,
        deployment_charge: DeploymentCharge | None,
        *,
        reconcile: Callable[[Decimal, int], Awaitable[None]],
        refund: Callable[[], Awaitable[None]],
        savepoint: Callable[[], AbstractAsyncContextManager[object]],
        discard: Callable[[], Awaitable[None]],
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
        self.settled = False

    async def charge(self, cost: Decimal | None, *, tokens: int) -> None:
        """Charge ``cost`` to the budget and, when deployment-paid, to the organization, in one commit."""
        if self.settled:
            return
        if self._deployment_charge is not None:
            await self._deployment_charge.settle(
                cost,
                tools=NO_TOOLS,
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
            row, cost, tokens = self._decide(
                upstream, refunds=refunds, usage_row=usage_row, pricing_found=pricing_found
            )
            if refunds:
                await self.refund()
            else:
                await self.charge(cost, tokens=tokens)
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

    def _decide(
        self,
        upstream: RelayedResponse,
        *,
        refunds: bool,
        usage_row: Callable[..., UsageLog],
        pricing_found: ResolvedPricing | None,
    ) -> tuple[UsageLog, Decimal | None, int]:
        """The usage row, and the cost and tokens to charge unless the request is refunded."""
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
            return row, None, 0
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
            return row, self._hold, self._hold_tokens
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
            return row, self._hold, self._hold_tokens
        cost, row = _priced_row(usage, pricing_found, usage_row, status_code)
        return row, cost, usage.total_tokens


def _refunds(upstream: RelayedResponse) -> bool:
    """Whether a request is refunded: no usage, and an answer the model cannot have run for."""
    if upstream.usage is not None:
        return False
    status_code = upstream.status_code
    refused = HTTPStatus.BAD_REQUEST <= status_code < HTTPStatus.INTERNAL_SERVER_ERROR
    never_decrypted = status_code >= HTTPStatus.INTERNAL_SERVER_ERROR and not upstream.sealed
    return refused or never_decrypted


def _priced_row(
    usage: TinfoilUsage,
    pricing_found: ResolvedPricing | None,
    usage_row: Callable[..., UsageLog],
    status_code: int,
) -> tuple[Decimal | None, UsageLog]:
    """The usage row for a reported request, priced at the deployment's rate, or at Tinfoil's where none is set."""
    pricing = pricing_found.pricing if pricing_found is not None else None
    charge = price_usage(
        pricing,
        tokens=billable_usage(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cache_tokens_included=True,
            cache_read_tokens=usage.cached_prompt_tokens,
        ),
        units={},
    )
    cost: Decimal | None
    if charge is not None:
        cost = charge.cost + (usage.other_cost_usd or Decimal(0))
        # Tinfoil counts its web searches only in its own total, so a request that searched is
        # charged at least that, whatever the deployment's rate for the tokens.
        if usage.web_search_calls and usage.cost_usd is not None:
            cost = max(cost, usage.cost_usd)
    else:
        cost = usage.cost_usd
    row = usage_row(
        "success",
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        cache_read_tokens=usage.cached_prompt_tokens,
        status_code=status_code,
    )
    if cost is not None:
        row.cost = cost
        row.calculated_at = row.timestamp
    if charge is not None and pricing_found is not None:
        row.pricing_source, row.pricing_reference, row.pricing_effective_at = pricing_provenance(pricing_found)
        if charge.meters:
            row.billing_meters, row.pricing_breakdown = dict(charge.meters), charge.lines
    return cost, row
