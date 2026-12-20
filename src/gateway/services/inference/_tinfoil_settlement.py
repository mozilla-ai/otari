"""Otari cannot read the request or its answer, so the charge rests on what Tinfoil reports in
plaintext.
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
    "Tinfoil refused the request ({status}). Its reason is encrypted for the client; Otari cannot read it."
)


class TinfoilSettlement:
    """The charge is staged on the session and lands with the commit that settles the budget, so the
    two move together.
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
        await self.charge(self._hold, tokens=self._hold_tokens)

    async def refund(self) -> None:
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
        """Without usage, refund only where the model cannot have run (a 4xx, or a 5xx not encrypted
        to the client); otherwise charge the hold.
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
            # A failed attempt's staged writes are discarded with its transaction, so a request to
            # be refunded is refunded again, not charged.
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
            # The enclave refuses a body naming another model than the header, so the admitted
            # model's rate cannot be trusted here.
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
        # Tinfoil counts web searches only in its own total, so a searching request is charged at
        # least that.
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
