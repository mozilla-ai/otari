"""A call's estimate is held so concurrent calls cannot all pass on the same funds; an overdraft by
one call refuses the next.
"""

import inspect
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.settings.inference import (
    DEFAULT_CLOSED_MODEL_FAMILIES,
    DEFAULT_CLOSED_MODEL_PROVIDERS,
    DEFAULT_OPEN_MODEL_FAMILIES,
)
from gateway.log_config import logger
from gateway.ports.billing_port import NO_TOOLS, BilledModel, BillingPort, ToolUse
from gateway.services.provider_kwargs import provider_key
from gateway.types.closed_models import ClosedModels

if TYPE_CHECKING:
    from any_llm import LLMProvider


def actor_user_id_for(user_id: str | None) -> uuid.UUID | None:
    """A key a member minted for themselves carries their identity's uuid as user id; any other user
    id is free-form.
    """
    if user_id is None:
        return None
    try:
        return uuid.UUID(user_id)
    except ValueError:
        return None


# Any model not ruled closed is treated as open-weight.
_closed = ClosedModels.of(
    providers=DEFAULT_CLOSED_MODEL_PROVIDERS,
    closed_families=DEFAULT_CLOSED_MODEL_FAMILIES,
    open_families=DEFAULT_OPEN_MODEL_FAMILIES,
)


def configure_closed_models(
    *, providers: Iterable[str], closed_families: Iterable[str], open_families: Iterable[str]
) -> None:
    global _closed
    _closed = ClosedModels.of(providers=providers, closed_families=closed_families, open_families=open_families)


def is_closed_model(provider: str, model: str) -> bool:
    return _closed.is_closed(provider, model)


def billed_model(provider: "str | LLMProvider", model: str) -> BilledModel:
    wire_name = provider_key(provider)
    return BilledModel(provider=wire_name, model=model, open_weights=not is_closed_model(wire_name, model))


def sponsored_charge_key(request_id: str | None) -> str:
    if not request_id:
        msg = "A sponsored request is charged under its request id"
        raise ValueError(msg)
    return f"sponsored:{request_id}"


def batch_charge_key(batch_id: str) -> str:
    return f"batch:{batch_id}"


class DeferredChargeError(Exception): ...


@dataclass(frozen=True)
class DeploymentCharge:
    """billing writes on the session it was resolved against, so resolve it on the session whose
    commit settles the request.
    """

    billing: BillingPort
    organization_id: uuid.UUID
    api_key_id: str | None
    actor_user_id: uuid.UUID | None
    request_id: str | None
    billed: BilledModel | None
    """The model the request is served on, or ``None`` for a gateway tool's call."""
    concurrency_limit: int | None = None
    """How many of the organization's calls may be in flight at once, as the port answered; ``None`` for no limit."""
    sponsored: bool = False
    """Whether the request is served on terms the port offered, which it is told when it is charged."""

    def amount_due(self, cost: Decimal | None, *, model: str, expects_cost: bool) -> Decimal | None:
        if cost is None:
            if expects_cost:
                logger.warning(
                    "Deployment-paid request settled with no price for model %s; organization %s is not charged "
                    "(request_id=%s). Price the models this build serves.",
                    model,
                    self.organization_id,
                    self.request_id,
                )
            return None
        if cost <= 0:
            return None
        return cost

    async def hold(self, amount: Decimal, *, lasts: timedelta, hold_id: str) -> Decimal:
        if amount <= 0 or self.billed is None or self.sponsored:
            return Decimal("0")
        return await self.billing.hold_for_call(
            organization_id=self.organization_id,
            amount=amount,
            billed=self.billed,
            actor_user_id=self.actor_user_id,
            api_key_id=self.api_key_id,
            lasts=lasts,
            hold_id=hold_id,
        )

    async def release(self, held: Decimal, hold_id: str) -> None:
        if held > 0:
            await self.billing.release_hold(organization_id=self.organization_id, amount=held, hold_id=hold_id)

    @staticmethod
    def accepted_as_sponsored_by(billing: BillingPort) -> bool:
        """Asked when terms are offered so a port that cannot take the keyword never fails a charge
        after the response was served.
        """
        try:
            parameters = inspect.signature(billing.charge).parameters
        except (AttributeError, TypeError, ValueError):
            return False
        return "sponsored" in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())

    async def charge(
        self, amount: Decimal, *, tools: Mapping[str, ToolUse], description: str, key: str | None = None
    ) -> None:
        extra: dict[str, Any] = {}
        if self.sponsored:
            extra["sponsored"] = True
            key = key or sponsored_charge_key(self.request_id)
        await self.billing.charge(
            organization_id=self.organization_id,
            amount=amount,
            billed=self.billed,
            tools=tools,
            description=description,
            actor_user_id=self.actor_user_id,
            api_key_id=self.api_key_id,
            idempotency_key=key,
            **extra,
        )

    async def charge_owed(
        self, cost: Decimal | None, *, model: str, description: str, expects_cost: bool, key: str
    ) -> None:
        """The caller rolls settlement back with a failed charge, so a later read or sweep charges
        again under the same key.
        """
        amount = self.amount_due(cost, model=model, expects_cost=expects_cost)
        if amount is None:
            return
        try:
            await self.charge(amount, tools=NO_TOOLS, description=description, key=key)
        except Exception as exc:
            logger.error(
                "Charge of %s for a deferred deployment-paid job failed; it is tried again: organization=%s: %s",
                amount,
                self.organization_id,
                describe_port_error(exc),
            )
            raise DeferredChargeError from exc

    async def settle(
        self,
        cost: Decimal | None,
        *,
        tools: Mapping[str, ToolUse],
        model: str,
        description: str,
        expects_cost: bool,
        savepoint: Callable[[], AbstractAsyncContextManager[Any]],
        key: str | None = None,
    ) -> None:
        """Never raises: the response is already served, so a failed charge is discarded with its
        savepoint and logged.
        """
        amount = self.amount_due(cost, model=model, expects_cost=expects_cost)
        if amount is None:
            return
        try:
            async with savepoint():
                await self.charge(amount, tools=tools, description=description, key=key)
        except Exception as exc:
            logger.error(
                "Charge of %s for a served deployment-paid request failed; it goes uncharged: "
                "organization=%s request_id=%s: %s",
                amount,
                self.organization_id,
                self.request_id,
                describe_port_error(exc),
            )


def deferred_charge(
    billing: BillingPort,
    *,
    organization_id: uuid.UUID,
    api_key_id: str | None,
    creator_user_id: str | None,
    provider: "str | LLMProvider",
    model: str,
) -> DeploymentCharge:
    """Built from what the job recorded at admission, never from whoever retrieves it."""
    return DeploymentCharge(
        billing=billing,
        organization_id=organization_id,
        api_key_id=api_key_id,
        actor_user_id=actor_user_id_for(creator_user_id),
        request_id=None,
        billed=billed_model(provider, model),
    )


def organization_slot_key(organization_id: uuid.UUID) -> str:
    return f"organization:{organization_id}:concurrent"


def describe_port_error(exc: Exception) -> str:
    if isinstance(exc, DATABASE_ERRORS):
        return describe_database_error(exc)
    return type(exc).__name__


async def admit_deployment_paid(
    billing: BillingPort,
    *,
    deployment_paid: bool,
    organization_id: uuid.UUID | None,
    billed: BilledModel | None,
    api_key_id: str | None,
    user_id: str | None,
    request_id: str | None,
    tools: frozenset[str] = frozenset(),
) -> DeploymentCharge | None:
    if not deployment_paid or organization_id is None:
        return None
    actor_user_id = actor_user_id_for(user_id)
    await billing.apply_due_credit(organization_id=organization_id)
    await billing.require_funds_on_deposit(
        organization_id=organization_id,
        billed=billed,
        tools=tools,
        actor_user_id=actor_user_id,
        api_key_id=api_key_id,
    )
    limit = (
        await billing.concurrency_limit(organization_id=organization_id, billed=billed, actor_user_id=actor_user_id)
        if billed
        else None
    )
    return DeploymentCharge(
        billing=billing,
        organization_id=organization_id,
        api_key_id=api_key_id,
        actor_user_id=actor_user_id,
        request_id=request_id,
        billed=billed,
        concurrency_limit=limit,
    )


@dataclass(frozen=True)
class WorkspaceFunding:
    billing: BillingPort
    organization_for: Callable[[uuid.UUID], Awaitable[uuid.UUID | None]]

    async def funded(self, workspace_id: uuid.UUID, user_id: str | None, tools: frozenset[str]) -> bool:
        """A port that fails to answer reads as funded; the request's own gate still decides."""
        organization_id = await self.organization_for(workspace_id)
        if organization_id is None:
            return True
        try:
            return await self.billing.has_funds_on_deposit(
                organization_id=organization_id, billed=None, tools=tools, actor_user_id=actor_user_id_for(user_id)
            )
        except Exception as exc:
            logger.error(
                "BillingPort failed to read an organization's funds: organization=%s: %s",
                organization_id,
                describe_port_error(exc),
            )
            return True
