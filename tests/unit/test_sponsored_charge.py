"""A request served on terms the billing port offered is charged as such, and no other request is.

The keyword that marks it is passed only on that path, so a port that predates the seam, one that does not even
subclass ``BillingPort``, keeps being charged every deployment-paid request exactly as before.
"""

import logging
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import timedelta
from decimal import Decimal
from typing import Any, cast

import pytest

from gateway.api.routes._pipeline import charge_deployment_paid
from gateway.ports.billing_port import NO_TOOLS, BilledModel, BillingPort, ToolUse
from gateway.services.inference import DeploymentCharge

ORGANIZATION_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
BILLED = BilledModel(provider="openai", model="gpt-oss-120b", open_weights=True)


class _PreSeamBilling:
    """A port written before sponsorship existed: no new method, and a ``charge`` that takes no ``sponsored``."""

    def __init__(self) -> None:
        self.charged: list[tuple[Decimal, str | None]] = []
        self.holds: list[Decimal] = []

    async def hold_for_call(self, *, amount: Decimal, **_: Any) -> Decimal:
        self.holds.append(amount)
        return amount

    async def charge(
        self,
        *,
        organization_id: uuid.UUID,
        amount: Decimal,
        billed: BilledModel | None,
        tools: Mapping[str, ToolUse],
        description: str | None = None,
        actor_user_id: uuid.UUID | None = None,
        api_key_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        self.charged.append((amount, idempotency_key))


class _SeamBilling(_PreSeamBilling):
    """A port that offers terms, and so is told when a charge is one of theirs."""

    def __init__(self) -> None:
        super().__init__()
        self.sponsored_charges: list[tuple[uuid.UUID, Decimal, str | None]] = []

    async def charge(
        self,
        *,
        organization_id: uuid.UUID,
        amount: Decimal,
        idempotency_key: str | None = None,
        sponsored: bool = False,
        **_: Any,
    ) -> None:
        if sponsored:
            self.sponsored_charges.append((organization_id, amount, idempotency_key))
        else:
            self.charged.append((amount, idempotency_key))


class _Db:
    """The one thing settlement asks a session for: a savepoint to charge inside."""

    @asynccontextmanager
    async def begin_nested(self) -> AsyncIterator[None]:
        yield


def _charge(billing: Any, *, request_id: str | None = "req-1", sponsored: bool = False) -> DeploymentCharge:
    return DeploymentCharge(
        billing=cast(BillingPort, billing),
        organization_id=ORGANIZATION_ID,
        api_key_id=None,
        actor_user_id=None,
        request_id=request_id,
        billed=BILLED,
        sponsored=sponsored,
    )


@pytest.mark.asyncio
async def test_a_port_that_predates_the_seam_is_charged_every_request_as_before() -> None:
    billing = _PreSeamBilling()

    await charge_deployment_paid(
        _charge(billing),
        cast(Any, _Db()),
        Decimal("0.0123"),
        tools=NO_TOOLS,
        provider="openai",
        model="gpt-oss-120b",
        expects_cost=True,
    )

    assert billing.charged == [(Decimal("0.0123"), None)]


@pytest.mark.asyncio
async def test_a_port_that_predates_the_seam_is_never_held_differently() -> None:
    billing = _PreSeamBilling()

    held = await _charge(billing).hold(Decimal("0.5"), lasts=timedelta(minutes=1), hold_id="h")

    assert held == Decimal("0.5")
    assert billing.holds == [Decimal("0.5")]


@pytest.mark.asyncio
async def test_a_sponsored_charge_reaches_the_port_marked_and_under_a_key_of_its_own() -> None:
    billing = _SeamBilling()

    # The success path of a stream passes no key, which is the path a missing one would collapse on.
    await charge_deployment_paid(
        _charge(billing, sponsored=True),
        cast(Any, _Db()),
        Decimal("0.0001"),
        tools=NO_TOOLS,
        provider="openai",
        model="gpt-oss-120b",
        expects_cost=True,
        key=None,
    )

    assert billing.sponsored_charges == [(ORGANIZATION_ID, Decimal("0.0001"), "sponsored:req-1")]
    assert billing.charged == []


@pytest.mark.asyncio
async def test_two_sponsored_requests_are_never_charged_under_one_key() -> None:
    billing = _SeamBilling()

    for request_id in ("req-1", "req-2"):
        await charge_deployment_paid(
            _charge(billing, request_id=request_id, sponsored=True),
            cast(Any, _Db()),
            Decimal("0.0001"),
            tools=NO_TOOLS,
            provider="openai",
            model="gpt-oss-120b",
            expects_cost=True,
        )

    keys = [key for _, _, key in billing.sponsored_charges]
    assert None not in keys
    assert len(set(keys)) == 2


@pytest.mark.asyncio
async def test_a_sponsored_charge_places_no_hold() -> None:
    billing = _SeamBilling()

    held = await _charge(billing, sponsored=True).hold(Decimal("0.5"), lasts=timedelta(minutes=1), hold_id="h")

    assert held == Decimal(0)
    assert billing.holds == []


class _BrokenSeamBilling(_SeamBilling):
    """A port that offers terms and fails inside its own ``charge``, with an error that is not a rejected keyword."""

    async def charge(self, **_: Any) -> None:
        msg = "unsupported operand"
        raise TypeError(msg)


@pytest.mark.asyncio
async def test_a_sponsored_charge_the_port_fails_is_logged_and_never_raised(caplog: pytest.LogCaptureFixture) -> None:
    """The response is already served, so settlement goes on whatever the port's ``charge`` does."""
    billing = _BrokenSeamBilling()
    caplog.set_level(logging.ERROR, logger="gateway")

    await _charge(billing, sponsored=True).settle(
        Decimal("0.0001"),
        tools=NO_TOOLS,
        model="gpt-oss-120b",
        description="openai:gpt-oss-120b",
        expects_cost=True,
        savepoint=_Db().begin_nested,
    )

    assert billing.sponsored_charges == []
    assert "goes uncharged" in caplog.text
    assert "req-1" in caplog.text
