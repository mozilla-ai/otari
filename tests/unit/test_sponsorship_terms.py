"""Which ports may be offered terms on a request."""

from decimal import Decimal
from typing import Any, cast

import pytest

from gateway.api.routes._sponsorship import offered_terms
from gateway.ports.billing_port import BillingPort, InvocationFacts
from gateway.services.inference import DeploymentCharge


class _TakesTheKeyword:
    async def charge(self, *, amount: Decimal, sponsored: bool = False) -> None: ...


class _TakesAnyKeyword:
    async def charge(self, **kwargs: Any) -> None: ...


class _PreSeam:
    async def charge(self, *, amount: Decimal, idempotency_key: str | None = None) -> None: ...


class _NoCharge:
    pass


@pytest.mark.parametrize(
    ("port", "accepts"),
    [(_TakesTheKeyword(), True), (_TakesAnyKeyword(), True), (_PreSeam(), False), (_NoCharge(), False)],
    ids=["named", "any keyword", "pre-seam", "no charge"],
)
def test_a_port_is_put_on_terms_only_when_its_charge_takes_the_sponsored_keyword(port: Any, accepts: bool) -> None:
    assert DeploymentCharge.accepted_as_sponsored_by(cast(BillingPort, port)) is accepts


class _OffersWithAPreSeamCharge(_PreSeam):
    def __init__(self) -> None:
        self.shown: list[Any] = []

    async def offers_sponsorship(self) -> bool:
        return True

    async def sponsor_request(self, request: Any) -> None:
        self.shown.append(request)


@pytest.mark.asyncio
async def test_a_port_whose_charge_cannot_take_the_keyword_is_never_shown_the_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import uuid

    billing = _OffersWithAPreSeamCharge()

    offer = await offered_terms(
        billing=cast(BillingPort, billing),
        invocation=lambda: InvocationFacts(),
        organization_id=uuid.uuid4(),
        user_id=None,
        api_key_id=None,
        model="openai:gpt-4o",
        prompt_chars=1,
        config=cast(Any, None),
        workspace_id=uuid.uuid4(),
        key_allowlist=None,
        country_gate=None,
        model_provider=cast(Any, None),
    )

    assert offer.terms is None
    assert billing.shown == []
    assert "takes no `sponsored` keyword" in caplog.text
