"""``GET /models?free_tier=true``: which listed models free credit can pay for, as the billing port answers."""

import logging
from typing import cast

import pytest

from gateway.adapters.billing_adapter import NullBillingAdapter
from gateway.api.routes.models import _free_tier_only
from gateway.log_config import logger as gateway_logger
from gateway.ports.billing_port import BillingPort
from gateway.services.merged_catalog_service import ModelObject

# What a request for each listed id may be served on, as ``instance:model`` selectors.
CANDIDATES = {
    "free-m": ["freebox:free-m"],
    "paid-m": ["paidbox:paid-m"],
    # A model two providers serve, only one of them free.
    "both-m": ["paidbox:both-m", "freebox:both-m"],
    # A routing policy reaching a free candidate after a paid one.
    "policy": ["paidbox:paid-m", "freebox:free-m"],
    # A selector with no instance names no offering to ask about.
    "bare": ["bare-m"],
}


class _FreeTierBilling(NullBillingAdapter):
    def __init__(self, covered: set[tuple[str, str]]) -> None:
        super().__init__(None)
        self.covered = covered
        self.asked: list[frozenset[tuple[str, str]]] = []

    async def free_tier_offerings(self, offerings: frozenset[tuple[str, str]]) -> frozenset[tuple[str, str]]:
        self.asked.append(offerings)
        return frozenset(offering for offering in offerings if offering in self.covered)


class _BrokenBilling(NullBillingAdapter):
    async def free_tier_offerings(self, offerings: frozenset[tuple[str, str]]) -> frozenset[tuple[str, str]]:
        raise RuntimeError("billing down")


def _models(*ids: str) -> list[ModelObject]:
    return [ModelObject(id=model_id, created=0, owned_by="test") for model_id in ids]


def _ids(models: list[ModelObject]) -> list[str]:
    return [model.id for model in models]


@pytest.mark.asyncio
async def test_a_model_is_free_tier_when_any_offering_it_reaches_is() -> None:
    billing = _FreeTierBilling({("freebox", "free-m"), ("freebox", "both-m")})

    listed = await _free_tier_only(_models(*CANDIDATES), cast(BillingPort, billing), CANDIDATES.__getitem__)

    assert _ids(listed) == ["free-m", "both-m", "policy"]
    # Asked once, with every offering the listing could reach.
    assert billing.asked == [
        frozenset(
            {
                ("freebox", "free-m"),
                ("paidbox", "paid-m"),
                ("paidbox", "both-m"),
                ("freebox", "both-m"),
            }
        )
    ]


@pytest.mark.asyncio
async def test_a_deployment_that_grants_no_free_credit_lists_no_free_tier_model() -> None:
    listed = await _free_tier_only(_models(*CANDIDATES), NullBillingAdapter(None), CANDIDATES.__getitem__)
    assert listed == []


@pytest.mark.asyncio
async def test_a_port_that_fails_to_answer_lists_nothing_and_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.ERROR, logger="gateway")
    try:
        listed = await _free_tier_only(_models(*CANDIDATES), _BrokenBilling(None), CANDIDATES.__getitem__)
    finally:
        gateway_logger.removeHandler(caplog.handler)
    assert listed == []
    assert "free-tier offerings" in caplog.text


@pytest.mark.asyncio
async def test_a_listing_with_no_offering_to_ask_about_never_reaches_the_port() -> None:
    billing = _FreeTierBilling({("freebox", "free-m")})
    assert await _free_tier_only(_models("bare"), cast(BillingPort, billing), CANDIDATES.__getitem__) == []
    assert billing.asked == []
