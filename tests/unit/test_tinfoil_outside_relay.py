"""Tinfoil is served only through its relay: no catalog ID reaches it, and no hosted credential dispatches to it."""

from collections.abc import Iterator

import pytest

from gateway.ports.model_provider_port import HostedCredential
from gateway.services import catalog as selectors
from gateway.services.providers import TinfoilOutsideRelayError, dispatch_on_hosted_credential
from gateway.services.providers import _hosted_name_index as names
from gateway.services.selector_index_service import offering_implementation

_TINFOIL = "tinfoil:gpt-oss-120b"
_FIREWORKS = "fireworks:accounts/fireworks/models/gpt-oss-120b"
_MODEL = "openai/gpt-oss-120b"


@pytest.fixture
def index() -> Iterator[None]:
    rows = [
        # Cheapest, so it would be tried first were it indexed.
        selectors.OfferingRow(_TINFOIL, "tinfoil", "tinfoil", 0.05),
        selectors.OfferingRow(_FIREWORKS, "fireworks", "fireworks", 0.15),
        selectors.OfferingRow("tinfoil:glm-5-3", "tinfoil", "tinfoil", 0.5),
    ]
    selectors.set_selector_index(
        selectors.build_selector_index(
            rows,
            {_MODEL: ("gpt-oss-120b", (_TINFOIL, _FIREWORKS)), "z-ai/glm-5.3": ("glm-5.3", ("tinfoil:glm-5-3",))},
        )
    )
    try:
        yield
    finally:
        selectors.reset_selector_index()


def test_a_catalog_id_never_reaches_a_tinfoil_offering(index: None) -> None:
    assert selectors.resolve_catalog_offerings(_MODEL) == (_FIREWORKS,)


def test_a_model_only_tinfoil_serves_is_not_in_the_catalog(index: None) -> None:
    assert [model.id for model in selectors.catalog_models()] == [_MODEL]


def _credential(implementation: str) -> HostedCredential:
    return HostedCredential(
        api_key="hosted-key", api_base=None, response_provider="private", implementation=implementation
    )


def test_a_hosted_credential_for_tinfoil_is_dispatched_only_for_the_relay() -> None:
    with pytest.raises(TinfoilOutsideRelayError):
        dispatch_on_hosted_credential(_credential("tinfoil"), model="gpt-oss-120b")

    served = dispatch_on_hosted_credential(_credential("tinfoil"), model="gpt-oss-120b", tinfoil_relay=True)

    assert (served.instance, served.model, served.deployment_paid) == ("private", "gpt-oss-120b", True)


def test_another_upstream_is_dispatched_as_before() -> None:
    served = dispatch_on_hosted_credential(_credential("fireworks"), model="gpt-oss-120b")

    assert served.provider.value == "fireworks"


@pytest.fixture
def hosted_names() -> Iterator[None]:
    names.reset_hosted_name_index()
    names.remember_hosted_name("tinfoil-eu", "tinfoil")
    try:
        yield
    finally:
        names.reset_hosted_name_index()


@pytest.mark.parametrize(
    ("instance", "provider_type", "implementation"),
    [
        ("tinfoil-eu", "tinfoil-eu", "tinfoil"),
        ("tinfoil-eu@us", "tinfoil-eu@us", "tinfoil"),
        ("tinfoil@us", "tinfoil@us", "tinfoil"),
        ("tinfoil", "tinfoil", "tinfoil"),
        ("groq", "groq", "groq"),
    ],
)
def test_an_offering_is_judged_by_the_implementation_behind_its_instance(
    hosted_names: None, instance: str, provider_type: str, implementation: str
) -> None:
    assert offering_implementation(instance, provider_type) == implementation


def test_a_row_the_listing_calls_private_never_reaches_a_catalog_id() -> None:
    rows = [
        # Named so its type reads as its instance, and cheapest, as a hosted Tinfoil provider under another name is.
        selectors.OfferingRow("tinfoil-eu:gpt-oss-120b", "tinfoil-eu", "tinfoil-eu", 0.01, private=True),
        selectors.OfferingRow(_FIREWORKS, "fireworks", "fireworks", 0.15),
    ]
    selectors.set_selector_index(
        selectors.build_selector_index(rows, {_MODEL: ("gpt-oss-120b", ("tinfoil-eu:gpt-oss-120b", _FIREWORKS))})
    )
    try:
        assert selectors.resolve_catalog_offerings(_MODEL) == (_FIREWORKS,)
    finally:
        selectors.reset_selector_index()
