"""The providers that serve models inside attested enclaves, and how a client reaches them privately.

A provider is private here because Otari has a relay for its protocol, not because
an operator says so: the client verifies the enclave and encrypts each request for
it, and the relay forwards what it cannot read. Each entry is added with its relay.
"""

from dataclasses import dataclass

from pydantic import BaseModel, Field

from gateway.core.config import API_ROOT


@dataclass(frozen=True)
class PrivateProvider:
    """One provider's private route."""

    instance: str
    """The instance its relay serves: the relay reads every request as ``<instance>:<model>``."""
    protocol: str
    """How the client encrypts for the enclave."""
    relay: str
    """Where the client sends the encrypted request, under the API root."""


PRIVATE_PROVIDERS: dict[str, PrivateProvider] = {
    "tinfoil": PrivateProvider(instance="tinfoil", protocol="ehbp", relay=f"{API_ROOT}/tinfoil/"),
}
"""Keyed by the any-llm implementation."""


def is_private_provider(provider_type: str) -> bool:
    """Whether ``provider_type`` serves only through its relay, whatever instance it is configured as."""
    return provider_type.lower() in PRIVATE_PROVIDERS


def private_route(provider_type: str, instance: str) -> PrivateProvider | None:
    """The route to an offering on ``instance``, or None where it is not private or its relay does not serve it."""
    route = PRIVATE_PROVIDERS.get(provider_type.lower())
    return route if route is not None and instance.lower() == route.instance else None


class PrivateInference(BaseModel):
    """How a client uses this offering privately: it encrypts for the enclave, and Otari cannot read it."""

    provider: str = Field(description="The private provider, such as `tinfoil`.")
    protocol: str = Field(
        description="How the client verifies the enclave and encrypts each request: `ehbp` for Tinfoil."
    )
    relay: str = Field(description="Where the client sends the encrypted request, such as `/api/v1/tinfoil/`.")
    model: str = Field(description="The model as the provider names it, which the relay request carries.")

    @classmethod
    def of(cls, provider_type: str, route: PrivateProvider, model: str) -> "PrivateInference":
        return cls(provider=provider_type.lower(), protocol=route.protocol, relay=route.relay, model=model)
