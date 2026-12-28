"""A provider is private because Otari has a relay for its protocol, not because an operator says
so.
"""

from dataclasses import dataclass

from pydantic import BaseModel, Field

from gateway.core.config import API_ROOT


@dataclass(frozen=True)
class PrivateProvider:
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
    return provider_type.lower() in PRIVATE_PROVIDERS


def private_route(provider_type: str, instance: str) -> PrivateProvider | None:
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
