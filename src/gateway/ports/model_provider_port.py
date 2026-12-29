"""A caller's own stored key never reaches this port; the core adapter answers from the deployment's
hosted providers.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

NO_ORGANIZATION = uuid.UUID(int=0)
"""An organization no hosted-provider restriction names.

Asked for a caller acting for no organization that is still to be served,
which may be served only on what is restricted to no organization. ``None``
asks for the deployment's own view instead, which sees every provider.
"""

HostedModels = Mapping[str, frozenset[str] | None]
"""The hosted providers a caller may use, each with the models the deployment advertises on it.

``None`` advertises every priced model of the provider, for a build that does not
decide per model. A set advertises exactly those models, an empty set none.
"""


@dataclass(frozen=True)
class HostedCredential:
    """``response_provider`` is the upstream name usage and telemetry key on, possibly differing
    from the managed name asked for.
    """

    # None for a keyless self-hosted backend (vLLM, Ollama), which any-llm
    # calls without one.
    api_key: str | None
    api_base: str | None
    response_provider: str
    # What the upstream SDK client needs beyond the key (Bedrock's region and
    # IAM pair), in the shape a ``config.yml`` instance's ``client_args`` takes.
    client_args: Mapping[str, Any] | None = None
    # The any-llm implementation serving ``response_provider``, where that is a
    # name of the deployment's own (``openai-eu``) rather than an implementation.
    implementation: str | None = None
    # The countries whose requests the credential serves, or None for every
    # country. Checked as well as ``provider_supported_countries``.
    supported_countries: tuple[str, ...] | None = None
    # Where the upstream keeps request data: an ISO country code, ``EU`` or
    # ``GLOBAL``, or None when nobody declared it.
    data_location: str | None = None
    # Where the operator declares the inference runs, as a routing policy's
    # ``eligibility`` reads it: ``local``, ``private`` or ``cloud``, or None when
    # nobody declared it. An undeclared credential never serves such a policy.
    routing_locality: str | None = None
    # The same provider's other regions, in the order they are tried when this
    # one does not admit the request (its country, or its workspace's data
    # locations). Each is a whole credential of its own; none carries alternates.
    alternates: tuple["HostedCredential", ...] = ()

    def candidates(self) -> tuple["HostedCredential", ...]:
        return (self, *self.alternates)

    @property
    def upstream(self) -> str:
        return self.implementation or self.response_provider


class HostedAccessDeniedError(Exception):
    """``workspace_id`` is attribution only, never part of the access decision (which keys on the
    organization alone), and is ``None`` for a caller with no workspace context.
    """

    def __init__(self, message: str, workspace_id: uuid.UUID | None = None) -> None:
        super().__init__(message)
        self.workspace_id = workspace_id


class ModelProviderPort(Protocol):
    async def resolve_hosted_credential(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        provider: str,
        model: str | None,
    ) -> HostedCredential | None:
        """``workspace_id`` is attribution only (access keys on ``organization_id``); for keyless
        providers only ``response_provider == provider`` serves.
        """
        ...

    async def get_hosted_models(self, *, organization_id: uuid.UUID | None) -> HostedModels:
        """Keys must be providers :meth:`resolve_hosted_credential` serves, never
        ``response_provider``; answered without dialing upstream.
        """
        ...
