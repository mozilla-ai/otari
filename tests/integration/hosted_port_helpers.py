"""A hosted model provider that a test binds in place of the core adapter."""

import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from fastapi.testclient import TestClient

from gateway.ports.model_provider_port import HostedCredential, HostedModels, ModelProviderPort


class HostedModelProvider:
    """Serves the named providers on a deployment-owned credential.

    ``models`` names the roster a provider advertises; a provider left out of it
    advertises every priced model, which is what a build with no per-model
    roster answers. A provider in ``serves_unlisted`` also serves a model its
    roster does not name, as a hosted provider with that switch on does.
    """

    def __init__(
        self,
        *providers: str,
        models: Mapping[str, Iterable[str]] | None = None,
        serves_unlisted: Iterable[str] = (),
        error: Exception | None = None,
    ) -> None:
        self.providers = frozenset(providers)
        self.models = {provider: frozenset(roster) for provider, roster in (models or {}).items()}
        self.serves_unlisted = frozenset(serves_unlisted)
        self.error = error
        self.asked_for: list[uuid.UUID | None] = []
        self.credential_asks: list[tuple[str, str | None]] = []

    async def resolve_hosted_credential(
        self, *, organization_id: uuid.UUID, workspace_id: uuid.UUID | None, provider: str, model: str | None
    ) -> HostedCredential | None:
        del organization_id, workspace_id
        self.credential_asks.append((provider, model))
        if provider not in self.providers:
            return None
        roster = self.models.get(provider)
        if model is not None and roster is not None and model not in roster and provider not in self.serves_unlisted:
            return None
        return HostedCredential(api_key="fleet", api_base=None, response_provider=provider)

    async def get_hosted_models(self, *, organization_id: uuid.UUID | None) -> HostedModels:
        self.asked_for.append(organization_id)
        if self.error is not None:
            raise self.error
        return {provider: self.models.get(provider) for provider in self.providers}


def bind_model_provider(client: TestClient, model_provider: HostedModelProvider) -> None:
    """Binds ``model_provider`` on the app under test."""
    container: Any = client.app.state.container  # type: ignore[attr-defined]
    container.bind(ModelProviderPort, lambda session: model_provider)
