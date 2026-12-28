from typing import TYPE_CHECKING, Any

from any_vector._errors import UnsupportedProviderError
from any_vector._types import ProviderMetadata

if TYPE_CHECKING:
    from any_vector._api import AnyVector


def _providers() -> dict[str, type["AnyVector"]]:
    # Imported on first use: each provider subclasses AnyVector, whose module imports this one.
    from any_vector.providers.pgvector import PgvectorProvider
    from any_vector.providers.pinecone import PineconeProvider
    from any_vector.providers.qdrant import QdrantProvider

    providers = (QdrantProvider, PgvectorProvider, PineconeProvider)
    return {provider.METADATA.name: provider for provider in providers}


def get_supported_providers() -> list[str]:
    return sorted(_providers())


def get_provider_class(provider: str) -> type["AnyVector"]:
    providers = _providers()
    if provider not in providers:
        raise UnsupportedProviderError(provider, sorted(providers))
    return providers[provider]


def get_provider_metadata(provider: str) -> ProviderMetadata:
    return get_provider_class(provider).METADATA


def create(provider: str, **kwargs: Any) -> "AnyVector":
    return get_provider_class(provider)(**kwargs)
