from gateway.core.config import GatewayConfig
from gateway.services.model_catalog_service import (
    ModelCatalogEntry,
    background_catalog_enabled,
    cached_models_dev_catalog,
    load_models_dev_catalog,
)
from gateway.types.models_dev import ModelsDevCatalog


async def load_catalog_metadata(config: GatewayConfig, *, cached_only: bool = False) -> ModelsDevCatalog | None:
    if cached_only:
        return cached_models_dev_catalog()
    return await load_models_dev_catalog(config, serve_stale=background_catalog_enabled(config))


def metadata_entry(catalog: ModelsDevCatalog | None, provider_type: str, model_id: str) -> ModelCatalogEntry | None:
    """Looked up directly rather than through ``build_metadata_map``, so an organization's key,
    which is not a ``providers:`` instance, is enriched too.
    """
    if catalog is None:
        return None
    model = catalog.model_for(provider_type, model_id)
    return None if model is None else ModelCatalogEntry.from_model(model)
