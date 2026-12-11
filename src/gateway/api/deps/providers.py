"""How a request reaches the providers domain's organization key services."""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import get_config, get_unit_of_work
from gateway.api.deps.ports import RequestSessionModelProviderPortDep
from gateway.core.config import GatewayConfig
from gateway.core.database import get_db
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.catalog import ModelMetadataOverrideRepository
from gateway.repositories.providers import OrgProviderKeyModelRepository
from gateway.repositories.tenancy import OrgProviderKeyRepository
from gateway.services.catalog import ModelMetadataOverrideService
from gateway.services.organization_pricing_service import OrganizationPricingService
from gateway.services.providers import OrgProviderModelService
from gateway.services.tenancy import OrganizationService
from gateway.services.tenancy.org_provider_key_service import OrgProviderKeyService, refresh_org_provider_cache


def build_model_metadata_override_service(uow: UnitOfWork) -> ModelMetadataOverrideService:
    """Build the model details service on ``uow``, for the request dependency and the services that compose it."""
    return ModelMetadataOverrideService(uow, overrides=ModelMetadataOverrideRepository(uow))


def get_org_provider_key_service(
    db: Annotated[AsyncSession, Depends(get_db)], config: Annotated[GatewayConfig, Depends(get_config)]
) -> OrgProviderKeyService:
    return OrgProviderKeyService(db, config)


OrgProviderKeyServiceDep = Annotated[OrgProviderKeyService, Depends(get_org_provider_key_service)]


def get_org_provider_model_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    model_provider: RequestSessionModelProviderPortDep,
) -> OrgProviderModelService:
    """Build the offered-models service on the request's session and unit of work.

    The service itself names neither the session nor SQLAlchemy, so its
    repositories and its cache-refresh callable are assembled here. The unit of
    work and the services built on the session are over the *same* session (see
    ``deps.get_unit_of_work``), so a block's commit also settles what they staged.
    """
    return OrgProviderModelService(
        uow,
        config=config,
        organizations=OrganizationService(db, membership_listener=None),
        provider_keys=OrgProviderKeyService(db, config),
        org_pricing=OrganizationPricingService(db, config, model_provider=model_provider),
        models=OrgProviderKeyModelRepository(uow),
        keys=OrgProviderKeyRepository(db),
        metadata_overrides=build_model_metadata_override_service(uow),
        refresh_overlay=lambda: refresh_org_provider_cache(db),
    )


OrgProviderModelServiceDep = Annotated[OrgProviderModelService, Depends(get_org_provider_model_service)]
