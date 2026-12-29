from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import get_config
from gateway.api.deps.ports import ModelProviderPortDep, model_provider_port_on
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error, get_db
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.repositories.api_keys import detached_copy
from gateway.services.selector_index_service import rebuild_selector_index
from gateway.services.tenancy import OrganizationService, OrgProviderKeyService


def get_selector_reindex(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    model_provider: ModelProviderPortDep,
) -> Callable[[], Awaitable[None]]:
    """A failed rebuild is logged rather than raised: the write has committed and the next tick
    retries.
    """

    async def reindex() -> None:
        try:
            await rebuild_selector_index(db, config, model_provider=model_provider)
        except DATABASE_ERRORS as exc:
            logger.warning(
                "catalog selector index rebuild after a write failed (%s); the next tick retries",
                describe_database_error(exc),
            )
        except Exception:
            logger.warning("catalog selector index rebuild after a write failed; the next tick retries", exc_info=True)

    return reindex


SelectorReindexDep = Annotated[Callable[[], Awaitable[None]], Depends(get_selector_reindex)]


@dataclass(frozen=True)
class ListingServices:
    model_provider: ModelProviderPort
    org_provider_keys: OrgProviderKeyService
    organizations: OrganizationService


def listing_services_on(request: Request, db: AsyncSession, config: GatewayConfig) -> ListingServices:
    """The services a model listing reads through, bound to a session other than the request's."""
    return ListingServices(
        model_provider=model_provider_port_on(request, db),
        org_provider_keys=OrgProviderKeyService(db, config),
        organizations=OrganizationService(db, membership_listener=None),
    )


def detached_key(api_key: APIKey, allowlist: list[str] | None) -> APIKey:
    """The key as a listing build reads it: no session tracks it, and its allow-list is the one already resolved."""
    return detached_copy(api_key, allowed_models=allowlist)
