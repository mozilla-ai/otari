"""How a request reaches the account-import service."""

from typing import Annotated

import httpx
from fastapi import Depends

from gateway.api.deps._base import get_config, get_unit_of_work
from gateway.api.deps.api_keys import ApiKeyServiceDep
from gateway.api.deps.budgets import BudgetServiceDep
from gateway.api.deps.catalog import SelectorReindexDep
from gateway.api.deps.organizations import OrganizationServiceDep
from gateway.api.deps.ports import ApiKeyFormatPortDep
from gateway.api.deps.providers import OrgProviderKeyServiceDep, OrgProviderModelServiceDep
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.account_import import AccountImportRepositories
from gateway.services.account_import import AccountImportService, OpenRouterClient


def get_openrouter_transport() -> httpx.AsyncBaseTransport | None:
    """The transport the importer reads OpenRouter over: None for the network. A test overrides it."""
    return None


def get_account_import_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organizations: OrganizationServiceDep,
    api_keys: ApiKeyServiceDep,
    budgets: BudgetServiceDep,
    provider_models: OrgProviderModelServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    key_format: ApiKeyFormatPortDep,
    transport: Annotated[httpx.AsyncBaseTransport | None, Depends(get_openrouter_transport)],
    reindex: SelectorReindexDep,
) -> AccountImportService:
    """Build the account-import service on the request's Unit of Work and the services of the domains it writes to."""
    return AccountImportService(
        uow,
        AccountImportRepositories.on(uow),
        config=config,
        organizations=organizations,
        api_keys=api_keys,
        budgets=budgets,
        provider_models=provider_models,
        org_provider_keys=org_provider_keys,
        key_format=key_format,
        openrouter=OpenRouterClient(config.account_import_openrouter_api_base, transport=transport),
        reindex=reindex,
    )


AccountImportServiceDep = Annotated[AccountImportService, Depends(get_account_import_service)]
