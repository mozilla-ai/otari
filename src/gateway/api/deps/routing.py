"""Builders for the routing domain's services."""

import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import PortSessionDep, get_config, get_unit_of_work
from gateway.api.deps.auth import verify_api_key_or_master_key
from gateway.api.deps.ports import AgentModelRecommenderPortDep
from gateway.api.deps.usage_and_telemetry import UsageServiceDep
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.routing_exceptions import UnresolvedModelKeyError
from gateway.models.api_keys import APIKey
from gateway.repositories.routing import (
    PolicyModelAccessRepository,
    RoutingPolicyRepository,
    SubagentDecisionRepository,
)
from gateway.services.catalog import resolve_catalog_offerings, resolve_catalog_selector
from gateway.services.pricing_service import resolve_model_pricing
from gateway.services.provider_kwargs import claimed_target, split_selector
from gateway.services.routing import PolicyModelAccessService, SubagentDecisionService, SubagentRateLookup
from gateway.services.workspace_scope import organization_for_workspace_id, resolve_workspace_id

_CallerWorkspace = Callable[[], Awaitable[uuid.UUID]]


def get_caller_workspace(
    db: PortSessionDep,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
) -> _CallerWorkspace:
    """Resolve the workspace a request's decision is billed to, only when asked, since a master key's is a read."""

    async def workspace() -> uuid.UUID:
        return await resolve_workspace_id(db, auth_result[0])

    return workspace


CallerWorkspaceDep = Annotated[_CallerWorkspace, Depends(get_caller_workspace)]


def _subagent_rate_lookup(db: AsyncSession, config: GatewayConfig) -> SubagentRateLookup:
    """The rate a model is priced at for a workspace's organization, read on the request's session."""

    async def rate(model_key: str, workspace_id: uuid.UUID, user_id: str | None) -> Any:
        # Priced at the offering a request by that name tries first: an alias's
        # or a static policy's target as written, else the offering the catalog
        # resolves a catalog id or a bare name to.
        selector = (
            claimed_target(config, model_key, user_id, workspace_id)
            or resolve_catalog_selector(model_key, workspace_id=workspace_id)
            or next(iter(resolve_catalog_offerings(model_key, workspace_id=workspace_id)), model_key)
        )
        # Split as a request splits it, so a legacy ``<provider>/<model>`` target prices too.
        split = split_selector(selector)
        if split is None:
            raise UnresolvedModelKeyError(model_key)
        provider, model = split
        organization_id = await organization_for_workspace_id(db, workspace_id)
        resolved = await resolve_model_pricing(db, provider, model, organization_id=organization_id)
        return resolved.pricing if resolved is not None else None

    return rate


def get_subagent_decision_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    db: PortSessionDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    usage: UsageServiceDep,
    recommender: AgentModelRecommenderPortDep,
) -> SubagentDecisionService:
    """Build the subagent decision record on the request's Unit of Work."""
    return SubagentDecisionService(
        uow, SubagentDecisionRepository(uow), _subagent_rate_lookup(db, config), usage=usage, recommender=recommender
    )


SubagentDecisionServiceDep = Annotated[SubagentDecisionService, Depends(get_subagent_decision_service)]


def get_policy_model_access_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> PolicyModelAccessService:
    """Build the policy model access service on the request's Unit of Work. Callable directly with both."""
    return PolicyModelAccessService(
        uow, config, rules=PolicyModelAccessRepository(uow), policies=RoutingPolicyRepository(uow)
    )


PolicyModelAccessServiceDep = Annotated[PolicyModelAccessService, Depends(get_policy_model_access_service)]
