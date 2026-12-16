"""Every policy and alias target must pass the organization's model allow-list, and writes need an
explicit workspace inside the organization.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from pydantic import ValidationError
from sqlalchemy import Select, false, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.api.deps import (
    CurrentIdentity,
    ModelProviderPortDep,
    PersonGrowthSignalPortDep,
    RoutingServiceDep,
    VisibleWorkspacesDep,
    WorkspaceAccessDep,
    get_config,
    get_db,
    verify_master_key,
)
from gateway.api.routes.aliases import (
    AliasRequest,
    AliasResponse,
    delete_alias_in_workspace,
    upsert_alias_in_workspace,
)
from gateway.api.routes.routing import (
    ExplainRequest,
    ExplainResponse,
    PolicyRequest,
    PolicyResponse,
    delete_policy_in_workspace,
    explain_in_workspace,
    upsert_policy_in_workspace,
    validated_spec,
)
from gateway.core.config import GatewayConfig
from gateway.core.sql import UsageScope
from gateway.log_config import logger
from gateway.models.providers import ModelAlias
from gateway.models.routing import PolicySpec, RoutingPolicy
from gateway.models.tenancy import User as TenancyUser
from gateway.models.tenancy import Workspace
from gateway.ports.growth_signal_port import GrowthAction, GrowthActivationEvent
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.schemas.routing import AutomaticFallbackPublic, AutomaticFallbacksResponse
from gateway.services.alias_service import all_alias_names
from gateway.services.catalog import resolve_catalog_selector
from gateway.services.model_access import intersect_allowlists, is_model_allowed
from gateway.services.policy_store import all_policy_names
from gateway.services.provider_kwargs import normalize_pricing_key, split_selector
from gateway.services.routing import FALLBACK_WINDOW
from gateway.services.tenancy import OrganizationService, OrgProviderKeyService
from gateway.services.tenancy.authorization import (
    VisibleWorkspaceScope,
    resolve_visible_workspace,
    resolve_visible_workspace_scope,
    resolve_workspace_in_organization,
)
from gateway.services.tenancy.organization_model_access import resolve_session_model_allowlist

policies_router = APIRouter(
    prefix="/organizations/me/routing-policies",
    tags=["routing"],
    dependencies=[Depends(verify_master_key)],
)

aliases_router = APIRouter(
    prefix="/organizations/me/aliases",
    tags=["aliases"],
    dependencies=[Depends(verify_master_key)],
)

fallbacks_router = APIRouter(
    prefix="/organizations/me/automatic-fallbacks",
    tags=["routing"],
    dependencies=[Depends(verify_master_key)],
)

_MAX_ROWS = 1000


async def _writable_workspace(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    user: TenancyUser,
    workspace_id: uuid.UUID | None,
    targets: list[str],
    model_provider: ModelProviderPort | None,
    catalog_spellings: bool = False,
) -> Workspace:
    """Refusals are ordered management access, workspace, then targets, so each leaks nothing the
    next would reveal.
    """
    organizations = OrganizationService(db, membership_listener=None)
    organization = await organizations.get_active_organization_for_user(user)
    await organizations.require_active_organization_management_access(user=user, organization=organization)
    if workspace_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="workspace_id is required: an organization's routing entries belong to one of its workspaces.",
        )
    workspace = await resolve_workspace_in_organization(
        db,
        user=user,
        workspace_id=workspace_id,
        organization=organization,
        organizations=organizations,
    )
    await _require_reachable_targets(
        db,
        config,
        user=user,
        workspace_id=workspace.id,
        targets=targets,
        model_provider=model_provider,
        catalog_spellings=catalog_spellings,
    )
    return workspace


async def _writable_workspace_id(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    user: TenancyUser,
    workspace_id: uuid.UUID | None,
    targets: list[str],
    model_provider: ModelProviderPort | None,
) -> uuid.UUID:
    workspace = await _writable_workspace(
        db, config, user=user, workspace_id=workspace_id, targets=targets, model_provider=model_provider
    )
    return workspace.id


async def _require_reachable_targets(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    user: TenancyUser,
    workspace_id: uuid.UUID,
    targets: list[str],
    model_provider: ModelProviderPort | None,
    catalog_spellings: bool,
) -> None:
    """A target naming another alias or policy is left alone because the write helpers refuse
    chaining later with a precise message.
    """
    if not targets:
        return
    indirections = all_alias_names(config) | all_policy_names(config)
    allowlist = await resolve_session_model_allowlist(db, config, user=user, model_provider=model_provider)
    own_prefixes = await OrgProviderKeyService(db, config).get_workspace_byo_providers(workspace_id=workspace_id)

    def canonical(target: str) -> str:
        if catalog_spellings:
            target = resolve_catalog_selector(target, workspace_id=workspace_id) or target
        # any-llm knows no key's request prefix, so synth-a/model is spelled synth-a:model here.
        split = split_selector(target)
        if split is not None and split[0] in own_prefixes:
            return f"{split[0]}:{split[1]}"
        return normalize_pricing_key(config, target)

    unreachable = [
        target
        for target in targets
        if target not in indirections and not is_model_allowed(allowlist, canonical(target))
    ]
    if unreachable:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Target(s) {', '.join(sorted(unreachable))} are not available to this organization. "
                "Add a provider key for them first, or pick a model from the catalog."
            ),
        )


def _reject_user_scope(user_id: str | None) -> None:
    """A user-scoped row names a deployment-wide users.user_id, so accepting one would make this an
    existence oracle across tenants.
    """
    if user_id is not None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="user_id is not accepted here: an organization's entries are workspace-wide.",
        )


def _visible_workspace_ids(scope: VisibleWorkspaceScope) -> Select[uuid.UUID]:
    statement = select(col(Workspace.id))
    if scope.sees_every_workspace:
        return statement.where(col(Workspace.organization_id) == scope.organization.id)
    if scope.workspace_ids:
        return statement.where(col(Workspace.id).in_(scope.workspace_ids))
    # Belongs to no workspace yet: no stored row is theirs, deliberately not a 403 since nothing was
    # refused; config entries are still listed.
    return statement.where(false())


_LIMIT = Query(ge=1, le=_MAX_ROWS, description="Maximum entries to return, stored and config-file together.")

_WORKSPACE_FILTER = Query(
    description=(
        "Only stored entries in this workspace. Config-file entries are always included, being "
        "deployment-wide. Omit for every workspace this caller may see."
    )
)


@policies_router.get("")
async def list_visible_routing_policies(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    limit: Annotated[int, _LIMIT] = _MAX_ROWS,
    workspace_id: Annotated[uuid.UUID | None, _WORKSPACE_FILTER] = None,
) -> list[PolicyResponse]:
    """List the routing policies in force in the workspaces this caller may see.

    Stored policies from the caller's visible workspaces plus the config-file
    policies, which are deployment-wide and resolve in every workspace. The
    response is the shape ``GET /api/v1/routing/policies`` answers, narrowed to the
    caller's own organization, and narrowed again to one workspace when
    ``workspace_id`` names one.
    """
    scope = await resolve_visible_workspace_scope(
        db,
        user=current_identity,
        organizations=OrganizationService(db, membership_listener=None),
    )
    statement = select(RoutingPolicy).where(
        col(RoutingPolicy.workspace_id).in_(_visible_workspace_ids(scope)),
        # Workspace-wide only: user-scoped rows are neither this surface's to show nor to act on.
        col(RoutingPolicy.user_id).is_(None),
    )
    if workspace_id is not None:
        statement = statement.where(col(RoutingPolicy.workspace_id) == workspace_id)
    rows = (await db.execute(statement.order_by(RoutingPolicy.name).limit(limit))).scalars().all()
    policies = []
    for row in rows:
        try:
            parsed = PolicySpec.model_validate(row.spec)
        except ValidationError:
            # Listed rather than hidden, so the dashboard agrees with what actually resolves.
            logger.warning("Stored routing policy %r does not validate; listing it as-is", row.name)
            policies.append(PolicyResponse.from_model(row, is_dynamic=False))
            continue
        policies.append(PolicyResponse.from_model(row, is_dynamic=parsed.is_dynamic))
    # Config last: deployment-wide, in force in every workspace, listed once and unscoped.
    for name, spec in config.routing.policies.items():
        if len(policies) >= limit:
            break
        policies.append(
            PolicyResponse(
                name=name,
                spec=spec.model_dump(mode="json", exclude_none=True),
                source="config",
                is_dynamic=spec.is_dynamic,
            )
        )
    return sorted(policies, key=lambda policy: (policy.name, str(policy.workspace_id or ""), policy.user_id or ""))


@policies_router.post("")
async def set_organization_routing_policy(
    request: PolicyRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    model_provider: ModelProviderPortDep,
    growth: PersonGrowthSignalPortDep,
    background_tasks: BackgroundTasks,
    routing: RoutingServiceDep,
) -> PolicyResponse:
    """Create or update a stored policy in one of the organization's workspaces.

    Organization owners and admins only. ``workspace_id`` is required and must
    name a workspace of the caller's own organization; ``user_id`` is not
    accepted here.
    """
    _reject_user_scope(request.user_id)
    workspace = await _writable_workspace(
        db,
        config,
        user=current_identity,
        workspace_id=request.workspace_id,
        targets=validated_spec(request.name, request.spec).static_selectors(),
        model_provider=model_provider,
        catalog_spellings=True,
    )
    policy, created = await upsert_policy_in_workspace(
        request, db, config, organization_id=workspace.organization_id, workspace_id=workspace.id
    )
    if created and growth is not None:
        await growth.record_action(
            background_tasks=background_tasks,
            action=GrowthAction.ROUTING_POLICY_CREATED,
            user_id=current_identity.id,
            email=current_identity.email,
            organization_id=workspace.organization_id,
        )
        if current_identity.email is not None and await routing.is_first_policy_in_organization(
            workspace.organization_id
        ):
            await growth.record_activation(
                background_tasks=background_tasks,
                event=GrowthActivationEvent.FIRST_ROUTE_CONFIGURED,
                user_id=current_identity.id,
                email=current_identity.email,
            )
    return policy


@policies_router.delete("/{name:path}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_organization_routing_policy(
    name: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="Delete the policy in this workspace of the caller's organization."),
    ] = None,
) -> None:
    """Delete a stored policy from one of the organization's workspaces. Owners and admins only."""
    resolved = await _writable_workspace_id(
        db,
        config,
        user=current_identity,
        workspace_id=workspace_id,
        targets=[],
        model_provider=None,
    )
    await delete_policy_in_workspace(name, db, config, workspace_id=resolved, user_id=None)


@policies_router.post("/explain")
async def explain_organization_routing_policy(
    request: ExplainRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    model_provider: ModelProviderPortDep,
) -> ExplainResponse:
    """Compile a policy in one of the organization's workspaces and return the plan, without dispatching anything.

    The tenant reading of ``POST /api/v1/routing/policies/explain``: any member
    who may see the workspace, which is who may already read its policies here.
    ``workspace_id`` is required; ``user_id`` is not accepted, as on the writes.
    Every candidate, from a draft or a stored policy, is held to what the
    organization reaches, narrowed further by ``allowed_models`` when sent: one
    outside it is listed as dropped, so a draft cannot show where a model the
    organization lacks would resolve, and a stored policy whose target the
    organization lost still explains.
    """
    _reject_user_scope(request.user_id)
    if request.workspace_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="workspace_id is required: an organization's routing entries belong to one of its workspaces.",
        )
    workspace = await resolve_visible_workspace(
        db,
        user=current_identity,
        workspace_id=request.workspace_id,
        organizations=OrganizationService(db, membership_listener=None),
    )
    reach = await resolve_session_model_allowlist(db, config, user=current_identity, model_provider=model_provider)
    narrowed = request.model_copy(update={"allowed_models": intersect_allowlists(reach, request.allowed_models)})
    return explain_in_workspace(narrowed, config, workspace_id=workspace.id)


@aliases_router.get("")
async def list_visible_aliases(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    limit: Annotated[int, _LIMIT] = _MAX_ROWS,
    workspace_id: Annotated[uuid.UUID | None, _WORKSPACE_FILTER] = None,
) -> list[AliasResponse]:
    """List the aliases in force in the workspaces this caller may see.

    The policies list's sibling, over ``model_aliases``, and scoped the same way:
    stored rows from the caller's visible workspaces, plus the config-file
    aliases, which are deployment-wide, and narrowed to one workspace when
    ``workspace_id`` names one.
    """
    scope = await resolve_visible_workspace_scope(
        db,
        user=current_identity,
        organizations=OrganizationService(db, membership_listener=None),
    )
    statement = select(ModelAlias).where(
        col(ModelAlias.workspace_id).in_(_visible_workspace_ids(scope)),
        col(ModelAlias.user_id).is_(None),
    )
    if workspace_id is not None:
        statement = statement.where(col(ModelAlias.workspace_id) == workspace_id)
    rows = (await db.execute(statement.order_by(ModelAlias.name).limit(limit))).scalars().all()
    aliases = [AliasResponse.from_model(row) for row in rows]
    for name, target in config.aliases.items():
        if len(aliases) >= limit:
            break
        aliases.append(AliasResponse(name=name, target=target, source="config"))
    return sorted(aliases, key=lambda alias: (alias.name, str(alias.workspace_id or ""), alias.user_id or ""))


@aliases_router.post("")
async def set_organization_alias(
    request: AliasRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    model_provider: ModelProviderPortDep,
) -> AliasResponse:
    """Create or update a stored alias in one of the organization's workspaces.

    Organization owners and admins only, with the same two scope rules the policy
    write has: ``workspace_id`` is required and resolved inside the caller's
    organization, and ``user_id`` is not accepted.
    """
    _reject_user_scope(request.user_id)
    workspace = await _writable_workspace(
        db,
        config,
        user=current_identity,
        workspace_id=request.workspace_id,
        targets=[request.target],
        model_provider=model_provider,
    )
    return await upsert_alias_in_workspace(
        request, db, config, organization_id=workspace.organization_id, workspace_id=workspace.id
    )


@aliases_router.delete("/{name:path}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_organization_alias(
    name: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="Delete the alias in this workspace of the caller's organization."),
    ] = None,
) -> None:
    """Delete a stored alias from one of the organization's workspaces. Owners and admins only."""
    resolved = await _writable_workspace_id(
        db,
        config,
        user=current_identity,
        workspace_id=workspace_id,
        targets=[],
        model_provider=None,
    )
    await delete_alias_in_workspace(name, db, config, workspace_id=resolved, user_id=None)


@fallbacks_router.get("")
async def list_automatic_fallbacks(
    visible: VisibleWorkspacesDep,
    identity: CurrentIdentity,
    access: WorkspaceAccessDep,
    routing: RoutingServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="Only the offerings a request billed to this workspace may call."),
    ] = None,
) -> AutomaticFallbacksResponse:
    """The models the caller's organization sent requests to in the last 30 days, and the fallback each gets.

    A request that sends a model's catalog ID moves to the model's next offering
    when one fails, with no policy. Each model lists its offerings in the order
    such a request tries them before automatic selection reorders it, each with
    its input price for this organization and who runs the built-in tools on it,
    beside its traffic: how many requests a backup served, and how many named one
    offering or a policy instead, by API key and provider. The counts and keys
    cover the caller's own requests and all requests in workspaces they manage.
    """
    scope = (
        UsageScope(workspaces=visible.workspace_ids)
        if visible.whole_organization
        else await access.member_usage(
            user_id=identity.id, organization_id=visible.organization_id, workspaces=visible.workspace_ids
        )
    )
    fallbacks = await routing.automatic_fallbacks(
        scope=scope,
        organization_id=visible.organization_id,
        workspace_ids=visible.workspace_ids,
        serving_workspace_id=workspace_id,
    )
    return AutomaticFallbacksResponse(
        window_days=FALLBACK_WINDOW.days,
        models=[AutomaticFallbackPublic.model_validate(fallback) for fallback in fallbacks],
    )
