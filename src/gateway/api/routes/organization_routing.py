"""The routing configuration of the caller's own organization, for a tenant.

``/api/v1/routing/policies`` and ``/api/v1/aliases`` are deployment-wide and
operator-only, which is right: they list every tenant's stored rows and take a
``workspace_id`` the client supplies, so nothing but the operator gate stands
between a signed-in member and another organization's routing (the escalation
otari-ai#1880 closed). These routers are a second, narrower reading and writing
of the same tables, shaped like ``organization_usage.py``
(mozilla-ai/otari#837), giving the roles matrix what it asks for: View for a
member, Edit for an admin (otari-ai#1942, otari-ai#1969).

* **Scope is derived, never accepted.** The organization comes from the caller's
  own ``active_organization_id`` by way of ``resolve_visible_workspace_scope``,
  which refuses a pointer with no live membership behind it. No request here
  names an organization.
* **How much of it a read covers** follows the rule the workspace list uses: an
  owner or an admin reads every workspace in the organization, and
  a member or viewer reads the ones they actively belong to. A member who
  belongs to no workspace still gets the config-file entries, which are
  deployment-wide and in force in every workspace they could ever join.
* **Both reads are bounded.** ``limit`` caps the stored rows a request
  materializes, and the config-file entries are appended within the same cap, so
  neither response grows with the tenant. The default is the cap rather than a
  page, because the dashboard renders policies and aliases as one sorted table
  and a page of one beside every row of the other would be incoherent; the bound
  is there for the organization that outgrows the page, not to paginate the page.
* **Workspace-wide rows only, on the reads as much as the writes.** A stored row
  may be scoped to one ``users.user_id`` as well as to a workspace, and neither
  half of this surface handles that scope. The write refuses ``user_id`` because
  it is a deployment-wide identifier; the read has to agree, or an admin is shown
  a row they cannot address. While these were listed, Delete on one carried no
  user scope, so it matched ``user_id IS NULL`` and destroyed the workspace-wide
  row of that name while answering 204. A tenant cannot interpret the identifier
  either: it names an API-key user, where a dashboard member is a tenancy UUID.
* **A write needs a named workspace, resolved inside the organization.** There is
  no default-workspace fallback here, unlike the operator routers: the
  deployment's default workspace is not the tenant's to write into unless it
  happens to be one of theirs, and a silent fallback is how it would become one.

Aliases and policies did not need an owner column for any of this. Both tables
already carry a non-nullable ``workspace_id``, and a workspace belongs to exactly
one organization, so the row's tenant is a join away. That is why this follows
mozilla-ai/otari#875's shape (a ``/api/v1/organizations/me/*`` router over the same
rows) without following its migration.

**What stops a tenant widening their own access.** A policy or an alias decides
which real model a name reaches, so an unconstrained write is a way to name a
model the tenant may not call. Every target here is put through the same
allow-list the catalog is filtered by
(``services/tenancy/organization_model_access``), so an admin can only point a
name at something their organization already reaches. That check, not the
operator gate, is what makes these writes safe to open.

``fallbacks_router`` is a read in the same scope: the models the organization's
traffic used, and the fallback a catalog ID gives each with no policy.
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
    get_config,
    get_db,
    verify_master_key,
)
from gateway.api.deps.routing import PolicyModelAccessServiceDep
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
    model_access_changes,
    model_access_response,
    upsert_policy_in_workspace,
    validated_spec,
)
from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.models.providers import ModelAlias
from gateway.models.routing import PolicySpec, RoutingPolicy
from gateway.models.tenancy import User as TenancyUser
from gateway.models.tenancy import Workspace
from gateway.ports.growth_signal_port import GrowthAction, GrowthActivationEvent
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.schemas.routing import (
    AutomaticFallbackPublic,
    AutomaticFallbacksResponse,
    PolicyModelAccessRequest,
    PolicyModelAccessResponse,
)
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

# Authentication only, like the rest of the ``/api/v1/organizations/me`` surface.
# What the caller may read or write is decided per request below, which is the
# pattern the tenant-scoped routers already follow and the reason the deployment
# operator gate does not belong here.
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

# The cap on either list, and its default. High enough that no real organization's
# routing configuration is truncated by it, low enough that one row per name is
# never an unbounded read.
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
    """Resolve the workspace a tenant write lands in, refusing what it may not do.

    Three refusals, in the order that keeps each one from leaking what the next
    would have told the caller. Management access first, so a member learns
    nothing about which workspaces exist. Then the workspace, resolved inside the
    caller's own organization, so another tenant's id is a 404 rather than a 403.
    Then the targets, against the organization's own reach. ``catalog_spellings``
    says a target may be a catalog spelling, which a policy's may and an alias's
    may not.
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
    """The id of :func:`_writable_workspace`, for a write that needs nothing else of it."""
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
    """Refuse a target the caller's organization cannot already reach.

    Without this, writing a policy would be a way to reach a provider the
    organization holds no key for: the name is the tenant's to choose, and
    resolution follows the name. Answered as a 400 naming the target, because it
    is a statement about the body rather than about the caller's role.

    A target that names another alias or policy is left alone, because the write
    helpers refuse chaining a step later and say so precisely. Checking it here
    first would answer "not available to this organization", which is true of an
    indirection name and useless for fixing it.

    With ``catalog_spellings``, a catalog spelling is held to the offering it
    resolves to in the workspace, which is the one a request for it dispatches to.
    """
    if not targets:
        return
    indirections = all_alias_names(config) | all_policy_names(config)
    allowlist = await resolve_session_model_allowlist(db, config, user=user, model_provider=model_provider)
    own_prefixes = await OrgProviderKeyService(db, config).get_workspace_byo_providers(workspace_id=workspace_id)

    def canonical(target: str) -> str:
        if catalog_spellings:
            target = resolve_catalog_selector(target, workspace_id=workspace_id) or target
        # any-llm knows no key's request prefix, so `synth-a/model` is spelled `synth-a:model` here.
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
    """Refuse a user-scoped entry on the tenant surface.

    A user-scoped row names a ``users.user_id``, which is a deployment-wide
    identifier with nothing in it saying whose it is, so accepting one would make
    this an existence oracle across tenants. The operator router keeps that scope;
    an organization admin writes workspace-wide, which is what the roles matrix
    asks of them.
    """
    if user_id is not None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="user_id is not accepted here: an organization's entries are workspace-wide.",
        )


def _visible_workspace_ids(scope: VisibleWorkspaceScope) -> Select[uuid.UUID]:
    """The workspace ids whose stored rows this caller may be shown.

    A subquery rather than a clause over one table, so the policies list and the
    aliases list express one rule over their two. An owner or admin is a
    predicate over ``organization_id`` rather than an ``IN`` list, so it does not
    grow with the tenant.
    """
    statement = select(col(Workspace.id))
    if scope.sees_every_workspace:
        return statement.where(col(Workspace.organization_id) == scope.organization.id)
    if scope.workspace_ids:
        return statement.where(col(Workspace.id).in_(scope.workspace_ids))
    # Belongs to no workspace yet: no stored row is theirs to see, and
    # deliberately not a 403 (nothing was refused). The config entries below are
    # deployment-wide, so they are still listed.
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
        # Workspace-wide only; see the module docstring for why a user-scoped row
        # is neither this surface's to show nor its to act on.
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
            # Listed rather than hidden, matching the operator view: hiding a row
            # this build cannot parse would make the dashboard disagree with what
            # actually resolves.
            logger.warning("Stored routing policy %r does not validate; listing it as-is", row.name)
            policies.append(PolicyResponse.from_model(row, is_dynamic=False))
            continue
        policies.append(PolicyResponse.from_model(row, is_dynamic=parsed.is_dynamic))
    # Config last, matching the operator list: deployment-wide, in force in every
    # workspace, listed once and unscoped.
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
    return await explain_in_workspace(narrowed, config, db, workspace_id=workspace.id)


@policies_router.get("/{name:path}/model-access")
async def get_organization_policy_model_access(
    name: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_identity: CurrentIdentity,
    access: PolicyModelAccessServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="The workspace of the caller's organization the policy is stored in."),
    ] = None,
) -> PolicyModelAccessResponse:
    """How each candidate of a workspace-wide stored policy may be reached.

    Any member who may see the workspace. A `policy_only` candidate is reserved
    in the workspace for the policies in `allowed_policies`: a direct call, an
    alias, a catalog ID or any other policy that reaches it is refused.
    """
    if workspace_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="workspace_id is required: an organization's routing entries belong to one of its workspaces.",
        )
    workspace = await resolve_visible_workspace(
        db,
        user=current_identity,
        workspace_id=workspace_id,
        organizations=OrganizationService(db, membership_listener=None),
    )
    return model_access_response(await access.get_policy_model_access(workspace.id, name))


@policies_router.put("/{name:path}/model-access")
async def set_organization_policy_model_access(
    name: str,
    request: PolicyModelAccessRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    current_identity: CurrentIdentity,
    access: PolicyModelAccessServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="The workspace of the caller's organization the policy is stored in."),
    ] = None,
) -> PolicyModelAccessResponse:
    """Change how candidates of a workspace-wide stored policy may be reached, all together or not at all.

    Organization owners and admins only. `policy_only` reserves a candidate's
    offering in the workspace and grants this policy, keeping other policies'
    grants; `direct` removes the reservation and every policy's grant with it.
    Candidates left out keep their access. Clients that call a newly reserved
    offering directly are refused with a 403, and the reservation outlives the
    policy: deleting the last granted policy leaves the offering reachable by no
    request until it is set back to `direct`.
    """
    resolved = await _writable_workspace_id(
        db,
        config,
        user=current_identity,
        workspace_id=workspace_id,
        targets=[],
        model_provider=None,
    )
    entries = await access.set_policy_model_access(
        resolved, name, model_access_changes(request), actor=f"user:{current_identity.id}"
    )
    return model_access_response(entries)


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
    offering or a policy instead, by API key and provider. The traffic is the
    workspaces the caller may see in their active organization, by the rule the
    organization's usage reads use.
    """
    fallbacks = await routing.automatic_fallbacks(
        organization_id=visible.organization_id,
        workspace_ids=visible.workspace_ids,
        serving_workspace_id=workspace_id,
    )
    return AutomaticFallbacksResponse(
        window_days=FALLBACK_WINDOW.days,
        models=[AutomaticFallbackPublic.model_validate(fallback) for fallback in fallbacks],
    )
