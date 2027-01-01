"""The allow-list uses `services/model_access`'s wire shape so ``is_model_allowed`` decides catalog
and inference alike.
"""

import uuid
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.config import GatewayConfig
from gateway.exceptions import TenancyForbiddenError, TenancyNotFoundError
from gateway.models.provider_keys import (
    OrgProviderKey,
)
from gateway.models.tenancy import User, Workspace
from gateway.ports.model_provider_port import HostedModels, ModelProviderPort
from gateway.repositories.providers import OrgProviderKeyModelRepository
from gateway.repositories.tenancy.org_provider_key_repository import (
    OrgProviderKeyRepository,
    WorkspaceProviderModelRestrictionRepository,
)
from gateway.services.provider_kwargs import provider_key
from gateway.services.providers import narrow_hosted_models
from gateway.services.tenancy.authorization import (
    VisibleWorkspaceScope,
    resolve_visible_workspace,
    resolve_visible_workspace_scope,
    workspace_organizations,
)
from gateway.services.tenancy.org_provider_key_service import OrgProviderKeyService, has_credential, key_is_usable
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.workspace_scope import lookup_default_workspace_id, organization_for_workspace_id


@dataclass(frozen=True)
class SessionCatalogScope:
    allowlist: list[str]
    """``model_access`` entries. Empty means nothing is reachable, which is a real
    answer: no configured instance and no usable key."""

    reads_default_workspace: bool
    """Whether the workspace-scoped alias and policy layers may be read.

    ``services/alias_service`` and ``services/policy_store`` read the deployment's
    default workspace when no workspace is named, which is what a master-key
    caller wants and what a session used to get. On a multi-tenant deployment that
    workspace belongs to one organization, so serving its stored aliases to
    everybody publishes another tenant's names: the allow-list does not catch
    them, because an alias pointing at a configured instance is a target every
    tenant may reach. True only when this caller may actually see that workspace,
    which on a single-tenant deployment is everyone in it.
    """

    deployment_supplied_models: HostedModels
    """Hosted models the deployment pays for in at least one of the organization's workspaces.

    The pricing question, decided organization-wide and per model; see
    ``deployment_key_models`` for what this caller reaches on the deployment's key.
    """

    offered_keys: frozenset[str]
    """Canonical ``provider:model`` selectors the organization offers and serves.

    The allow-list above says what this caller *may* reach; this says what the
    catalog should *list*. The two are different questions for these models
    alone: discovery dials ``config.providers`` instances only, so a model on an
    organization's own key is permitted by the allow-list and listed by nothing.
    Empty for a caller with no offered models, which is every caller on a
    deployment where nobody has adopted any.
    """

    hosted_keys: frozenset[str] = frozenset()
    """Selectors the deployment's hosted providers switched on for this caller, listed like ``offered_keys``."""
    deployment_key_models: HostedModels = field(default_factory=dict)
    """What the caller reaches on a deployment-owned key, by provider, for the credential label.

    Narrowed to the workspaces this caller acts in, less every provider the
    organization's own key serves there, so a hosted account another workspace
    uses does not describe an offering this caller can only call on its own key.
    """


async def resolve_hosted_models(
    model_provider: ModelProviderPort | None, organization_id: uuid.UUID | None
) -> HostedModels:
    if model_provider is None:
        return {}
    hosted = await model_provider.get_hosted_models(organization_id=organization_id)
    return {provider_key(provider): roster for provider, roster in hosted.items()}


def hosted_allowlist_entries(hosted_models: HostedModels, providers: frozenset[str]) -> set[str]:
    """A provider contributes each advertised model, so a model switched off leaves the catalog as
    it left dispatch; one advertising none contributes ``provider:*``.
    """
    entries: set[str] = set()
    for provider in providers:
        advertised = hosted_models.get(provider)
        if advertised is None:
            entries.add(f"{provider}:*")
        else:
            entries.update(f"{provider}:{model}" for model in advertised)
    return entries


async def resolve_organization_byo_providers(db: AsyncSession, organization_id: uuid.UUID | None) -> frozenset[str]:
    """Looser than ``OrgProviderKeyService.get_byo_providers``: this asks whether any workspace
    could, not whether every one does.
    """
    if organization_id is None:
        return frozenset()
    live = await OrgProviderKeyRepository(db).list_live_keys(organization_id)
    return frozenset(key.selector_prefix for key in live if key_is_usable(key))


async def resolve_workspace_byo_providers(db: AsyncSession, workspace_id: uuid.UUID | None) -> frozenset[str]:
    """Narrowed as dispatch is: the key active in that workspace holding a credential; a key in
    another workspace does not count.
    """
    if workspace_id is None:
        return frozenset()
    return await OrgProviderKeyService(db).get_workspace_byo_providers(workspace_id=workspace_id)


def _narrowed(
    prefix: str,
    offered: list[str] | None,
    restricted: list[str] | None,
) -> set[str]:
    """No offered rows means never refreshed and all reachable, no restriction rows means no
    narrowing, an empty list means nothing reachable.
    """
    if offered is None and restricted is None:
        return {f"{prefix}:*"}
    if offered is None:
        allowed = set(restricted or ())
    elif restricted is None:
        allowed = set(offered)
    else:
        allowed = set(offered) & set(restricted)
    return {f"{prefix}:{model}" for model in allowed}


async def _get_byo_allowlist(db: AsyncSession, active_keys: dict[uuid.UUID, dict[str, OrgProviderKey]]) -> set[str]:
    """The union across the workspaces: a model one of them can call is one this caller can call."""
    usable = {
        (workspace_id, key.id): provider
        for workspace_id, keys in active_keys.items()
        for provider, key in keys.items()
        if key_is_usable(key)
    }
    restrictions = await WorkspaceProviderModelRestrictionRepository(db).list_for_workspace_keys(usable)
    offered = await OrgProviderKeyModelRepository(db).enabled_models_for_keys({key for _, key in usable})
    allowlist: set[str] = set()
    for (workspace_id, key_id), provider in usable.items():
        allowlist |= _narrowed(
            provider_key(provider),
            offered.get(key_id),
            restrictions.get((workspace_id, key_id)),
        )
    return allowlist


async def _sees_default_workspace(db: AsyncSession, scope: VisibleWorkspaceScope) -> bool:
    """Looked up, not created: ``default_workspace_id`` provisions a workspace, which a catalog read
    must not do.
    """
    default_workspace_id = await lookup_default_workspace_id(db)
    if default_workspace_id is None:
        return False
    if not scope.sees_every_workspace:
        return default_workspace_id in (scope.workspace_ids or [])
    owner = (
        await db.execute(select(col(Workspace.organization_id)).where(col(Workspace.id) == default_workspace_id))
    ).scalar_one_or_none()
    return owner == scope.organization.id


async def resolve_workspace_offered_keys(db: AsyncSession, workspace_id: uuid.UUID | None) -> frozenset[str]:
    """``catalog_scope`` answers an API key from its stored allow-list without resolving its
    organization, so adopted models would miss those callers.
    """
    if workspace_id is None:
        return frozenset()
    organization_id = await organization_for_workspace_id(db, workspace_id)
    if organization_id is None:
        return frozenset()
    active_keys = await OrgProviderKeyService(db).get_active_keys(
        organization_id=organization_id, workspace_ids=[workspace_id]
    )
    entries = await _get_byo_allowlist(db, active_keys)
    # A ``provider:*`` entry is an unnarrowed key and says nothing about what to list.
    return frozenset(entry for entry in entries if not entry.endswith(":*"))


async def resolve_organization_offered_keys(db: AsyncSession, organization_id: uuid.UUID) -> frozenset[str]:
    live = [key for key in await OrgProviderKeyRepository(db).list_live_keys(organization_id) if key_is_usable(key)]
    if not live:
        return frozenset()
    offered = await OrgProviderKeyModelRepository(db).enabled_models_for_keys({key.id for key in live})
    entries: set[str] = set()
    for key in live:
        entries |= _narrowed(key.selector_prefix, offered.get(key.id), None)
    return frozenset(entry for entry in entries if not entry.endswith(":*"))


async def resolve_all_organizations_offered_keys(db: AsyncSession) -> dict[uuid.UUID, frozenset[str]]:
    live = [key for key in await OrgProviderKeyRepository(db).list_all_live() if key_is_usable(key)]
    if not live:
        return {}
    offered = await OrgProviderKeyModelRepository(db).enabled_models_for_keys({key.id for key in live})
    by_organization: dict[uuid.UUID, set[str]] = {}
    for key in live:
        entries = _narrowed(key.selector_prefix, offered.get(key.id), None)
        by_organization.setdefault(key.organization_id, set()).update(
            entry for entry in entries if not entry.endswith(":*")
        )
    return {organization: frozenset(keys) for organization, keys in by_organization.items() if keys}


async def resolve_all_organizations_slug_providers(db: AsyncSession) -> dict[uuid.UUID, dict[str, str]]:
    by_organization: dict[uuid.UUID, dict[str, str]] = {}
    for key in await OrgProviderKeyRepository(db).list_all_live():
        if key.slug is not None:
            by_organization.setdefault(key.organization_id, {})[key.slug] = key.provider
    return by_organization


async def resolve_default_workspace_offered_keys(db: AsyncSession) -> frozenset[str]:
    """Uses ``lookup_default_workspace_id`` because ``default_workspace_id`` provisions a workspace,
    which a catalog read must not do.
    """
    workspace_id = await lookup_default_workspace_id(db)
    if workspace_id is None:
        return frozenset()
    organization_id = await organization_for_workspace_id(db, workspace_id)
    if organization_id is None:
        return frozenset()
    return await resolve_organization_offered_keys(db, organization_id)


async def resolve_session_catalog_scope(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    user: User,
    organizations: OrganizationService | None = None,
    model_provider: ModelProviderPort | None,
    workspace_id: uuid.UUID | None = None,
) -> SessionCatalogScope:
    """Without ``workspace_id`` this never answers unrestricted; an owner or admin gets the whole
    organization, a member their own workspaces.
    """
    services = organizations if organizations is not None else OrganizationService(db, membership_listener=None)
    allowlist = {f"{instance}:*" for instance in config.providers}
    if workspace_id is not None:
        workspace = await resolve_visible_workspace(db, user=user, workspace_id=workspace_id, organizations=services)
        organization = await services.get_active_organization_for_user(user)
        scope = VisibleWorkspaceScope(organization=organization, workspace_ids=[workspace.id])
    else:
        try:
            scope = await resolve_visible_workspace_scope(db, user=user, organizations=services)
        except (TenancyForbiddenError, TenancyNotFoundError):
            return SessionCatalogScope(
                allowlist=sorted(allowlist),
                reads_default_workspace=False,
                deployment_supplied_models={},
                offered_keys=frozenset(),
            )

    provider_keys = OrgProviderKeyService(db)
    hosted_models = await resolve_hosted_models(model_provider, scope.organization.id)
    organization_hosted_models = hosted_models
    hosted = frozenset(hosted_models)
    if scope.sees_every_workspace:
        live_keys = [
            live
            for live in await OrgProviderKeyRepository(db).list_live_keys(scope.organization.id)
            if key_is_usable(live)
        ]
        # This caller sees every workspace, so no workspace narrowing applies, but what the
        # organization withdrew still does.
        offered = await OrgProviderKeyModelRepository(db).enabled_models_for_keys({live.id for live in live_keys})
        byo_allowlist: set[str] = set()
        for live in live_keys:
            byo_allowlist |= _narrowed(live.selector_prefix, offered.get(live.id), None)
        reachable_hosted = hosted
    else:
        active_keys = await provider_keys.get_active_keys(
            organization_id=scope.organization.id, workspace_ids=scope.workspace_ids or []
        )
        byo_allowlist = await _get_byo_allowlist(db, active_keys)
        reachable: dict[str, set[str] | None] = {}
        for workspace_id, keys in active_keys.items():
            for provider, roster in narrow_hosted_models(hosted_models, workspace_id, scope.organization.id).items():
                if (key := keys.get(provider)) is not None and has_credential(key):
                    continue
                if roster is None or (provider in reachable and reachable[provider] is None):
                    reachable[provider] = None
                else:
                    reachable[provider] = (reachable.get(provider) or set()) | roster
        reachable_hosted = frozenset(reachable)
        hosted_models = {
            provider: None if roster is None else frozenset(roster) for provider, roster in reachable.items()
        }
    byo_providers = (
        await provider_keys.get_byo_providers(organization_id=scope.organization.id) if hosted else frozenset()
    )
    deployment_supplied_models = {
        provider: roster for provider, roster in organization_hosted_models.items() if provider not in byo_providers
    }
    # A caller who sees every workspace reaches the deployment's key wherever the
    # organization has no key of its own; a member's reachable roster already
    # excludes the providers their workspaces call on the organization's key.
    deployment_key_models = deployment_supplied_models if scope.sees_every_workspace else hosted_models
    allowlist |= byo_allowlist
    allowlist |= hosted_allowlist_entries(hosted_models, reachable_hosted)
    return SessionCatalogScope(
        allowlist=sorted(allowlist),
        reads_default_workspace=await _sees_default_workspace(db, scope),
        deployment_supplied_models=deployment_supplied_models,
        deployment_key_models=deployment_key_models,
        offered_keys=frozenset(entry for entry in byo_allowlist if not entry.endswith(":*")),
        hosted_keys=frozenset(
            entry for entry in hosted_allowlist_entries(hosted_models, reachable_hosted) if not entry.endswith(":*")
        ),
    )


async def resolve_session_model_allowlist(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    user: User,
    organizations: OrganizationService | None = None,
    model_provider: ModelProviderPort | None,
) -> list[str]:
    scope = await resolve_session_catalog_scope(
        db, config, user=user, organizations=organizations, model_provider=model_provider
    )
    return scope.allowlist


__all__ = [
    "SessionCatalogScope",
    "hosted_allowlist_entries",
    "resolve_all_organizations_offered_keys",
    "resolve_hosted_models",
    "resolve_organization_byo_providers",
    "resolve_session_catalog_scope",
    "resolve_session_model_allowlist",
    "resolve_workspace_byo_providers",
    "workspace_organizations",
]
