"""A workspace row can only take away from the hosted port's answer, never grant; no row is full
inheritance.
"""

import asyncio
import hashlib
import json
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

from gateway.core.settings.inference import data_location_admitted
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.exceptions.providers_exceptions import (
    ProviderFilterChangedError,
    WorkspaceHostedModelsInvalidError,
    WorkspaceHostedProviderNotFoundError,
    WorkspaceProviderFilterInvalidError,
)
from gateway.log_config import logger
from gateway.models.providers import (
    OrganizationProviderFilters,
    WorkspaceHostedProviderAccess,
    WorkspaceProviderFilters,
    WorkspaceProviderPolicy,
)
from gateway.models.providers import ProviderFilterLists as ProviderFilterRow
from gateway.models.tenancy import User, Workspace
from gateway.ports.model_provider_port import HostedAccessDeniedError, HostedCredential, HostedModels
from gateway.repositories.providers import (
    FILTER_COLUMNS,
    OrganizationProviderFilterRepository,
    ProviderFilterDatabase,
    StoredProviderFilter,
    WorkspaceHostedAccessRepository,
    WorkspaceProviderFilterRepository,
    WorkspaceProviderPolicyRepository,
)
from gateway.schemas.providers import (
    OrganizationProviderFiltersPublic,
    OrganizationProviderFiltersRequest,
    ProviderFilterLists,
    ProviderFiltersRequest,
    WorkspaceHostedProviderAccessRequest,
    WorkspaceHostedProviderPublic,
    WorkspaceHostedProvidersPublic,
    WorkspaceProviderFiltersPublic,
    WorkspaceProviderFiltersRequest,
    WorkspaceProviderPolicyPublic,
    WorkspaceProviderPolicyRequest,
)
from gateway.services.providers._hosted_name_index import (
    hosted_data_locations,
    hosted_implementation,
    hosted_region_parent,
    hosted_zero_data_retention,
)
from gateway.services.providers._hosted_vendors import filter_vendor_of
from gateway.services.tenancy.authorization import WorkspaceAccess, lock_organization_settings, workspace_organizations
from gateway.services.workspace_scope import cached_workspace_organization
from gateway.types.filter_level import FilterLevel

WORKSPACE_HOSTED_ACCESS_CACHE_TTL_SECONDS = 30.0


@dataclass(frozen=True)
class WorkspaceHostedRule:
    enabled: bool
    models: frozenset[str] | None


class WorkspaceHostedAccessDeniedError(HostedAccessDeniedError): ...


FilterKind = Literal["provider", "vendor"]
FilterSide = Literal["allowed", "blocked"]


@dataclass(frozen=True)
class ProviderFilterRefusal:
    """Which list refused a call: ``blocked`` for a name on it, ``allowed`` for one missing from it.

    ``name`` is the provider name the list matched, or the maker as the catalog names it.
    """

    kind: FilterKind
    side: FilterSide
    name: str
    level: FilterLevel = "organization"


class WorkspaceProviderFilteredError(WorkspaceHostedAccessDeniedError):
    def __init__(self, message: str, workspace_id: uuid.UUID | None, *, refusal: ProviderFilterRefusal) -> None:
        super().__init__(message, workspace_id)
        self.refusal = refusal


_rules: dict[uuid.UUID, dict[str, WorkspaceHostedRule]] = {}
_zero_retention_workspaces: frozenset[uuid.UUID] = frozenset()
_allowed_locations: dict[uuid.UUID, frozenset[str]] = {}
_org_filters: dict[uuid.UUID, StoredProviderFilter] = {}
_workspace_filters: dict[uuid.UUID, StoredProviderFilter] = {}
_workspace_orgs: dict[uuid.UUID, uuid.UUID] = {}
# Set only by a listing that shows what filters hide; nothing is served under it.
_suspended_levels: ContextVar[frozenset[FilterLevel]] = ContextVar("suspended_filter_levels", default=frozenset())
_refresh_count = 0
_applied_refresh = 0


def workspace_requires_zero_data_retention(workspace_id: uuid.UUID | None) -> bool:
    return workspace_id is not None and workspace_id in _zero_retention_workspaces


def workspace_allowed_data_locations(workspace_id: uuid.UUID | None) -> frozenset[str] | None:
    return None if workspace_id is None else _allowed_locations.get(workspace_id)


def narrow_to_workspace_locations(
    credential: HostedCredential,
    allowed: frozenset[str] | None,
    workspace_id: uuid.UUID | None,
    provider: str,
    *,
    accepted_work: bool = False,
) -> HostedCredential:
    if allowed is None:
        return credential
    kept = [
        candidate for candidate in credential.candidates() if data_location_admitted(candidate.data_location, allowed)
    ]
    if not kept:
        if accepted_work:
            return credential
        raise WorkspaceHostedAccessDeniedError(
            f"No region of hosted provider '{provider}' keeps data where this workspace allows", workspace_id
        )
    return replace(kept[0], alternates=tuple(kept[1:]))


@contextmanager
def provider_filters_suspended(*levels: FilterLevel) -> Iterator[None]:
    """Lift the filters of ``levels``, or of both where none is named."""
    token = _suspended_levels.set(frozenset(levels or get_args(FilterLevel)))
    try:
        yield
    finally:
        _suspended_levels.reset(token)


@dataclass(frozen=True)
class _RequestPolicy:
    organization_id: uuid.UUID
    organization: StoredProviderFilter | None
    workspace_id: uuid.UUID | None
    workspace: StoredProviderFilter | None


# A worker's background snapshot may predate an administrator's last save. Bind
# the committed policy to this admission so parallel requests cannot replace it.
_request_provider_policy: ContextVar[_RequestPolicy | None] = ContextVar("_request_provider_policy", default=None)


async def load_request_provider_filter(
    db: ProviderFilterDatabase, organization_id: uuid.UUID | None, workspace_id: uuid.UUID | None = None
) -> None:
    _request_provider_policy.set(None)
    if organization_id is not None:
        organization, workspace = await OrganizationProviderFilterRepository(db).current(organization_id, workspace_id)
        _request_provider_policy.set(_RequestPolicy(organization_id, organization, workspace_id, workspace))


def org_provider_filter(organization_id: uuid.UUID | None) -> StoredProviderFilter | None:
    if organization_id is None or "organization" in _suspended_levels.get():
        return None
    bound = _request_provider_policy.get()
    if bound is not None and bound.organization_id == organization_id:
        return bound.organization
    return _org_filters.get(organization_id)


def _workspace_own_filter(workspace_id: uuid.UUID) -> StoredProviderFilter | None:
    if "workspace" in _suspended_levels.get():
        return None
    bound = _request_provider_policy.get()
    if bound is not None and bound.workspace_id == workspace_id:
        return bound.workspace
    return _workspace_filters.get(workspace_id)


type LevelFilters = tuple[tuple[FilterLevel, StoredProviderFilter], ...]


def workspace_provider_filters(
    workspace_id: uuid.UUID | None, organization_id: uuid.UUID | None = None
) -> LevelFilters:
    """Every filter a request billed to the workspace must pass, the organization's first so it is
    the one named where both refuse. Never merged: an allow list left empty by intersecting would
    read as unset.

    A caller that knows the workspace's organization passes it: the cached map holds only workspaces
    whose organization had a filter at the last refresh.
    """
    if workspace_id is None:
        return ()
    bound = _request_provider_policy.get()
    # Admission resolves a new workspace before the next policy refresh.
    if bound is not None and bound.workspace_id == workspace_id:
        organization_id = bound.organization_id
    elif organization_id is None:
        organization_id = _workspace_orgs.get(workspace_id) or cached_workspace_organization(workspace_id)
    levels: tuple[tuple[FilterLevel, StoredProviderFilter | None], ...] = (
        ("organization", org_provider_filter(organization_id)),
        ("workspace", _workspace_own_filter(workspace_id)),
    )
    return tuple((level, stored) for level, stored in levels if stored is not None)


def filter_provider_name(name: str) -> str:
    """The name a filter list matches: a region-pinned hosted name is ruled by its provider's."""
    return (hosted_region_parent(name) or name).lower()


def trial_provider_filter(
    *,
    allowed_providers: Iterable[str] | None,
    blocked_providers: Iterable[str] | None,
    allowed_vendors: Iterable[str] | None,
    blocked_vendors: Iterable[str] | None,
) -> StoredProviderFilter:
    """Lists not saved yet, matched as saved ones would be."""
    allowed = frozenset(filter_provider_name(name) for name in allowed_providers or ())
    vendors = frozenset(name.lower() for name in allowed_vendors or ())
    return StoredProviderFilter(
        allowed_providers=allowed or None,
        blocked_providers=frozenset(filter_provider_name(name) for name in blocked_providers or ()),
        allowed_vendors=vendors or None,
        blocked_vendors=frozenset(name.lower() for name in blocked_vendors or ()),
    )


def filter_names_of(instance: str, key_provider: str | None = None) -> tuple[str, ...]:
    """The names a list matches an offering by: an organization key named by a slug answers to
    the slug and to its provider type, so a list can hold one key or every key of a type.
    """
    if key_provider is None:
        return (filter_provider_name(instance),)
    return tuple(dict.fromkeys((instance.lower(), key_provider.lower())))


def _provider_refusal(stored: StoredProviderFilter, names: tuple[str, ...]) -> ProviderFilterRefusal | None:
    if blocked := next((name for name in names if name in stored.blocked_providers), None):
        return ProviderFilterRefusal("provider", "blocked", blocked)
    if stored.allowed_providers is not None and not any(name in stored.allowed_providers for name in names):
        return ProviderFilterRefusal("provider", "allowed", names[0])
    return None


def provider_filter_admits_provider(stored: StoredProviderFilter, *names: str) -> bool:
    """``names`` are already folded, as :func:`filter_names_of` gives them."""
    return _provider_refusal(stored, names) is None


def _vendor_refusal(stored: StoredProviderFilter, vendor: str) -> ProviderFilterRefusal | None:
    name = vendor.lower()
    if name in stored.blocked_vendors:
        return ProviderFilterRefusal("vendor", "blocked", vendor)
    if stored.allowed_vendors is not None and name not in stored.allowed_vendors:
        return ProviderFilterRefusal("vendor", "allowed", vendor)
    return None


def provider_filter_admits_vendor(stored: StoredProviderFilter, vendor: str) -> bool:
    return _vendor_refusal(stored, vendor) is None


def _stored_filter_refusal(
    stored: StoredProviderFilter, *, names: tuple[str, ...], implementation: str, model: str | None
) -> ProviderFilterRefusal | None:
    # A maker rule refuses the model on every provider, so it is the one named where both apply.
    if model is not None and (stored.allowed_vendors is not None or stored.blocked_vendors):
        vendor = filter_vendor_of(implementation, model)
        if (refusal := _vendor_refusal(stored, vendor)) is not None:
            return refusal
    return _provider_refusal(stored, names)


def provider_filter_refusal(
    workspace_id: uuid.UUID | None, *, names: tuple[str, ...], implementation: str, model: str | None
) -> ProviderFilterRefusal | None:
    """``names`` come from :func:`filter_names_of`; ``model`` is None for a call that names none,
    which only the provider lists can refuse.
    """
    for level, stored in workspace_provider_filters(workspace_id):
        refusal = _stored_filter_refusal(stored, names=names, implementation=implementation, model=model)
        if refusal is not None:
            return replace(refusal, level=level)
    return None


def org_provider_filter_refusal(
    organization_id: uuid.UUID | None, *, names: tuple[str, ...], implementation: str, model: str | None
) -> ProviderFilterRefusal | None:
    stored = org_provider_filter(organization_id)
    if stored is None:
        return None
    return _stored_filter_refusal(stored, names=names, implementation=implementation, model=model)


def cached_workspace_hosted_rule(workspace_id: uuid.UUID, provider: str) -> WorkspaceHostedRule | None:
    return _rules.get(workspace_id, {}).get(provider)


def ensure_workspace_may_use_hosted(
    workspace_id: uuid.UUID | None,
    provider: str,
    model: str | None,
    *,
    accepted_work: bool = False,
) -> None:
    """``accepted_work`` is a call on a batch or video already accepted by the provider: it passes
    the workspace's own rule and requirements, so that work is still read and billed after the
    workspace changes them, while a new submission is refused.
    """
    if workspace_id is None:
        return
    # A name pinning a region is ruled by its provider's row.
    provider = hosted_region_parent(provider) or provider
    filtered = (
        provider_filter_refusal(
            workspace_id,
            names=filter_names_of(provider),
            implementation=hosted_implementation(provider) or provider,
            model=model,
        )
        if model is not None
        else None
    )
    if filtered is not None:
        raise WorkspaceProviderFilteredError(
            f"Hosted provider '{provider}' is excluded by this {filtered.level}'s {filtered.kind} filters",
            workspace_id,
            refusal=filtered,
        )
    if accepted_work:
        return
    if workspace_requires_zero_data_retention(workspace_id) and not hosted_zero_data_retention(provider):
        raise WorkspaceHostedAccessDeniedError(
            f"Hosted provider '{provider}' is not declared zero data retention, which this workspace requires",
            workspace_id,
        )
    rule = cached_workspace_hosted_rule(workspace_id, provider)
    if rule is None:
        return
    if not rule.enabled:
        raise WorkspaceHostedAccessDeniedError(
            f"Hosted provider '{provider}' is switched off for this workspace", workspace_id
        )
    if model is not None and rule.models is not None and model not in rule.models:
        raise WorkspaceHostedAccessDeniedError(
            f"Model '{model}' is not allowed on hosted provider '{provider}' in this workspace", workspace_id
        )


def workspace_may_use_hosted(workspace_id: uuid.UUID, provider: str, model: str | None) -> bool:
    try:
        ensure_workspace_may_use_hosted(workspace_id, provider, model)
    except WorkspaceHostedAccessDeniedError:
        return False
    return True


def narrow_hosted_models(
    hosted: HostedModels, workspace_id: uuid.UUID | None, organization_id: uuid.UUID | None = None
) -> HostedModels:
    if workspace_id is None:
        return hosted
    if workspace_requires_zero_data_retention(workspace_id):
        hosted = {provider: roster for provider, roster in hosted.items() if hosted_zero_data_retention(provider)}
    if (allowed := workspace_allowed_data_locations(workspace_id)) is not None:
        hosted = {
            provider: roster
            for provider, roster in hosted.items()
            if any(data_location_admitted(location, allowed) for location in hosted_data_locations(provider))
        }
    # A maker list is judged per model where the model is known, since a roster may be null (any).
    if filters := workspace_provider_filters(workspace_id, organization_id):
        hosted = {
            provider: roster
            for provider, roster in hosted.items()
            if all(provider_filter_admits_provider(stored, *filter_names_of(provider)) for _, stored in filters)
        }
    rules = _rules.get(workspace_id)
    if not rules:
        return hosted
    narrowed: dict[str, frozenset[str] | None] = {}
    for provider, roster in hosted.items():
        rule = rules.get(provider)
        if rule is None:
            narrowed[provider] = roster
        elif not rule.enabled:
            continue
        elif rule.models is None:
            narrowed[provider] = roster
        else:
            narrowed[provider] = rule.models if roster is None else roster & rule.models
    return narrowed


def _rule_of(row: WorkspaceHostedProviderAccess) -> WorkspaceHostedRule:
    return WorkspaceHostedRule(enabled=row.enabled, models=frozenset(row.models) if row.models is not None else None)


async def refresh_workspace_hosted_access_cache(uow: UnitOfWork) -> None:
    """Numbered before the read, so a refresh whose read began earlier never replaces what a later
    one applied.
    """
    global _rules, _zero_retention_workspaces, _allowed_locations  # noqa: PLW0603
    global _org_filters, _workspace_filters, _workspace_orgs  # noqa: PLW0603
    global _refresh_count, _applied_refresh  # noqa: PLW0603

    _refresh_count += 1
    number = _refresh_count
    async with uow:
        rows = await WorkspaceHostedAccessRepository(uow).list_all()
        # One read, so every requirement of a workspace comes from the same version of its row.
        requirements = await WorkspaceProviderPolicyRepository(uow).requirements()
    # Publish workspace requirements independently of the optional filter snapshot.
    if number < _applied_refresh:
        return
    rules: dict[uuid.UUID, dict[str, WorkspaceHostedRule]] = {}
    for row in rows:
        rules.setdefault(row.workspace_id, {})[row.provider] = _rule_of(row)
    _rules, _zero_retention_workspaces, _allowed_locations, _applied_refresh = (
        rules,
        requirements.zero_retention,
        requirements.locations,
        number,
    )
    async with uow:
        org_filters = await OrganizationProviderFilterRepository(uow).all_filters()
        workspace_filters = await WorkspaceProviderFilterRepository(uow).all_filters()
        workspace_orgs = await workspace_organizations(uow, org_filters)
    if number == _applied_refresh:
        _org_filters, _workspace_filters, _workspace_orgs = org_filters, workspace_filters, workspace_orgs


def reset_workspace_hosted_access_cache() -> None:
    _request_provider_policy.set(None)
    global _rules, _zero_retention_workspaces, _allowed_locations, _applied_refresh  # noqa: PLW0603
    global _org_filters, _workspace_filters, _workspace_orgs  # noqa: PLW0603

    _rules, _zero_retention_workspaces, _allowed_locations, _applied_refresh = {}, frozenset(), {}, 0
    _org_filters, _workspace_filters, _workspace_orgs = {}, {}, {}


async def _refresh_on_a_session_of_its_own() -> None:
    async with create_unit_of_work() as uow:
        await refresh_workspace_hosted_access_cache(uow)


async def load_workspace_hosted_access_at_startup() -> None:
    reset_workspace_hosted_access_cache()
    try:
        await _refresh_on_a_session_of_its_own()
    except Exception:
        logger.exception("Failed to load workspace hosted provider access; continuing with none cached")


async def run_workspace_hosted_access_refresher(
    interval: float = WORKSPACE_HOSTED_ACCESS_CACHE_TTL_SECONDS,
) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await _refresh_on_a_session_of_its_own()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Workspace hosted provider access refresh failed; retrying in %ss", interval, exc_info=True)


def _validated_models(models: list[str] | None, served: frozenset[str] | None) -> list[str] | None:
    if models is None:
        return None
    cleaned = list(dict.fromkeys(name.strip() for name in models if name.strip()))
    if not cleaned:
        raise WorkspaceHostedModelsInvalidError(
            "Choose at least one model, or allow every model. To block the provider, switch it off."
        )
    if served is not None:
        unknown = [name for name in cleaned if name not in served]
        if unknown:
            raise WorkspaceHostedModelsInvalidError(f"Not served on this provider: {', '.join(sorted(unknown))}")
    return cleaned


class WorkspaceHostedAccessService:
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        rules: WorkspaceHostedAccessRepository,
        policies: WorkspaceProviderPolicyRepository,
        filters: OrganizationProviderFilterRepository,
        workspace_filters: WorkspaceProviderFilterRepository,
        access: WorkspaceAccess,
        hosted_models: Callable[[uuid.UUID | None], Awaitable[HostedModels]],
        byo_providers: Callable[[uuid.UUID], Awaitable[frozenset[str]]],
        key_names: Callable[[uuid.UUID], Awaitable[dict[uuid.UUID, tuple[str, ...]]]],
        refresh_cache: Callable[[], Awaitable[None]],
    ) -> None:
        self.uow = uow
        self.rules = rules
        self.policies = policies
        self.filters = filters
        self.workspace_filters = workspace_filters
        self.access = access
        self.hosted_models = hosted_models
        self.byo_providers = byo_providers
        self.key_names = key_names
        self.refresh_cache = refresh_cache

    async def list_for_workspace(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceHostedProvidersPublic:
        workspace = await self.access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        hosted = await self.hosted_models(workspace.organization_id)
        own_key = await self.byo_providers(workspace.id)
        async with self.uow:
            stored = {row.provider: row for row in await self.rules.list_for_workspace(workspace.id)}
        return WorkspaceHostedProvidersPublic(
            data=[
                _public(provider, hosted[provider], stored.get(provider), served_by_own_key=provider in own_key)
                for provider in sorted(hosted)
            ]
        )

    async def set_access(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        provider: str,
        request: WorkspaceHostedProviderAccessRequest,
    ) -> WorkspaceHostedProviderPublic:
        """The inherited state (on, every model) is stored as no row, so sending it is the same as a
        reset.
        """
        workspace = await self.access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self.access.require_workspace_management_access(user=user, workspace=workspace)
        hosted = await self.hosted_models(workspace.organization_id)
        if provider not in hosted:
            raise WorkspaceHostedProviderNotFoundError(provider)
        # Switching off checks no name against the roster: the list it keeps may
        # name a model the deployment has since dropped, and that must not hold
        # the provider on.
        models = _validated_models(request.models, hosted[provider] if request.enabled else None)
        async with self.uow:
            if request.enabled and models is None:
                await self.rules.delete_for(workspace.id, provider)
                row = None
            else:
                row = await self.rules.put(workspace.id, provider, enabled=request.enabled, models=models)
        await self.refresh_cache()
        own_key = await self.byo_providers(workspace.id)
        return _public(provider, hosted[provider], row, served_by_own_key=provider in own_key)

    async def get_policy(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceProviderPolicyPublic:
        workspace = await self.access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        async with self.uow:
            policy = await self.policies.get_for(workspace.id)
        return _policy_public(policy)

    async def set_policy(
        self, *, user: User, workspace_id: uuid.UUID, request: WorkspaceProviderPolicyRequest
    ) -> WorkspaceProviderPolicyPublic:
        workspace = await self.access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self.access.require_workspace_management_access(user=user, workspace=workspace)
        async with self.uow:
            policy = await self.policies.put(
                workspace.id,
                require_zero_data_retention=request.require_zero_data_retention,
                allowed_data_locations=request.allowed_data_locations,
                set_locations="allowed_data_locations" in request.model_fields_set,
            )
        await self.refresh_cache()
        return _policy_public(policy)

    async def get_provider_filters(self, *, user: User) -> OrganizationProviderFiltersPublic:
        organization = await self.access.require_organization_management_access(user=user)
        async with self.uow:
            stored = await self.filters.get_for(organization.id)
        return _provider_filters_public(organization.id, stored)

    async def set_provider_filters(
        self, *, user: User, request: OrganizationProviderFiltersRequest
    ) -> OrganizationProviderFiltersPublic:
        organization = await self.access.require_organization_management_access(user=user)
        async with self.uow:
            # Concurrent edits to opposite lists must validate against the preceding write.
            await lock_organization_settings(self.uow, organization.id)
            stored = await self.filters.get_for(organization.id)
            lists = _checked_lists(organization.id, stored, request)
            filters = await self.filters.put(organization.id, lists=lists)
        # Read before the refresh, whose failure would expire the rows.
        saved = _provider_filters_public(organization.id, filters)
        await self._publish_filters()
        return saved

    async def get_workspace_provider_filters(
        self, *, user: User, workspace_id: uuid.UUID
    ) -> WorkspaceProviderFiltersPublic:
        workspace = await self.access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        async with self.uow:
            organization = await self.filters.get_for(workspace.organization_id)
            own = await self.workspace_filters.get_for(workspace.id)
        return await self._workspace_filters_public(workspace, organization, own)

    async def set_workspace_provider_filters(
        self, *, user: User, workspace_id: uuid.UUID, request: WorkspaceProviderFiltersRequest
    ) -> WorkspaceProviderFiltersPublic:
        workspace = await self.access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self.access.require_workspace_management_access(user=user, workspace=workspace)
        async with self.uow:
            # The organization's row, since a workspace row lock holds nothing on SQLite.
            await lock_organization_settings(self.uow, workspace.organization_id)
            organization = await self.filters.get_for(workspace.organization_id)
            stored = await self.workspace_filters.get_for(workspace.id)
            lists = _checked_lists(workspace.id, stored, request)
            own = await self.workspace_filters.put(workspace.id, lists=lists)
        try:
            return await self._workspace_filters_public(workspace, organization, own)
        finally:
            # After the rows are read, since a refresh that fails would expire them.
            await self._publish_filters()

    async def preview_scope(
        self, *, user: User, workspace_id: uuid.UUID | None
    ) -> tuple[uuid.UUID, StoredProviderFilter | None]:
        """The organization a preview reads, after checking the caller may edit that scope, and the
        filter the previewed lists sit inside: the organization's for a workspace, none for itself.
        """
        if workspace_id is None:
            organization = await self.access.require_organization_management_access(user=user)
            return organization.id, None
        workspace = await self.access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self.access.require_workspace_management_access(user=user, workspace=workspace)
        async with self.uow:
            organization_filter, _ = await self.filters.current(workspace.organization_id, None)
        return workspace.organization_id, organization_filter

    async def _publish_filters(self) -> None:
        _request_provider_policy.set(None)
        try:
            await self.refresh_cache()
        except Exception:
            logger.exception("Provider filters committed. Background cache refresh will retry.")

    async def _workspace_filters_public(
        self,
        workspace: Workspace,
        organization: OrganizationProviderFilters | None,
        own: WorkspaceProviderFilters | None,
    ) -> WorkspaceProviderFiltersPublic:
        hosted = await self.hosted_models(workspace.organization_id)
        keys = await self.key_names(workspace.organization_id)
        levels: list[tuple[FilterLevel, StoredProviderFilter]] = []
        rows: tuple[tuple[FilterLevel, ProviderFilterRow | None], ...] = (
            ("organization", organization),
            ("workspace", own),
        )
        for level, row in rows:
            if row is not None:
                levels.append((level, trial_provider_filter(**_lists_of(row))))

        def blocking(names: tuple[str, ...]) -> FilterLevel | None:
            return next(
                (level for level, stored in levels if not provider_filter_admits_provider(stored, *names)), None
            )

        return WorkspaceProviderFiltersPublic(
            version=_version(workspace.id, own),
            organization=ProviderFilterLists.model_validate(_public_lists(organization)),
            blocked_hosted_providers={
                name: by for name in hosted if (by := blocking(filter_names_of(name))) is not None
            },
            blocked_keys={str(key_id): by for key_id, names in keys.items() if (by := blocking(names)) is not None},
            **_public_lists(own),
        )

    async def reset_access(
        self, *, user: User, workspace_id: uuid.UUID, provider: str
    ) -> WorkspaceHostedProviderPublic:
        """Idempotent."""
        return await self.set_access(
            user=user,
            workspace_id=workspace_id,
            provider=provider,
            request=WorkspaceHostedProviderAccessRequest(enabled=True, models=None),
        )


def _stored_names(column: str, names: list[str] | None) -> list[str] | None:
    if not names:
        return None
    if not column.endswith("_providers"):
        return names
    return list(dict.fromkeys(filter_provider_name(name) for name in names))


def _refuse_overlap(allowed: list[str] | None, blocked: list[str] | None, noun: str) -> None:
    both = sorted(set(allowed or ()) & set(blocked or ()))
    if both:
        raise WorkspaceProviderFilterInvalidError(
            f"A {noun} can't be both allowed and blocked: {', '.join(both)}. Remove it from one list."
        )


def _policy_public(policy: WorkspaceProviderPolicy | None) -> WorkspaceProviderPolicyPublic:
    if policy is None:
        return WorkspaceProviderPolicyPublic(require_zero_data_retention=False)
    return WorkspaceProviderPolicyPublic(
        require_zero_data_retention=policy.require_zero_data_retention,
        allowed_data_locations=policy.allowed_data_locations,
    )


def _checked_lists(
    owner_id: uuid.UUID, stored: ProviderFilterRow | None, request: ProviderFiltersRequest
) -> dict[str, list[str] | None]:
    """The lists a write stores, refused where the owner's row moved or a name would sit on both."""
    if request.expected_version is not None and request.expected_version != _version(owner_id, stored):
        raise ProviderFilterChangedError("The filters changed. Reload before saving.")
    sent = {
        column: _stored_names(column, getattr(request, column))
        for column in FILTER_COLUMNS
        if column in request.model_fields_set
    }
    merged = {column: sent[column] if column in sent else getattr(stored, column, None) for column in FILTER_COLUMNS}
    _refuse_overlap(merged["allowed_providers"], merged["blocked_providers"], "provider")
    _refuse_overlap(merged["allowed_vendors"], merged["blocked_vendors"], "model maker")
    return sent


def _version(owner_id: uuid.UUID, filters: ProviderFilterRow | None) -> str:
    values = [getattr(filters, column, None) for column in FILTER_COLUMNS]
    return hashlib.sha256(json.dumps([str(owner_id), values]).encode()).hexdigest()


def _lists_of(row: ProviderFilterRow) -> dict[str, list[str] | None]:
    return {column: getattr(row, column) for column in FILTER_COLUMNS}


def _public_lists(row: ProviderFilterRow | None) -> dict[str, Any]:
    if row is None:
        return {"allowed_providers": None, "blocked_providers": [], "allowed_vendors": None, "blocked_vendors": []}
    return {
        "allowed_providers": row.allowed_providers or None,
        "blocked_providers": row.blocked_providers or [],
        "allowed_vendors": row.allowed_vendors or None,
        "blocked_vendors": row.blocked_vendors or [],
    }


def _provider_filters_public(
    organization_id: uuid.UUID, filters: OrganizationProviderFilters | None
) -> OrganizationProviderFiltersPublic:
    return OrganizationProviderFiltersPublic(version=_version(organization_id, filters), **_public_lists(filters))


def _sorted(models: Iterable[str] | None) -> list[str] | None:
    return None if models is None else sorted(models)


def _public(
    provider: str,
    served: frozenset[str] | None,
    row: WorkspaceHostedProviderAccess | None,
    *,
    served_by_own_key: bool,
) -> WorkspaceHostedProviderPublic:
    return WorkspaceHostedProviderPublic(
        provider=provider,
        enabled=row.enabled if row is not None else True,
        models=_sorted(row.models) if row is not None else None,
        customized=row is not None,
        served_models=_sorted(served),
        served_by_own_key=served_by_own_key,
        zero_data_retention=hosted_zero_data_retention(provider),
        data_locations=list(hosted_data_locations(provider)),
    )
