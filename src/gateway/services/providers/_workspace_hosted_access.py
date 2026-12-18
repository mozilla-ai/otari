"""A workspace row can only take away from the hosted port's answer, never grant; no row is full
inheritance.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace

from gateway.core.settings.inference import data_location_admitted
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.exceptions.providers_exceptions import (
    WorkspaceHostedModelsInvalidError,
    WorkspaceHostedProviderNotFoundError,
)
from gateway.log_config import logger
from gateway.models.providers import WorkspaceHostedProviderAccess
from gateway.models.tenancy import User
from gateway.ports.model_provider_port import HostedAccessDeniedError, HostedCredential, HostedModels
from gateway.repositories.providers import WorkspaceHostedAccessRepository, WorkspaceProviderPolicyRepository
from gateway.schemas.providers import (
    WorkspaceHostedProviderAccessRequest,
    WorkspaceHostedProviderPublic,
    WorkspaceHostedProvidersPublic,
    WorkspaceProviderPolicyPublic,
    WorkspaceProviderPolicyRequest,
)
from gateway.services.providers._hosted_name_index import (
    hosted_data_locations,
    hosted_region_parent,
    hosted_zero_data_retention,
)
from gateway.services.tenancy.authorization import WorkspaceAccess

WORKSPACE_HOSTED_ACCESS_CACHE_TTL_SECONDS = 30.0


@dataclass(frozen=True)
class WorkspaceHostedRule:
    enabled: bool
    models: frozenset[str] | None


class WorkspaceHostedAccessDeniedError(HostedAccessDeniedError): ...


_rules: dict[uuid.UUID, dict[str, WorkspaceHostedRule]] = {}
_zero_retention_workspaces: frozenset[uuid.UUID] = frozenset()
_allowed_locations: dict[uuid.UUID, frozenset[str]] = {}
_refresh_count = 0
_applied_refresh = 0


def workspace_requires_zero_data_retention(workspace_id: uuid.UUID | None) -> bool:
    return workspace_id is not None and workspace_id in _zero_retention_workspaces


def workspace_allowed_data_locations(workspace_id: uuid.UUID | None) -> frozenset[str] | None:
    return None if workspace_id is None else _allowed_locations.get(workspace_id)


def narrow_to_workspace_locations(
    credential: HostedCredential, allowed: frozenset[str] | None, workspace_id: uuid.UUID | None, provider: str
) -> HostedCredential:
    if allowed is None:
        return credential
    kept = [
        candidate for candidate in credential.candidates() if data_location_admitted(candidate.data_location, allowed)
    ]
    if not kept:
        raise WorkspaceHostedAccessDeniedError(
            f"No region of hosted provider '{provider}' keeps data where this workspace allows", workspace_id
        )
    return replace(kept[0], alternates=tuple(kept[1:]))


def cached_workspace_hosted_rule(workspace_id: uuid.UUID, provider: str) -> WorkspaceHostedRule | None:
    return _rules.get(workspace_id, {}).get(provider)


def ensure_workspace_may_use_hosted(workspace_id: uuid.UUID | None, provider: str, model: str | None) -> None:
    """``model`` is None for a call that names no model, which only the provider's switch can
    refuse.
    """
    if workspace_id is None:
        return
    # A name pinning a region is ruled by its provider's row.
    provider = hosted_region_parent(provider) or provider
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


def narrow_hosted_models(hosted: HostedModels, workspace_id: uuid.UUID | None) -> HostedModels:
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
    global _rules, _zero_retention_workspaces, _allowed_locations, _refresh_count, _applied_refresh  # noqa: PLW0603

    _refresh_count += 1
    number = _refresh_count
    async with uow:
        rows = await WorkspaceHostedAccessRepository(uow).list_all()
        # One read, so both requirements of a workspace come from the same version of its row.
        zero_retention, allowed_locations = await WorkspaceProviderPolicyRepository(uow).requirements()
    if number < _applied_refresh:
        return
    rules: dict[uuid.UUID, dict[str, WorkspaceHostedRule]] = {}
    for row in rows:
        rules.setdefault(row.workspace_id, {})[row.provider] = _rule_of(row)
    _rules, _zero_retention_workspaces, _allowed_locations, _applied_refresh = (
        rules,
        zero_retention,
        allowed_locations,
        number,
    )


def reset_workspace_hosted_access_cache() -> None:
    global _rules, _zero_retention_workspaces, _allowed_locations, _applied_refresh  # noqa: PLW0603

    _rules, _zero_retention_workspaces, _allowed_locations, _applied_refresh = {}, frozenset(), {}, 0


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
        access: WorkspaceAccess,
        hosted_models: Callable[[uuid.UUID | None], Awaitable[HostedModels]],
        byo_providers: Callable[[uuid.UUID], Awaitable[frozenset[str]]],
        refresh_cache: Callable[[], Awaitable[None]],
    ) -> None:
        self.uow = uow
        self.rules = rules
        self.policies = policies
        self.access = access
        self.hosted_models = hosted_models
        self.byo_providers = byo_providers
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
        return WorkspaceProviderPolicyPublic(
            require_zero_data_retention=policy is not None and policy.require_zero_data_retention,
            allowed_data_locations=policy.allowed_data_locations if policy is not None else None,
        )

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
        return WorkspaceProviderPolicyPublic(
            require_zero_data_retention=policy.require_zero_data_retention,
            allowed_data_locations=policy.allowed_data_locations,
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
