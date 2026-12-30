"""A provider's first region keeps its own connection ahead of the new one, so adding a region never
changes what a served request is served on.
"""

from collections.abc import Awaitable, Callable, Sequence

from gateway.core.config import GatewayConfig, hosted_key_optional, region_instance, region_slug_problem
from gateway.core.settings.providers import https_or_loopback_problem
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.providers_exceptions import (
    HostedProviderApiKeyMissingError,
    HostedProviderClientArgsUnreadableError,
    HostedProviderFollowingRegionClientArgsError,
    HostedProviderInvalidRegionSlugError,
    HostedProviderKeyRequiredError,
    HostedProviderLastRegionError,
    HostedProviderNotFoundError,
    HostedProviderRegionAlreadyExistsError,
    HostedProviderRegionClientArgsRequiredError,
    HostedProviderRegionKeyRequiredError,
    HostedProviderRegionNotFoundError,
    HostedProviderUnsafeApiBaseError,
)
from gateway.log_config import logger
from gateway.models.providers import HostedProvider, HostedProviderRegion
from gateway.models.secret_fields import (
    carries_redaction,
    redact_secret_like_values,
    restore_redacted_values,
    stored_secrets_survive,
)
from gateway.repositories.providers import HostedProviderRegionRepository, HostedRegionConflict
from gateway.schemas.providers import (
    HostedProviderRegionCreateRequest,
    HostedProviderRegionPublic,
    HostedProviderRegionUpdateRequest,
)
from gateway.services.model_discovery_service import get_model_cache
from gateway.services.providers._hosted_credentials import (
    client_args_of,
    encrypt_client_args,
    encrypt_key,
    last4,
    normalize_api_base,
    public_api_base,
    region_decryptable,
    safe_origin,
    unmask_api_base,
)
from gateway.services.providers._hosted_name_index import refresh_hosted_name_index
from gateway.services.providers._hosted_sources import HostedSource

PRIMARY_REGION_SLUG = "primary"


def region_public(provider: str, region: HostedProviderRegion) -> HostedProviderRegionPublic:
    return HostedProviderRegionPublic(
        slug=region.slug,
        selector=region_instance(provider, region.slug),
        label=region.label,
        position=region.position,
        enabled=region.enabled,
        data_location=region.data_location,
        has_api_key=region.encrypted_api_key is not None,
        api_key_last4=region.api_key_last4,
        api_base=public_api_base(region.api_base),
        client_args=redact_secret_like_values(client_args_of(region)),
        supported_countries=region.supported_countries,
        decryptable=region_decryptable(region),
        created_at=region.created_at,
        updated_at=region.updated_at,
    )


def _slug(slug: str) -> str:
    if (problem := region_slug_problem(slug)) is not None:
        raise HostedProviderInvalidRegionSlugError(slug, problem)
    return slug


def _primary_slug(row: HostedProvider) -> str:
    if row.data_location is not None and region_slug_problem(row.data_location.lower()) is None:
        return row.data_location.lower()
    return PRIMARY_REGION_SLUG


def _region_origin(row: HostedProvider, region: HostedProviderRegion) -> object:
    return safe_origin(region.api_base if region.api_base is not None else row.api_base)


def _borrows_key_elsewhere(row: HostedProvider, api_base: str | None) -> bool:
    return (
        row.encrypted_api_key is not None
        and api_base is not None
        and safe_origin(api_base) != safe_origin(row.api_base)
    )


def _lacks_needed_key(row: HostedProvider, api_base: str | None) -> bool:
    effective_base = api_base if api_base is not None else row.api_base
    return row.encrypted_api_key is None and not hosted_key_optional(row.provider, effective_base)


def _ensure_servable(row: HostedProvider, *, encrypted_api_key: str | None, api_base: str | None) -> None:
    has_key = encrypted_api_key is not None or row.encrypted_api_key is not None
    if api_base is not None and has_key and (problem := https_or_loopback_problem(api_base)) is not None:
        # A key travels to it, so it is held to what a configured provider's endpoint is.
        raise HostedProviderUnsafeApiBaseError(f"Region endpoint {problem}")
    if encrypted_api_key is not None:
        return
    if _borrows_key_elsewhere(row, api_base):
        # Otherwise the provider's key would reach an endpoint chosen without knowing the key, as an
        # update refuses.
        raise HostedProviderKeyRequiredError
    if _lacks_needed_key(row, api_base):
        raise HostedProviderApiKeyMissingError(row.provider)


def _holds_secret_extras(region: HostedProviderRegion) -> bool:
    """Extras no configured key can read are taken to hold one."""
    if region.encrypted_client_args is None:
        return False
    stored = client_args_of(region)
    return stored is None or stored_secrets_survive(stored, None, sent=False)


def ensure_regions_follow(row: HostedProvider, regions: Sequence[HostedProviderRegion], *, moved: bool) -> None:
    for region in regions:
        if moved and region.api_base is None and _holds_secret_extras(region):
            raise HostedProviderFollowingRegionClientArgsError(region.slug)
        if region.encrypted_api_key is not None:
            if moved and region.api_base is None:
                raise HostedProviderRegionKeyRequiredError(region.slug)
            continue
        if _borrows_key_elsewhere(row, region.api_base):
            raise HostedProviderRegionKeyRequiredError(region.slug)
        if _lacks_needed_key(row, region.api_base):
            raise HostedProviderApiKeyMissingError(row.provider)


def _region(regions: Sequence[HostedProviderRegion], provider: str, slug: str) -> HostedProviderRegion:
    for region in regions:
        if region.slug == slug:
            return region
    raise HostedProviderRegionNotFoundError(provider, slug)


class HostedProviderRegions:
    """Every change locks the provider's row first and reads regions after, so neither can switch
    off the last region the other left on.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        config: GatewayConfig,
        regions: HostedProviderRegionRepository,
        stored: Callable[[str], Awaitable[tuple[HostedProvider, HostedSource]]],
        lock: Callable[[HostedProvider], Awaitable[bool]],
        taken: Callable[[str], Awaitable[bool]],
        validate_api_base: Callable[[str | None], Awaitable[None]],
    ) -> None:
        self.uow = uow
        self.config = config
        self.regions = regions
        self.stored = stored
        self.lock = lock
        self.taken = taken
        self.validate_api_base = validate_api_base

    async def add(self, provider: str, request: HostedProviderRegionCreateRequest) -> str:
        slug = _slug(request.slug)
        api_base = normalize_api_base(request.api_base)
        await self.validate_api_base(api_base)
        encrypted_key = encrypt_key(request.api_key)
        encrypted_client_args = encrypt_client_args(request.client_args)

        async with self.uow:
            row, regions = await self._locked(provider)
            position = max((region.position for region in regions), default=-1) + 1
            new_slugs = [slug]
            if not regions:
                primary = _slug(request.primary_slug or _primary_slug(row))
                if primary == slug:
                    raise HostedProviderRegionAlreadyExistsError(row.name, slug)
                new_slugs.append(primary)
            for each in new_slugs:
                if await self.taken(region_instance(row.name, each)):
                    raise HostedProviderRegionAlreadyExistsError(row.name, each)
            _ensure_servable(row, encrypted_api_key=encrypted_key, api_base=api_base)
            if not regions:
                await self._insert(
                    row,
                    slug=new_slugs[1],
                    label=request.primary_label or row.data_location or "Primary",
                    position=0,
                    data_location=row.data_location,
                )
                position = 1
            await self._insert(
                row,
                slug=slug,
                label=request.label,
                position=position,
                enabled=request.enabled,
                # Copied, never inherited: a later change to the provider must not move where a
                # region says its data is kept.
                data_location=request.data_location
                if "data_location" in request.model_fields_set
                else row.data_location,
                encrypted_api_key=encrypted_key,
                api_key_last4=last4(request.api_key) if request.api_key is not None else None,
                api_base=api_base,
                encrypted_client_args=encrypted_client_args,
                supported_countries=request.supported_countries,
            )
            name = row.name
        await self._written(name)
        return name

    async def update(self, provider: str, slug: str, request: HostedProviderRegionUpdateRequest) -> str:
        fields = request.model_fields_set
        api_base = normalize_api_base(request.api_base)
        if "api_base" in fields:
            await self.validate_api_base(api_base)
        encrypted_key = encrypt_key(request.api_key) if request.api_key is not None else None

        async with self.uow:
            row, regions = await self._locked(provider)
            region = _region(regions, row.name, slug)
            if request.label is not None:
                region.label = request.label
            moved = False
            if "api_base" in fields:
                before = _region_origin(row, region)
                region.api_base = None if api_base is None else unmask_api_base(api_base, region.api_base)
                moved = before != _region_origin(row, region)
                if region.encrypted_api_key is not None and "api_key" not in fields and moved:
                    # Otherwise the region's own key would reach an endpoint chosen without knowing
                    # it.
                    raise HostedProviderKeyRequiredError
            if "api_key" in fields:
                region.encrypted_api_key = encrypted_key
                region.api_key_last4 = last4(request.api_key) if request.api_key is not None else None
            stored = client_args_of(region)
            sent_args = "client_args" in fields
            if sent_args and stored is None and carries_redaction(request.client_args):
                raise HostedProviderClientArgsUnreadableError
            if moved:
                if not sent_args and stored is None and region.encrypted_client_args is not None:
                    raise HostedProviderClientArgsUnreadableError
                if stored_secrets_survive(stored, request.client_args, sent=sent_args):
                    # As the region's key would, its extras would reach an endpoint they are not meant for.
                    raise HostedProviderRegionClientArgsRequiredError(region.slug)
            if sent_args:
                region.encrypted_client_args = encrypt_client_args(restore_redacted_values(request.client_args, stored))
            if "data_location" in fields:
                region.data_location = request.data_location
            if "supported_countries" in fields:
                region.supported_countries = request.supported_countries
            if request.enabled is not None:
                region.enabled = request.enabled
            if not any(each.enabled for each in regions):
                raise HostedProviderLastRegionError
            _ensure_servable(row, encrypted_api_key=region.encrypted_api_key, api_base=region.api_base)
            ordered = [other for other in regions if other is not region]
            ordered.insert(
                min(request.position, len(ordered)) if request.position is not None else regions.index(region),
                region,
            )
            for position, each in enumerate(ordered):
                each.position = position
            await self.regions.flush()
            name = row.name
        await self._written(name)
        return name

    async def remove(self, provider: str, slug: str) -> str:
        async with self.uow:
            row, regions = await self._locked(provider)
            region = _region(regions, row.name, slug)
            remaining = [other for other in regions if other is not region]
            if remaining and not any(other.enabled for other in remaining):
                raise HostedProviderLastRegionError
            await self.regions.delete_row(region)
            name = row.name
        await self._written(name)
        return name

    async def _locked(self, provider: str) -> tuple[HostedProvider, list[HostedProviderRegion]]:
        row, _ = await self.stored(provider)
        if not await self.lock(row):
            raise HostedProviderNotFoundError(provider)
        return row, await self.regions.list_for_provider(row.id, fresh=True)

    async def _insert(self, row: HostedProvider, **fields: object) -> None:
        # Read before the write: a refusal rolls back and expires ``row``, so naming it afterwards
        # would load from a dead session.
        name = row.name
        try:
            await self.regions.insert(hosted_provider_id=row.id, **fields)
        except HostedRegionConflict as conflict:
            raise HostedProviderRegionAlreadyExistsError(name, conflict.slug) from conflict

    async def _written(self, name: str) -> None:
        """The regions are committed by now, so a failed refresh is logged rather than raised: the
        periodic refresh catches up within its TTL.
        """
        get_model_cache().clear(name)
        try:
            await refresh_hosted_name_index(self.uow, self.config)
        except Exception:
            logger.warning(
                "Hosted provider name refresh after a region change failed; the next refresh will retry", exc_info=True
            )
