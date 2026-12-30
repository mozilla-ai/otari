"""Rates go to organization_model_pricing, never the tenancy-less model_pricing; origin ``seed``
rows may be refreshed, ``api`` rows never.
"""

import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from any_llm import LLMProvider
from fastapi import BackgroundTasks

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.provider_params import (
    TENANT_ENDPOINT_PROVIDERS,
    TENANT_UNSERVABLE_PROVIDERS,
    tenant_client_args,
    unshaped_client_args,
)
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.providers_exceptions import (
    OrgProviderKeyNotFoundError,
    OrgProviderLastModelError,
    OrgProviderModelAlreadyOfferedError,
    OrgProviderModelNameRequiredError,
    OrgProviderModelNotFoundError,
    OrgProviderModelUnpricedError,
)
from gateway.log_config import logger
from gateway.models.money import as_float, to_usd, to_usd_or_none
from gateway.models.pricing import SEED_ORIGIN, ModelPricing, OrganizationModelPricing, PriceSource, rates_of
from gateway.models.provider_keys import (
    OrgProviderKey,
    OrgProviderKeyModel,
)
from gateway.models.tenancy import User
from gateway.ports.growth_signal_port import GrowthAction, GrowthSignalPort
from gateway.repositories.providers import OfferedModelConflict, OrgProviderKeyModelRepository
from gateway.repositories.tenancy import OrgProviderKeyRepository
from gateway.schemas.providers import (
    OrgProviderAvailableModelsPublic,
    OrgProviderKeyCreateRequest,
    OrgProviderKeyModelPublic,
    OrgProviderKeyModelsPublic,
    OrgProviderKeyPublic,
    OrgProviderModelsRefreshPublic,
)
from gateway.services.catalog import (
    KeyOwner,
    MetadataOverride,
    ModelMetadataOverrideService,
    offered_model_types,
    record_served_models,
)
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.model_discovery_service import ProviderDiscovery, test_provider_credentials
from gateway.services.organization_pricing_service import EffectiveRate, OrganizationPricingService
from gateway.services.pricing import DeploymentPricingService
from gateway.services.pricing_service import normalize_effective_at
from gateway.services.providers._model_kinds import page_by_kind
from gateway.services.providers._owned_endpoint_network import (
    OwnedEndpointAddressError,
    check_owned_endpoint_api_base,
    owned_endpoint_http_client,
    owned_endpoint_sdk_client,
)
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_mapping,
    decrypt_secret,
)
from gateway.services.tenancy.org_provider_key_service import (
    OrgProviderKeyService,
    UnservableEndpointError,
    endpoint_auth_headers,
)
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.types.endpoint_auth import UnreadableEndpointAuthError
from gateway.types.model_type import ModelType, OfferedModelType
from gateway.types.price_unit import PriceUnit

# The spellings are ``models.pricing.PriceSource``, so the models panel and the Models page name the
# same rungs.
PRICE_SOURCE_DEFAULT: PriceSource = "defaults"
PRICE_SOURCE_DEPLOYMENT: PriceSource = "deployment"

_UNDECRYPTABLE = (
    "The stored key cannot be decrypted. Was OTARI_SECRET_KEY rotated? Re-enter the credential, then try again."
)

# Neither the endpoint nor a proxy says which credential it refused, so naming one would send the
# admin to rotate the wrong one.
_ENDPOINT_CREDENTIAL_REJECTED = (
    "The endpoint or its proxy rejected a credential. This key sends an API key and an endpoint credential, "
    "so check both."
)

# Dialing without the credential would ask a different question from every dispatch, so it is
# reported instead of a model list.
_ENDPOINT_CREDENTIAL_UNSERVABLE = (
    "The stored endpoint credential cannot be sent as it stands, so this key serves nothing. "
    "Replace it, or clear the base URL to remove it."
)

# The value is never dialed or echoed: the SDK would build another host from it, and it is exactly
# the text that would choose the host.
_CLIENT_ARGS_UNSERVABLE = (
    "A place name stored with this key is not shaped like a place, so this key serves nothing. "
    "Replace the key's client settings, then try again."
)


_CONNECTION_CHANGED = (
    "The key's address or credential changed while its models were being listed, so nothing was offered. Refresh it "
    "again."
)
_NO_CREDENTIAL_OF_ITS_OWN = (
    "This provider authenticates with the gateway's own Google Cloud credentials, never with a key, "
    "so an organization's key for it serves nothing. Ask the operator to add it as a hosted provider."
)


@dataclass(frozen=True)
class _DialCredential:
    api_key: str | None
    client_args: dict[str, Any] | None


class _ConnectionChanged(Exception):
    """The key moved to another address or credential after its models were listed."""


@dataclass(frozen=True)
class _Price:
    source: PriceSource
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
    cache_read_price_per_million: float | None = None
    cache_write_price_per_million: float | None = None
    pricing_id: uuid.UUID | None = None
    unit: PriceUnit = "token"


def _same_rates(stored: OrganizationModelPricing, default: ModelPricing) -> bool:
    """A price only the cost block carries (a search, a per-second video) must register as moved, so
    the comparison covers the whole block.
    """
    return DeploymentPricingService.rates_match(stored, default)


def _priced_by_deployment(rate: EffectiveRate | None) -> bool:
    return rate is not None and rate.source == PRICE_SOURCE_DEPLOYMENT


def _repriceable(rate: EffectiveRate | None) -> bool:
    """The deployment's list is not the organization's to reprice, and a rate an admin chose stops
    following the dataset once chosen.
    """
    if _priced_by_deployment(rate):
        return False
    if rate is not None and rate.row is not None:
        return rate.row.origin == SEED_ORIGIN
    return True


def _price_from(rate: EffectiveRate) -> _Price:
    """A seeded row reads as a community default to a viewer; only a rate somebody chose reads as
    the organization's own.
    """
    seeded = rate.row is not None and rate.row.origin == SEED_ORIGIN
    source = PRICE_SOURCE_DEFAULT if seeded else rate.source
    return _Price(
        source=source,
        input_price_per_million=float(rate.rates.input_price_per_million),
        output_price_per_million=float(rate.rates.output_price_per_million),
        cache_read_price_per_million=as_float(rate.rates.cache_read_price_per_million),
        cache_write_price_per_million=as_float(rate.rates.cache_write_price_per_million),
        pricing_id=rate.row.id if rate.row is not None else None,
        unit=rate.rates.unit or "token",
    )


def _seeded_row(
    organization_id: uuid.UUID, model_key: str, default: ModelPricing, effective_from: datetime
) -> OrganizationModelPricing:
    return OrganizationModelPricing(
        organization_id=organization_id,
        model_key=model_key,
        input_price_per_million=to_usd(float(default.input_price_per_million)),
        output_price_per_million=to_usd(float(default.output_price_per_million)),
        cache_read_price_per_million=to_usd_or_none(as_float(default.cache_read_price_per_million)),
        cache_write_price_per_million=to_usd_or_none(as_float(default.cache_write_price_per_million)),
        pricing_tiers=list(default.pricing_tiers or []),
        unit=default.unit or "token",
        rates=rates_of(default),
        origin=SEED_ORIGIN,
        effective_from=effective_from,
        effective_to=None,
    )


def _apply_default(row: OrganizationModelPricing, default: ModelPricing) -> None:
    """In place rather than appending a period: two open-ended periods for one model overlap, which
    the organization pricing surface refuses.
    """
    row.input_price_per_million = to_usd(float(default.input_price_per_million))
    row.output_price_per_million = to_usd(float(default.output_price_per_million))
    row.cache_read_price_per_million = to_usd_or_none(as_float(default.cache_read_price_per_million))
    row.cache_write_price_per_million = to_usd_or_none(as_float(default.cache_write_price_per_million))
    row.pricing_tiers = list(default.pricing_tiers or [])
    row.unit = default.unit or "token"
    row.rates = rates_of(default)


async def _endpoint_refusal(provider: str, api_base: str) -> str | None:
    if provider not in TENANT_ENDPOINT_PROVIDERS:
        return f"A {provider} key cannot take a custom api_base"
    try:
        await check_owned_endpoint_api_base(api_base)
    except OwnedEndpointAddressError as exc:
        return str(exc)
    return None


def _kinds(key: OrgProviderKey, models: Sequence[str]) -> dict[str, ModelType | None]:
    return offered_model_types(cached_models_dev_catalog(), key.provider, models)


def _model_public(
    row: OrgProviderKeyModel, price: _Price | None, model_type: ModelType | None
) -> OrgProviderKeyModelPublic:
    return OrgProviderKeyModelPublic(
        id=row.id,
        org_provider_key_id=row.org_provider_key_id,
        model=row.model,
        type=model_type,
        input_price_per_million=price.input_price_per_million if price else None,
        output_price_per_million=price.output_price_per_million if price else None,
        cache_read_price_per_million=price.cache_read_price_per_million if price else None,
        cache_write_price_per_million=price.cache_write_price_per_million if price else None,
        price_source=price.source if price else None,
        pricing_id=price.pricing_id if price else None,
        unit=price.unit if price else "token",
        enabled=row.enabled,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class OrgProviderModelService:
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        config: GatewayConfig,
        organizations: OrganizationService,
        provider_keys: OrgProviderKeyService,
        org_pricing: OrganizationPricingService,
        models: OrgProviderKeyModelRepository,
        keys: OrgProviderKeyRepository,
        metadata_overrides: ModelMetadataOverrideService,
        refresh_overlay: Callable[[], Awaitable[None]],
    ) -> None:
        self.uow = uow
        self.config = config
        self.organizations = organizations
        self.provider_keys = provider_keys
        self.org_pricing = org_pricing
        self.models = models
        self.keys = keys
        self.metadata_overrides = metadata_overrides
        self.refresh_overlay = refresh_overlay

    @property
    def _pricing_required(self) -> bool:
        """Read at call time: a runtime settings override mutates the config held here, and the
        switch must agree with the dispatch gate.
        """
        return self.config.require_pricing

    async def _key_for_user(self, user: User, key_id: uuid.UUID) -> OrgProviderKey:
        """Owners and admins on reads as well as writes, since a row names the provider and models
        the organization buys.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)
        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            # Scoped rather than checked afterward, so another organization's id is
            # indistinguishable from one that does not exist.
            raise OrgProviderKeyNotFoundError(key_id)
        return key

    async def _lock_key_or_raise(self, key_id: uuid.UUID) -> None:
        """A key can be deleted between the read that authorized the caller and the lock."""
        if not await self.keys.lock(key_id):
            raise OrgProviderKeyNotFoundError(key_id)

    async def _organization_serving(self, user: User, selector: str) -> uuid.UUID:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)
        prefix = selector.partition(":")[0]
        if not await self.keys.any_under_prefix(organization.id, prefix, live=True):
            raise OrgProviderKeyNotFoundError(prefix)
        return organization.id

    async def list_models(
        self,
        *,
        user: User,
        key_id: uuid.UUID,
        skip: int = 0,
        limit: int = 500,
        model_type: OfferedModelType | None = None,
        search: str | None = None,
        enabled: bool | None = None,
    ) -> OrgProviderKeyModelsPublic:
        """Every row is read because the kind is not stored and each kind's count covers the whole
        key.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id)
            rows = await self.models.list_all_for_key(key_id)
            kinds = _kinds(key, [row.model for row in rows])
            page = page_by_kind(
                rows, kinds, "model", model_type=model_type, skip=skip, limit=limit, search=search, enabled=enabled
            )
            prices = await self._current_prices(key, page.rows)
        return OrgProviderKeyModelsPublic(
            data=[_model_public(row, prices.get(row.model), kinds.get(row.model)) for row in page.rows],
            count=page.count,
            type_counts=page.type_counts,
        )

    async def available_models(self, *, user: User, key_id: uuid.UUID) -> OrgProviderAvailableModelsPublic:
        """Failure is reported in the body rather than raised, because "the upstream would not say"
        is an answer the form has to render.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id)
            provider = key.provider
            if provider in TENANT_UNSERVABLE_PROVIDERS:
                return OrgProviderAvailableModelsPublic(provider=provider, models=[], error=_NO_CREDENTIAL_OF_ITS_OWN)
            credential = self._credential(key)
        if credential is None:
            return OrgProviderAvailableModelsPublic(provider=provider, models=[], error=_UNDECRYPTABLE)
        discovery = await self._dial(key, credential, timeout=self.config.model_discovery_timeout_seconds)
        return OrgProviderAvailableModelsPublic(
            provider=provider,
            models=sorted(model.id for model in discovery.models),
            error=discovery.error,
            discovery_unsupported=discovery.discovery_unsupported,
        )

    async def add_model(self, *, user: User, key_id: uuid.UUID, model: str) -> OrgProviderKeyModelPublic:
        """Takes no rate: organization rates are written through /organizations/me/pricing, so two
        prices could not disagree.
        """
        name = model.strip()
        if not name:
            raise OrgProviderModelNameRequiredError

        async with self.uow:
            key = await self._key_for_user(user, key_id)
            if await self.models.get_by_model(key_id, name) is not None:
                raise OrgProviderModelAlreadyOfferedError(key.provider, name)
            provider = key.provider
            prefix = key.selector_prefix
            organization_id = key.organization_id

        defaults = await self._defaults_for(prefix, [name])

        async with self.uow:
            key = await self._key_for_user(user, key_id)
            # Locked here too, so an add and a refresh of the same model queue instead of each
            # holding a row the other waits on.
            await self._lock_key_or_raise(key_id)
            if await self.models.get_by_model(key_id, name) is not None:
                raise OrgProviderModelAlreadyOfferedError(provider, name)
            try:
                [row] = await self._offer(
                    key_id=key_id,
                    organization_id=organization_id,
                    prefix=prefix,
                    models=[name],
                    defaults=defaults,
                )
            except OfferedModelConflict as conflict:
                # The pre-check races the insert and the unique index decides; without this the
                # loser of the race leaves with a 500 rather than a 409.
                raise OrgProviderModelAlreadyOfferedError(provider, conflict.model) from conflict
            prices = await self._current_prices(key, [row])
            public = _model_public(row, prices.get(row.model), _kinds(key, [row.model]).get(row.model))
        await self.refresh_overlay()
        return public

    async def set_model_enabled(
        self, *, user: User, key_id: uuid.UUID, model_id: uuid.UUID, enabled: bool
    ) -> OrgProviderKeyModelPublic:
        """Switching on an unpriced model is refused while require_pricing is on; switching off is
        never refused.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id)
            row = await self.models.get_in_key(model_id, key_id)
            if row is None:
                raise OrgProviderModelNotFoundError(model_id)
            if enabled and not row.enabled and self._pricing_required:
                priced = await self._current_prices(key, [row])
                if row.model not in priced:
                    raise OrgProviderModelUnpricedError(row.model)
            row.enabled = enabled
            await self.models.save(row)
            prices = await self._current_prices(key, [row])
            public = _model_public(row, prices.get(row.model), _kinds(key, [row.model]).get(row.model))
        await self.refresh_overlay()
        return public

    async def set_metadata_override(self, *, user: User, selector: str, override: MetadataOverride) -> MetadataOverride:
        organization_id = await self._organization_serving(user, selector)
        return await self.metadata_overrides.set(selector, override, organization_id)

    async def delete_key(self, *, user: User, key_id: uuid.UUID) -> None:
        """The details go with the organization's last key under the prefix; an archived key keeps
        them, so restoring it brings them back.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id)
            prefix, organization_id = key.selector_prefix, key.organization_id
            last = not await self.keys.any_under_prefix(organization_id, prefix, excluding=key.id)
            if last:
                await self.metadata_overrides.clear_provider(prefix, organization_id)
            # Its commit, on this same session, also settles the rows cleared above.
            await self.provider_keys.delete_key_for_user(user=user, key_id=key_id)
        if last:
            self.metadata_overrides.forget_provider(prefix, organization_id)

    async def clear_metadata_override(self, *, user: User, selector: str) -> None:
        organization_id = await self._organization_serving(user, selector)
        await self.metadata_overrides.clear(selector, organization_id)

    async def remove_model(self, *, user: User, key_id: uuid.UUID, model_id: uuid.UUID) -> None:
        """The last model is refused: absent rows mean unnarrowed, so emptying the list would
        quietly widen the key to everything its provider serves.
        """
        async with self.uow:
            await self._key_for_user(user, key_id)
            # Two removals that count past each other would leave no row, which is unnarrowed.
            await self._lock_key_or_raise(key_id)
            row = await self.models.get_in_key(model_id, key_id)
            if row is None:
                raise OrgProviderModelNotFoundError(model_id)
            if len(await self.models.names_for_key(key_id)) == 1:
                raise OrgProviderLastModelError
            await self.models.delete_row(row)
        await self.refresh_overlay()

    async def add_provider_key(
        self,
        *,
        user: User,
        request: OrgProviderKeyCreateRequest,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> OrgProviderKeyPublic:
        """The create commits first, so the offer may not fail the call: a retry would collide with
        the key already made.
        """
        key = await self.provider_keys.create_key_for_user(user=user, request=request)
        # A refresh that rolls back expires the user, and reading it afterwards fails.
        user_id, email = user.id, user.email
        try:
            await self.refresh_models(user=user, key_id=key.id)
        except DATABASE_ERRORS:
            # The database is the only thing here that can fail the caller after the key is durable;
            # other errors are bugs worth surfacing.
            logger.exception("Offering the discovered models failed for new provider key %s", key.id)
        # Last, so nothing an adapter does can stand between the durable key and its models.
        if growth is not None and background_tasks is not None:
            await growth.record_action(
                background_tasks=background_tasks,
                action=GrowthAction.PROVIDER_KEY_ADDED,
                user_id=user_id,
                email=email,
                organization_id=key.organization_id,
                details={"provider": key.provider},
            )
        return key

    async def refresh_models(self, *, user: User, key_id: uuid.UUID) -> OrgProviderModelsRefreshPublic:
        """Additive only: delisting is the serving switch's decision, and an upstream hiccup must
        not empty a catalog.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id)
            offered = await self.models.names_for_key(key_id)
            if key.provider in TENANT_UNSERVABLE_PROVIDERS:
                return OrgProviderModelsRefreshPublic(
                    added=[], repriced=[], count=len(offered), error=_NO_CREDENTIAL_OF_ITS_OWN
                )
            credential = self._credential(key)
            dialed = self._connection(key)

        if credential is None:
            return OrgProviderModelsRefreshPublic(added=[], repriced=[], count=len(offered), error=_UNDECRYPTABLE)

        discovery = await self._dial(key, credential, timeout=self.config.model_discovery_timeout_seconds)
        if discovery.error is not None or discovery.discovery_unsupported:
            return OrgProviderModelsRefreshPublic(
                added=[],
                repriced=[],
                count=len(offered),
                error=discovery.error,
                discovery_unsupported=discovery.discovery_unsupported,
            )

        added = sorted({model.id for model in discovery.models} - offered)
        try:
            repriced, added, count = await self._reprice(user=user, key_id=key_id, added=added, dialed=dialed)
        except _ConnectionChanged:
            return OrgProviderModelsRefreshPublic(added=[], repriced=[], count=len(offered), error=_CONNECTION_CHANGED)
        return OrgProviderModelsRefreshPublic(added=added, repriced=repriced, count=count)

    async def refresh_pricing(self, *, user: User, key_id: uuid.UUID) -> OrgProviderModelsRefreshPublic:
        """Separate from Refresh models because re-reading community rates is cheap and asking a
        provider for its catalog is not.
        """
        async with self.uow:
            await self._key_for_user(user, key_id)
        repriced, _, count = await self._reprice(user=user, key_id=key_id, added=[])
        return OrgProviderModelsRefreshPublic(added=[], repriced=repriced, count=count)

    async def _reprice(
        self, *, user: User, key_id: uuid.UUID, added: Sequence[str], dialed: tuple[object, ...] | None = None
    ) -> tuple[list[str], list[str], int]:
        """The community lookup is synchronous and walks its dataset per model, so it runs off the
        loop and outside any transaction. Answers the models repriced, the ones it offered, and how
        many the key offers once it is done.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id)
            prefix = key.selector_prefix
            organization_id = key.organization_id
            offered_rows = list(await self.models.list_all_for_key(key_id))
            now = normalize_effective_at(None)
            keys_by_model = {row.model: f"{prefix}:{row.model}" for row in offered_rows}
            priced = await self.org_pricing.rates_in_effect(organization_id, keys_by_model.values(), now)

        # A pass may move a rate it seeded and a model no table prices; never the deployment's own
        # list or a rate an admin chose.
        candidates = [row.model for row in offered_rows if _repriceable(priced.get(keys_by_model[row.model]))]
        # Every added model, since one offered by now may be removed again before the lock below.
        defaults = await self._defaults_for(prefix, list(dict.fromkeys([*candidates, *added])))

        async with self.uow:
            # Locked and re-read, so a second refresh sees what this one offers.
            key = await self._key_for_user(user, key_id)
            if not await self.keys.lock_and_reload(key):
                raise OrgProviderKeyNotFoundError(key_id)
            if dialed is not None and self._connection(key) != dialed:
                raise _ConnectionChanged
            now = normalize_effective_at(None)
            offered_rows = list(await self.models.list_all_for_key(key_id))
            offered = {row.model for row in offered_rows}
            keys_by_model = {row.model: f"{prefix}:{row.model}" for row in offered_rows}
            priced = await self.org_pricing.rates_in_effect(organization_id, keys_by_model.values(), now, lock=True)
            allowed = await self._seedable(organization_id, prefix, candidates)

            repriced: list[str] = []
            fresh: list[OrganizationModelPricing] = []
            fresh_models = [model for model in added if model not in offered]
            for row in offered_rows:
                model_key = keys_by_model[row.model]
                default = defaults.get(row.model)
                rate = priced.get(model_key)
                existing = rate.row if rate is not None else None
                if existing is not None:
                    if existing.origin != SEED_ORIGIN or default is None or _same_rates(existing, default):
                        continue
                    _apply_default(existing, default)
                    repriced.append(row.model)
                    continue
                if default is None or _priced_by_deployment(rate) or row.model not in allowed:
                    continue
                fresh.append(_seeded_row(organization_id, model_key, default, now))
                if not row.enabled and self._pricing_required:
                    # While pricing is required, an unpriced model is off only because nothing
                    # priced it; one an admin switched off stays off.
                    row.enabled = True
                    await self.models.save(row)
                repriced.append(row.model)
            await self.org_pricing.stage_seeded_rates(fresh)

            if fresh_models:
                offered_rows.extend(
                    await self._offer(
                        key_id=key_id,
                        organization_id=organization_id,
                        prefix=prefix,
                        models=fresh_models,
                        defaults=defaults,
                    )
                )
        await self.refresh_overlay()
        return sorted(repriced), fresh_models, len(offered_rows)

    async def _offer(
        self,
        *,
        key_id: uuid.UUID,
        organization_id: uuid.UUID,
        prefix: str,
        models: Sequence[str],
        defaults: dict[str, ModelPricing],
    ) -> Sequence[OrgProviderKeyModel]:
        if not models:
            return []
        now = normalize_effective_at(None)
        keys_by_model = {model: f"{prefix}:{model}" for model in models}
        priced = await self.org_pricing.rates_in_effect(organization_id, keys_by_model.values(), now)
        priced_by_a_table = {k for k, rate in priced.items() if rate.source != "defaults"}
        allowed = await self._seedable(organization_id, prefix, models)

        seeded: dict[str, OrganizationModelPricing] = {}
        for model, model_key in keys_by_model.items():
            if model_key in priced_by_a_table or model not in allowed:
                continue
            default = defaults.get(model)
            if default is None:
                continue
            seeded[model] = _seeded_row(organization_id, model_key, default, now)
        await self.org_pricing.stage_seeded_rates(list(seeded.values()))

        # With require_pricing off, unpriced traffic is what the operator asked for, so the model is
        # offered switched on.
        serve_unpriced = not self._pricing_required
        rows = [
            OrgProviderKeyModel(
                organization_id=organization_id,
                org_provider_key_id=key_id,
                model=model,
                enabled=serve_unpriced or keys_by_model[model] in priced_by_a_table or model in seeded,
            )
            for model in models
        ]
        return await self.models.create_many(rows)

    async def _seedable(self, organization_id: uuid.UUID, prefix: str, models: Sequence[str]) -> set[str]:
        """A model the deployment supplies the credential for is priced by the deployment's list,
        and the organization surface refuses an override for one.
        """
        if not models:
            return set()
        keys_by_model = {model: f"{prefix}:{model}" for model in models}
        supplied = await self.org_pricing.deployment_supplied_keys(organization_id, keys_by_model.values())
        return {model for model, model_key in keys_by_model.items() if model_key not in supplied}

    async def _current_prices(self, key: OrgProviderKey, rows: Sequence[OrgProviderKeyModel]) -> dict[str, _Price]:
        """The ladder's order belongs to OrganizationPricingService.rates_in_effect, which
        settlement walks.
        """
        if not rows:
            return {}
        now = normalize_effective_at(None)
        keys_by_model = {row.model: f"{key.selector_prefix}:{row.model}" for row in rows}
        effective = await self.org_pricing.rates_in_effect(key.organization_id, keys_by_model.values(), now)
        return {
            model: _price_from(rate)
            for model, model_key in keys_by_model.items()
            if (rate := effective.get(model_key)) is not None
        }

    async def _defaults_for(self, prefix: str, models: Sequence[str]) -> dict[str, ModelPricing]:
        """Asked under the key's selector prefix, as settlement asks: a key with its own endpoint is
        not priced at the list of its protocol's provider.
        """
        wanted = sorted(set(models))
        if not wanted:
            return {}
        by_key = await self.org_pricing.community_defaults(
            [f"{prefix}:{model}" for model in wanted], datetime.now(tz=UTC)
        )
        return {model: rate for model in wanted if (rate := by_key.get(f"{prefix}:{model}")) is not None}

    @staticmethod
    def _credential(key: OrgProviderKey) -> _DialCredential | None:
        """The API key and client extras are sealed with the same box, so a key that reads neither
        is reported the same way.
        """
        try:
            return _DialCredential(
                api_key=None if key.encrypted_api_key is None else decrypt_secret(key.encrypted_api_key),
                client_args=decrypt_mapping(key.encrypted_client_args),
            )
        except (SecretBoxUnavailableError, SecretDecryptionError):
            return None

    def _connection(self, key: OrgProviderKey) -> tuple[object, ...]:
        return (
            key.api_base,
            self._credential(key),
            key.endpoint_auth_method,
            key.endpoint_auth_header_name,
            key.encrypted_endpoint_auth_secret,
        )

    @staticmethod
    def _carries_endpoint_auth(key: OrgProviderKey) -> bool:
        """A credential this build cannot read sends no header, so an address that refuses the
        request is still refusing the endpoint credential.
        """
        try:
            return key.endpoint_auth is not None
        except UnreadableEndpointAuthError:
            return True

    @classmethod
    def _named_refusal(cls, discovery: ProviderDiscovery, key: OrgProviderKey) -> ProviderDiscovery:
        """A key with an endpoint credential sends two, and a refusal of either arrives the same
        way, so it is no verdict on the API key alone.
        """
        if discovery.credentials_rejected and cls._carries_endpoint_auth(key):
            return replace(discovery, error=_ENDPOINT_CREDENTIAL_REJECTED)
        return discovery

    async def _dial(self, key: OrgProviderKey, credential: _DialCredential, *, timeout: float) -> ProviderDiscovery:
        """Kept under the key and its organization: another organization can list a different server
        under the same prefix.
        """
        if key.provider in TENANT_UNSERVABLE_PROVIDERS:
            return ProviderDiscovery(provider=key.provider, models=[], error=_NO_CREDENTIAL_OF_ITS_OWN)
        api_key = credential.api_key
        client_args: dict[str, object] = tenant_client_args(key.provider, credential.client_args)
        if unshaped_client_args(key.provider, client_args):
            return ProviderDiscovery(provider=key.provider, models=[], error=_CLIENT_ARGS_UNSERVABLE)
        engine_client = None
        try:
            endpoint_headers = endpoint_auth_headers(key)
        except (SecretBoxUnavailableError, SecretDecryptionError):
            return ProviderDiscovery(provider=key.provider, models=[], error=_UNDECRYPTABLE)
        except (UnreadableEndpointAuthError, UnservableEndpointError):
            return ProviderDiscovery(provider=key.provider, models=[], error=_ENDPOINT_CREDENTIAL_UNSERVABLE)
        if key.api_base:
            # The organization chose this address, so it is held to public addresses and dialed
            # through the pinned client, as dispatch is.
            refusal = await _endpoint_refusal(key.provider, key.api_base)
            if refusal is not None:
                return ProviderDiscovery(provider=key.provider, models=[], error=refusal)
            client_args["http_client"] = owned_endpoint_sdk_client(LLMProvider(key.provider))
            engine_client = owned_endpoint_http_client()
            if endpoint_headers:
                client_args["default_headers"] = endpoint_headers
        discovery = self._named_refusal(
            await test_provider_credentials(
                key.provider,
                api_key=api_key if isinstance(api_key, str) else None,
                api_base=key.api_base,
                client_args=client_args or None,
                # An organization's key never borrows the deployment's own credentials.
                declared=False,
                timeout=timeout,
                engine_client=engine_client,
                # What this call puts on the wire, so an upstream echoing its own refusal cannot
                # send a credential back in the error text.
                sent_values=[api_key if isinstance(api_key, str) else None, *endpoint_headers.values()],
            ),
            key,
        )
        if discovery.error is None:
            await record_served_models(
                key.selector_prefix,
                discovery.models,
                discovery.engine_settings,
                owner=KeyOwner(organization_id=key.organization_id, key_id=key.id),
                uow=self.uow,
            )
        return discovery
