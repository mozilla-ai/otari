"""The models an organization offers on its own provider keys.

An organization's BYO provider key reaches every model its provider serves and
lists none of them, because catalog discovery dials ``config.providers``
instances only. This service is the other half: it asks the provider what the
stored credential reaches, records each model as offered, seeds a rate from the
community dataset so the model can actually be served, and carries the switch
that decides whether it is.

Three rules are worth stating once, because each is load-bearing and none is
obvious from a signature.

**A rate is written to ``organization_model_pricing``, never to
``model_pricing``.** The deployment price list carries no tenancy column, so one
row there prices the model for every organization on the deployment; a rate this
surface seeds belongs to the one organization whose credential pays for it. The
organization table is also the rung
``services.pricing_service.find_model_pricing`` already consults first for a
request whose organization is known, so a rate seeded here is the rate those
requests settle at, with no second store to drift.

**``origin`` is what tells a seeded rate from a chosen one.** A row this service
wrote carries ``"seed"`` and a later refresh may move it to the day's default; a
row an admin edited through ``/organizations/me/pricing`` carries ``"api"`` and
a refresh leaves it alone forever. That is the whole provenance mechanism, and
it is why no timestamp column mirrors it.

**Disabled until priced.** While ``require_pricing`` is on, a model no rate could
be found for is recorded and not served, so a model the pricing data has not
caught up with cannot be billed at nothing. With it off, the deployment serves
unpriced traffic by choice, and such a model is offered switched on. The switch
is also how a model is withdrawn: rows are disabled rather than deleted, so the
model, its rate and its history stay where an admin can turn it back on.

No transaction is open across an upstream dial or across the thread hop that
resolves community defaults, both of which can take the whole discovery timeout.
"""

import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import httpx
import httpx2
from any_llm import LLMProvider
from fastapi import BackgroundTasks

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.provider_params import (
    TENANT_ENDPOINT_HTTPX2_PROVIDERS,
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

# What a client is told about where a rate came from. The spellings are
# ``models.pricing.PriceSource``, so the models panel and the Models page name
# the same rungs to the same reader.
PRICE_SOURCE_DEFAULT: PriceSource = "defaults"
PRICE_SOURCE_DEPLOYMENT: PriceSource = "deployment"

# The message an operator needs when a stored credential will not decrypt. The
# row is intact; the configured OTARI_SECRET_KEY just cannot read it any more.
_UNDECRYPTABLE = (
    "The stored key cannot be decrypted. Was OTARI_SECRET_KEY rotated? Re-enter the credential, then try again."
)

# What an admin needs when an address refuses a key that carries two
# credentials. Neither the endpoint nor a proxy in front of it says which one it
# refused, so naming one would send the admin to rotate the wrong credential.
_ENDPOINT_CREDENTIAL_REJECTED = (
    "The endpoint or its proxy rejected a credential. This key sends an API key and an endpoint credential, "
    "so check both."
)

# What an admin needs when a stored endpoint credential cannot be sent as it
# stands. Dialing without it would ask the address a different question from the
# one every dispatch asks, so the credential is reported instead of a model list.
_ENDPOINT_CREDENTIAL_UNSERVABLE = (
    "The stored endpoint credential cannot be sent as it stands, so this key serves nothing. "
    "Replace it, or clear the base URL to remove it."
)

# What an admin needs when a place name stored with a key, or with a key's
# endpoint credential, is not shaped like a place. The SDK would build another
# host from it, so the value is never dialed. It is not echoed: it is exactly
# the text that would have chosen the host.
_CLIENT_ARGS_UNSERVABLE = (
    "A place name stored with this key is not shaped like a place, so this key serves nothing. "
    "Replace the key's client settings, then try again."
)


# What an admin needs when the provider's SDK authenticates only as the
# deployment, so no key of the organization's can call it.
_NO_CREDENTIAL_OF_ITS_OWN = (
    "This provider authenticates with the gateway's own Google Cloud credentials, never with a key, "
    "so an organization's key for it serves nothing. Ask the operator to add it as a hosted provider."
)


@dataclass(frozen=True)
class _DialCredential:
    """What a key dials its provider with, decrypted."""

    api_key: str | None
    client_args: dict[str, Any] | None


@dataclass(frozen=True)
class _Price:
    """What one offered model currently costs, and which rung said so."""

    source: PriceSource
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
    cache_read_price_per_million: float | None = None
    cache_write_price_per_million: float | None = None
    pricing_id: uuid.UUID | None = None
    unit: PriceUnit = "token"


def _same_rates(stored: OrganizationModelPricing, default: ModelPricing) -> bool:
    """Whether a stored rate still says what today's community default says, per the same unit and cost block.

    The comparison is the deployment price list's own: the same number per
    image and per token are two prices, and a price only the block carries
    (a search, a per-second video) is a price a refresh must see move.
    """
    return DeploymentPricingService.rates_match(stored, default)


def _priced_by_deployment(rate: EffectiveRate | None) -> bool:
    """Whether the deployment's own price list answers, which nothing here may reprice."""
    return rate is not None and rate.source == PRICE_SOURCE_DEPLOYMENT


def _repriceable(rate: EffectiveRate | None) -> bool:
    """Whether a refresh may move what this key currently pays.

    Two rungs are off limits. The deployment's list is not the organization's to
    re-price, and a rate an admin chose stops following the dataset the moment
    they choose it. What is left is a rate this surface seeded, and a model no
    table prices yet, whose rate a refresh is precisely the button for.
    """
    if _priced_by_deployment(rate):
        return False
    if rate is not None and rate.row is not None:
        return rate.row.origin == SEED_ORIGIN
    return True


def _price_from(rate: EffectiveRate) -> _Price:
    """Name one rung for a reader.

    The organization rung splits in two here and nowhere else: a row this
    surface seeded is still a community default to the person looking at it,
    and only a rate somebody chose reads as the organization's own.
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
    """An organization rate row carrying a community default, open ended."""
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
    """Move a seeded row onto today's community default, in place.

    In place rather than by appending a period: two open-ended periods for one
    model overlap, which the organization pricing surface refuses outright. A
    settled cost lives on its usage row, so nothing already billed moves.
    """
    row.input_price_per_million = to_usd(float(default.input_price_per_million))
    row.output_price_per_million = to_usd(float(default.output_price_per_million))
    row.cache_read_price_per_million = to_usd_or_none(as_float(default.cache_read_price_per_million))
    row.cache_write_price_per_million = to_usd_or_none(as_float(default.cache_write_price_per_million))
    row.pricing_tiers = list(default.pricing_tiers or [])
    row.unit = default.unit or "token"
    row.rates = rates_of(default)


async def _endpoint_refusal(provider: str, api_base: str) -> str | None:
    """Why an organization key's ``api_base`` may not be dialed, or ``None`` when it may."""
    if provider not in TENANT_ENDPOINT_PROVIDERS:
        return f"A {provider} key cannot take a custom api_base"
    try:
        await check_owned_endpoint_api_base(api_base)
    except OwnedEndpointAddressError as exc:
        return str(exc)
    return None


def _kinds(key: OrgProviderKey, models: Sequence[str]) -> dict[str, ModelType | None]:
    """What kind each model on ``key`` is, by models.dev."""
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
    """Offer, price and withhold the models an organization's provider keys reach."""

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
        """Bind the unit of work and the collaborators this service composes.

        The discovery timeout comes from the config held here rather than from
        each call, because it is a property of the deployment and not of the
        request.

        Only this domain's own repository is injected. Rates are read and
        written through ``org_pricing``, which owns the order of the ladder and
        the rules about which rates may exist at all.

        ``refresh_overlay`` reloads the dispatch-path credential and allow-list
        cache. Injected as a callable because that function takes the session,
        which a service may not name.
        """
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
        """Whether an unpriced model must stay unserved.

        Read at call time rather than bound in the constructor: a runtime
        settings override mutates the config this service holds, and the switch
        has to agree with the dispatch gate that reads the same field.
        """
        return self.config.require_pricing

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    async def _key_for_user(
        self, user: User, key_id: uuid.UUID, organization_id: uuid.UUID | None = None
    ) -> OrgProviderKey:
        """The caller's organization's key, or ``organization_id``'s, having checked they may administer it.

        Owners and admins on reads as well as writes, the same one-audience rule
        ``OrgProviderKeyService.list_keys_for_user`` follows: a row names the
        provider and the models the organization buys through it.

        Raises:
            OrgProviderKeyNotFoundError: no such key in the caller's organization.
        """
        organization = await self.organizations.require_organization_management_access(
            user=user, organization_id=organization_id
        )
        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            # Scoped rather than checked afterward, so another organization's id
            # is indistinguishable from one that does not exist.
            raise OrgProviderKeyNotFoundError(key_id)
        return key

    async def _organization_serving(self, user: User, selector: str) -> uuid.UUID:
        """The caller's organization, having checked they may administer it and it holds a live key under ``selector``.

        Raises:
            OrgProviderKeyNotFoundError: the organization holds no live key under the selector's prefix.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)
        prefix = selector.partition(":")[0]
        if not await self.keys.any_under_prefix(organization.id, prefix, live=True):
            raise OrgProviderKeyNotFoundError(prefix)
        return organization.id

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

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
        """One page of a key's offered models, of one kind or of every kind, each priced as it currently serves.

        ``search`` keeps the models whose name contains it, case-insensitively, and ``enabled`` the models
        served (true) or withheld (false); both narrow the counts too.

        Every row is read, because the kind is not stored and each kind's count covers the whole key.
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
        """What the provider says it serves on this key's stored credential.

        The credential never leaves the process: it goes into an any-llm client
        here, exactly as the runtime path uses it, and only model names come
        back. Failure is reported in the body rather than raised, because "the
        upstream would not say" is an answer the form has to render.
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

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    async def add_model(self, *, user: User, key_id: uuid.UUID, model: str) -> OrgProviderKeyModelPublic:
        """Offer one model by name, for a backend whose models cannot be listed.

        Takes no rate: an organization's rates are written through
        ``/organizations/me/pricing``, so a price set here and a price set there
        could not disagree. The offer seeds the community default like any other,
        and a model nothing prices lands disabled while ``require_pricing`` is on.

        Raises:
            OrgProviderKeyNotFoundError: no such key in the caller's organization.
            OrgProviderModelNameRequiredError: the name is blank once trimmed.
            OrgProviderModelAlreadyOfferedError: the model is already offered here.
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
                # The pre-check above races the insert, and the unique index is
                # what actually decides, the same way every other create in this
                # slice resolves it. Without this the loser of that race leaves
                # with a 500 rather than the 409 it is.
                raise OrgProviderModelAlreadyOfferedError(provider, conflict.model) from conflict
            prices = await self._current_prices(key, [row])
            public = _model_public(row, prices.get(row.model), _kinds(key, [row.model]).get(row.model))
        await self.refresh_overlay()
        return public

    async def set_model_enabled(
        self, *, user: User, key_id: uuid.UUID, model_id: uuid.UUID, enabled: bool
    ) -> OrgProviderKeyModelPublic:
        """Turn one offered model's serving switch on or off.

        Switching one on is refused where nothing prices it, while
        ``require_pricing`` is on. The offer path already records such a model
        unserved so it cannot be billed at nothing, and without the same check
        here the switch would be a way straight past that rule: the model would
        reach the catalog, and the dispatch gate, with no rate behind it. With
        ``require_pricing`` off the operator has chosen to serve unpriced
        traffic, and the dispatch gate lets it through, so the switch does too.
        Switching one *off* is never refused, so a row that reached that state
        some other way can still be withdrawn.

        Raises:
            OrgProviderKeyNotFoundError: no such key in the caller's organization.
            OrgProviderModelNotFoundError: no such model on that key.
            OrgProviderModelUnpricedError: serving was asked for an unpriced model
                and ``require_pricing`` is on.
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
        """Replace the organization's own override of a model one of its keys serves.

        Raises:
            OrgProviderKeyNotFoundError: the organization holds no live key under the selector's prefix.
            ValueError: ``selector`` is not in ``provider:model`` form.
        """
        organization_id = await self._organization_serving(user, selector)
        return await self.metadata_overrides.set(selector, override, organization_id)

    async def delete_key(self, *, user: User, key_id: uuid.UUID) -> None:
        """Permanently delete an archived key, in one step with the model details its prefix loses.

        The details go with the organization's last key under the prefix. An archived
        key keeps them, so restoring it brings them back.

        Raises:
            OrgProviderKeyNotFoundError: no such key in the caller's organization.
            OrgProviderKeyNotArchivedError: the key is still live.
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
        """Drop the organization's own override of a model, leaving the server and models.dev to describe it.

        Raises:
            OrgProviderKeyNotFoundError: the organization holds no live key under the selector's prefix.
            ValueError: ``selector`` is not in ``provider:model`` form.
        """
        organization_id = await self._organization_serving(user, selector)
        await self.metadata_overrides.clear(selector, organization_id)

    async def remove_model(self, *, user: User, key_id: uuid.UUID, model_id: uuid.UUID) -> None:
        """Stop offering one model. Its rate and its history stay.

        Deliberately: usage has already settled against those rows, and a model
        offered again should find its rate where it was left rather than
        reverting to a default unannounced.

        The last one is refused, because removing it would *widen* the key.
        Absent rows mean unnarrowed, which is what a key nobody has refreshed
        looks like, so emptying the list returns the key to reaching everything
        its provider serves. That is the opposite of what pressing "stop
        offering" reads as, and it would happen quietly. The switch is how a
        model stops being served.

        Raises:
            OrgProviderKeyNotFoundError: no such key in the caller's organization.
            OrgProviderModelNotFoundError: no such model on that key.
            OrgProviderLastModelError: it is the only model the key offers.
        """
        async with self.uow:
            await self._key_for_user(user, key_id)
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
        """Create a provider key and offer everything the credential reaches.

        One use case, so one method: a key starts with its real catalog rather
        than an empty list an admin retypes by hand.

        The two steps are separate transactions on purpose. The create commits
        first, so the dial that follows is not held inside its transaction, and
        so the credential is usable the moment it exists. That ordering is also
        why the offer may not fail the call: the key is already durable, and an
        error returned after it would send the admin into a retry that collides
        with the key they just made. A provider that will not say (no listing
        endpoint, unreachable, credential refused) is already answered rather
        than raised, and a database failure is logged against the key and leaves
        an empty list the Refresh models button fills.

        With ``growth``, the key is reported as ``PROVIDER_KEY_ADDED`` once both
        steps are done.
        """
        key = await self.provider_keys.create_key_for_user(user=user, request=request)
        try:
            await self.refresh_models(user=user, key_id=key.id)
        except DATABASE_ERRORS:
            # The database is the only thing here that can fail the caller after
            # the key is durable. The dial answers rather than raises, and an
            # authorization or not-found error on a key this call just created
            # would be a bug worth surfacing rather than swallowing.
            logger.exception("Offering the discovered models failed for new provider key %s", key.id)
        # Last, so nothing an adapter does can stand between the durable key and its models.
        if growth is not None and background_tasks is not None:
            await growth.record_action(
                background_tasks=background_tasks,
                action=GrowthAction.PROVIDER_KEY_ADDED,
                user_id=user.id,
                email=user.email,
                organization_id=key.organization_id,
                details={"provider": key.provider},
            )
        return key

    @staticmethod
    async def check_credential(*, provider: str, api_key: str, timeout: float) -> ProviderDiscovery:
        """Ask ``provider`` which models ``api_key`` reaches, storing nothing.

        Never raises and never echoes the key; ``error`` is safe to show the admin who pasted it. Held to what an
        organization's key may be: no credential of the deployment's own, and the provider's own address. A
        provider whose SDK takes an HTTP client gets one that follows no redirect, so a 3xx fails the check.
        """
        if provider in TENANT_UNSERVABLE_PROVIDERS:
            return ProviderDiscovery(provider=provider, models=[], error=_NO_CREDENTIAL_OF_ITS_OWN)
        async with AsyncExitStack() as stack:
            client_args: dict[str, object] | None = None
            if provider in TENANT_ENDPOINT_PROVIDERS:
                client_type = httpx2.AsyncClient if provider in TENANT_ENDPOINT_HTTPX2_PROVIDERS else httpx.AsyncClient
                client_args = {"http_client": await stack.enter_async_context(client_type(follow_redirects=False))}
            return await test_provider_credentials(
                provider,
                api_key=api_key,
                client_args=client_args,
                declared=False,
                timeout=timeout,
                sent_values=[api_key],
            )

    async def add_checked_key(
        self,
        *,
        user: User,
        organization_id: uuid.UUID,
        request: OrgProviderKeyCreateRequest,
        models: Sequence[str] | None,
    ) -> OrgProviderKeyPublic:
        """Create a key in ``organization_id`` from a credential :meth:`check_credential` passed, offering ``models``.

        No dial: the check already listed the models. ``models`` None leaves the key unnarrowed, as a key
        nobody has refreshed is. The organization is the one named, never the caller's active one, and
        the caller's right to manage it is checked again here.

        A key narrowed to ``models`` is created archived and restored once they are offered: with none
        offered yet it would serve every model its provider does. If offering them fails, it stays archived.

        Raises:
            NotAuthorizedError: the caller does not manage ``organization_id``.
            OrgProviderKeyAlreadyExistsError: the organization holds a key of that provider under that name.
            DATABASE_ERRORS: offering ``models`` failed; the key stays archived, so it serves nothing.
        """
        key = await self.provider_keys.create_key_for_user(
            user=user, request=request, organization_id=organization_id, archived=bool(models)
        )
        if not models:
            return key
        await self._reprice(user=user, key_id=key.id, added=list(models), organization_id=organization_id)
        return await self.provider_keys.restore_key_for_user(user=user, key_id=key.id, organization_id=organization_id)

    async def refresh_models(self, *, user: User, key_id: uuid.UUID) -> OrgProviderModelsRefreshPublic:
        """Ask the provider again, offer whatever is newly listed, and move seeded rates.

        Additive only: a model the provider no longer lists stays offered,
        because delisting one is a decision the serving switch owns and an
        upstream hiccup must not empty a catalog. New models follow the offer
        rule, so one nothing prices arrives disabled.

        Raises:
            OrgProviderKeyNotFoundError: no such key in the caller's organization.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id)
            offered = await self.models.names_for_key(key_id)
            if key.provider in TENANT_UNSERVABLE_PROVIDERS:
                return OrgProviderModelsRefreshPublic(
                    added=[], repriced=[], count=len(offered), error=_NO_CREDENTIAL_OF_ITS_OWN
                )
            credential = self._credential(key)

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
        repriced = await self._reprice(user=user, key_id=key_id, added=added)
        return OrgProviderModelsRefreshPublic(added=added, repriced=repriced, count=len(offered) + len(added))

    async def refresh_pricing(self, *, user: User, key_id: uuid.UUID) -> OrgProviderModelsRefreshPublic:
        """Move every seeded rate onto today's community default, with no dial.

        The other half of Refresh models, separated because re-reading community
        rates is cheap and asking a provider for its catalog is not, and an admin
        who wants yesterday's price move does not want to wait on an upstream.

        Raises:
            OrgProviderKeyNotFoundError: no such key in the caller's organization.
        """
        async with self.uow:
            await self._key_for_user(user, key_id)
            count = len(await self.models.names_for_key(key_id))
        repriced = await self._reprice(user=user, key_id=key_id, added=[])
        return OrgProviderModelsRefreshPublic(added=[], repriced=repriced, count=count)

    # ------------------------------------------------------------------
    # The two rules
    # ------------------------------------------------------------------

    async def _reprice(
        self, *, user: User, key_id: uuid.UUID, added: Sequence[str], organization_id: uuid.UUID | None = None
    ) -> list[str]:
        """Reseed every still-seeded rate, then offer ``added``. Returns what moved.

        The community lookup is synchronous and walks its dataset per model, so
        it runs off the loop and outside any transaction, which is why this is
        three phases rather than one block.
        """
        async with self.uow:
            key = await self._key_for_user(user, key_id, organization_id)
            prefix = key.selector_prefix
            organization_id = key.organization_id
            offered_rows = list(await self.models.list_all_for_key(key_id))
            now = normalize_effective_at(None)
            keys_by_model = {row.model: f"{prefix}:{row.model}" for row in offered_rows}
            priced = await self.org_pricing.rates_in_effect(organization_id, keys_by_model.values(), now)

        # Everything this surface may still move: a rate it seeded itself, and a
        # model no table prices at all, which is the model that arrived disabled
        # because the dataset had not caught up and is what this pass is for. The
        # two it may not touch are the deployment's own list and a rate an admin
        # chose.
        candidates = [row.model for row in offered_rows if _repriceable(priced.get(keys_by_model[row.model]))]
        defaults = await self._defaults_for(prefix, [*candidates, *added])

        async with self.uow:
            # Re-authorized and re-read rather than carried across: the block
            # above ended, so nothing read there is still under a transaction,
            # and the rates are exactly what a concurrent edit moves.
            await self._key_for_user(user, key_id, organization_id)
            now = normalize_effective_at(None)
            offered_rows = list(await self.models.list_all_for_key(key_id))
            keys_by_model = {row.model: f"{prefix}:{row.model}" for row in offered_rows}
            priced = await self.org_pricing.rates_in_effect(organization_id, keys_by_model.values(), now)
            allowed = await self._seedable(organization_id, prefix, candidates)

            repriced: list[str] = []
            fresh: list[OrganizationModelPricing] = []
            for row in offered_rows:
                model_key = keys_by_model[row.model]
                default = defaults.get(row.model)
                rate = priced.get(model_key)
                existing = rate.row if rate is not None else None
                if existing is not None:
                    if existing.origin != SEED_ORIGIN or default is None or _same_rates(existing, default):
                        # An admin owns this rate now, the dataset dropped the
                        # model, or nothing moved. Leaving the stored rate is the
                        # answer in all three.
                        continue
                    _apply_default(existing, default)
                    repriced.append(row.model)
                    continue
                if default is None or _priced_by_deployment(rate) or row.model not in allowed:
                    continue
                fresh.append(_seeded_row(organization_id, model_key, default, now))
                if not row.enabled and self._pricing_required:
                    # While pricing is required, an unpriced model can only be
                    # off because nothing priced it, and something does now.
                    # With it off, the switch was an administrator's, so it stays.
                    row.enabled = True
                    await self.models.save(row)
                repriced.append(row.model)
            await self.org_pricing.stage_seeded_rates(fresh)

            if added:
                await self._offer(
                    key_id=key_id,
                    organization_id=organization_id,
                    prefix=prefix,
                    models=added,
                    defaults=defaults,
                )
        await self.refresh_overlay()
        return sorted(repriced)

    async def _offer(
        self,
        *,
        key_id: uuid.UUID,
        organization_id: uuid.UUID,
        prefix: str,
        models: Sequence[str],
        defaults: dict[str, ModelPricing],
    ) -> Sequence[OrgProviderKeyModel]:
        """Record models as offered, seeding a rate where one is missing and permitted.

        Runs inside a write block; ``defaults`` is resolved by the caller so the
        thread hop that produces it stays outside one.
        """
        if not models:
            return []
        now = normalize_effective_at(None)
        keys_by_model = {model: f"{prefix}:{model}" for model in models}
        priced = await self.org_pricing.rates_in_effect(organization_id, keys_by_model.values(), now)
        # A key a *table* prices is already answered; one only the dataset
        # answers is what this pass stores, so the two are not the same set.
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

        # Offered and not served when nothing prices it, so a model the
        # community data has not caught up with cannot be billed at nothing.
        # With require_pricing off, unpriced traffic is what the operator asked
        # for, and the dispatch gate serves it, so it is offered switched on.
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
        """Which of ``models`` this organization may hold its own rate for.

        A model the *deployment* supplies the credential for is priced by the
        deployment's list, because the deployment settles that upstream bill; the
        organization pricing surface refuses an override for one, and seeding
        past that refusal would store a rate nobody could have created. Asked
        rather than raised, because such a model is still legitimately offered:
        it simply prices from the rung below.
        """
        if not models:
            return set()
        keys_by_model = {model: f"{prefix}:{model}" for model in models}
        supplied = await self.org_pricing.deployment_supplied_keys(organization_id, keys_by_model.values())
        return {model for model, model_key in keys_by_model.items() if model_key not in supplied}

    # ------------------------------------------------------------------
    # Pricing and dialing
    # ------------------------------------------------------------------

    async def _current_prices(self, key: OrgProviderKey, rows: Sequence[OrgProviderKeyModel]) -> dict[str, _Price]:
        """What each offered model currently costs this organization, keyed by model.

        The ladder's order belongs to `OrganizationPricingService.rates_in_effect`,
        which is what settlement walks. What is decided here is only how a rung
        is *named* to a reader: a row this surface seeded reports as a default,
        because that is what it is.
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
        """Today's community rate for each model, keyed by the bare model name.

        The dataset walk and its thread hop belong to the pricing service; this
        only re-keys the answer, because every caller here holds model names
        while the ladder speaks in ``prefix:model``. Asked under the key's
        selector prefix, as settlement asks, so a seeded rate and the rate it
        falls back to once deleted agree: a key with its own endpoint is not
        priced at the list of the provider it speaks the protocol of.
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
        """What this key dials with, or None when it will not decrypt.

        One gate for both stored secrets: the API key and the client extras are
        sealed with the same box, so a key that reads neither is reported the
        same way whichever of the two the row carries.
        """
        try:
            return _DialCredential(
                api_key=None if key.encrypted_api_key is None else decrypt_secret(key.encrypted_api_key),
                client_args=decrypt_mapping(key.encrypted_client_args),
            )
        except (SecretBoxUnavailableError, SecretDecryptionError):
            return None

    @staticmethod
    def _carries_endpoint_auth(key: OrgProviderKey) -> bool:
        """Whether this key sends a second credential on every request, readable or not.

        A credential this build cannot read sends no header, so an address that
        refuses the request is still refusing the endpoint credential.
        """
        try:
            return key.endpoint_auth is not None
        except UnreadableEndpointAuthError:
            return True

    @classmethod
    def _named_refusal(cls, discovery: ProviderDiscovery, key: OrgProviderKey) -> ProviderDiscovery:
        """The discovery an admin can act on, where a refusal could have named either credential.

        A key that carries an endpoint credential sends two credentials on one
        request, and a refusal of either arrives the same way. Passing the
        address's own wording on would read as a verdict on the API key alone.
        """
        if discovery.credentials_rejected and cls._carries_endpoint_auth(key):
            return replace(discovery, error=_ENDPOINT_CREDENTIAL_REJECTED)
        return discovery

    async def _dial(self, key: OrgProviderKey, credential: _DialCredential, *, timeout: float) -> ProviderDiscovery:
        """Ask the provider what it serves on this key, and keep what its engine says.

        Never raises, never echoes the key.

        Kept under the key and its organization: another organization can list a
        different server under the same prefix.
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
            # The organization chose this address, so it is held to public
            # addresses and dialed through the pinned client, as dispatch is.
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
                # What this call puts on the wire, so an upstream echoing its
                # own refusal cannot send a credential back in the error text.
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
