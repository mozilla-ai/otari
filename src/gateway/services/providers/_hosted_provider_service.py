"""The providers this deployment serves hosted inference on, and the models it offers on them.

Encrypted upstream credentials, each under a name requests address, serving a
request that brings no credential of its own and names no configured instance.
The operator surface administers the rows; the runtime path reads one back to
serve a request. Both go through this service, so the "never return the key"
rule has one home.

The providers are the stored rows merged with the ``hosted_providers:`` block
(``_hosted_sources``), a row winning over an entry of the same name. An
entry is never written or encrypted, so the API can read one but not change it;
its models are administered as a stored provider's are.

No transaction is open across an upstream dial or across the dataset walk that
resolves community defaults: every use case reads in one block, dials, then
writes in another.
"""

import dataclasses
import functools
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from any_llm.types.model import Model

from gateway.core.config import GatewayConfig, hosted_key_optional
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.providers_exceptions import (
    DeploymentProviderNotFoundError,
    HostedModelAlreadyOfferedError,
    HostedModelNameRequiredError,
    HostedModelNotFoundError,
    HostedProviderAlreadyExistsError,
    HostedProviderApiKeyMissingError,
    HostedProviderClientArgsUnreadableError,
    HostedProviderKeyRequiredError,
    HostedProviderNotFoundError,
    HostedProviderReadOnlyError,
    HostedProviderUnknownOrganizationError,
    HostedProviderUnsafeApiBaseError,
    HostedVendorNotFoundError,
)
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.log_config import logger
from gateway.models.providers import (
    DISABLED_UNAVAILABLE,
    DISABLED_UNPRICED,
    HostedProvider,
    HostedProviderModel,
)
from gateway.models.secret_fields import carries_redaction, restore_redacted_values
from gateway.repositories.providers import (
    HostedModelConflict,
    HostedProviderConflict,
    HostedProviderModelRepository,
    HostedProviderRegionRepository,
    HostedProviderRepository,
    HostedProviderVendorRepository,
    ProviderEndpointRepository,
)
from gateway.schemas.providers import (
    DeploymentProviderMigrationPublic,
    HostedAvailableModelsPublic,
    HostedCatalogRefreshPublic,
    HostedDelistedRemovePublic,
    HostedDelistedRemoveRequest,
    HostedModelCreateRequest,
    HostedModelPublic,
    HostedModelRates,
    HostedModelsPublic,
    HostedModelsRefreshPublic,
    HostedModelUpdateRequest,
    HostedPriceResetChangePublic,
    HostedPriceResetPublic,
    HostedPriceResetRequest,
    HostedProviderCreateRequest,
    HostedProviderModelSummary,
    HostedProviderPublic,
    HostedProviderRegionCreateRequest,
    HostedProviderRegionUpdateRequest,
    HostedProvidersPublic,
    HostedProvidersReencryptPublic,
    HostedProviderTestPublic,
    HostedProviderTestRequest,
    HostedProviderUpdateRequest,
    HostedVendorModelsSwitchPublic,
    HostedVendorModelsSwitchRequest,
    HostedVendorPublic,
    HostedVendorUpdateRequest,
)
from gateway.services.catalog import ModelMetadataOverrideService, offered_model_types
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.model_discovery_service import (
    DiscoveryDial,
    ProviderDiscovery,
    _default_headers,
    get_model_cache,
    test_provider_credentials,
)
from gateway.services.pricing import DeploymentPricingService
from gateway.services.provider_kwargs import configured_instances
from gateway.services.providers._configured_provider_import import plan_import
from gateway.services.providers._deployment_provider_move import PlannedMove, plan_move
from gateway.services.providers._hosted_catalog_sweep import UNDECRYPTABLE, HostedCatalogSweep, LiveByoPairs
from gateway.services.providers._hosted_credentials import (
    ResolvedHostedProvider,
    client_args_of,
    credential_of,
    encrypt_client_args,
    encrypt_key,
    last4,
    normalize_api_base,
    normalize_name,
    normalize_provider,
    public_api_base,
    safe_origin,
    unmask_api_base,
)
from gateway.services.providers._hosted_name_index import (
    forget_hosted_name,
    refresh_hosted_name_index,
    remember_hosted_name,
    remember_hosted_zero_data_retention,
)
from gateway.services.providers._hosted_offers import (
    NOT_DELISTED,
    OTARI_IMPLEMENTATION,
    HostedOffers,
    listing_counts,
)
from gateway.services.providers._hosted_regions import HostedProviderRegions, ensure_regions_follow, region_public
from gateway.services.providers._hosted_runtime import HostedProviderRuntime, HostedServing, HostedServingBuilder
from gateway.services.providers._hosted_sources import (
    HostedDataLocations,
    HostedProviderProfile,
    HostedSource,
    HostedSources,
)
from gateway.services.providers._hosted_vendors import OTHER_VENDOR, vendor_of, vendors_of
from gateway.services.providers._model_kinds import page_by_kind
from gateway.services.providers._workspace_hosted_access import workspace_allowed_data_locations
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError, reencrypted
from gateway.services.url_safety import UnsafeURLError, validate_provider_api_base
from gateway.types.model_type import ModelType, OfferedModelType

OrganizationExists = Callable[[uuid.UUID], Awaitable[bool]]


@dataclass(frozen=True)
class ConfiguredProviderImports:
    """What one start did with the ``providers:`` entries of config.yml.

    ``imported`` were copied onto hosted providers now; ``already`` were copied
    by an earlier start, so config.yml no longer serves them; ``kept`` maps
    each entry config.yml still serves to why a hosted provider cannot hold it.
    """

    imported: list[str]
    already: list[str]
    kept: dict[str, str]


@dataclass(frozen=True)
class HostedConfigAudit:
    """What boot reports about the ``hosted_providers:`` block.

    ``shadowed`` names the entries a stored row of the same name wins
    over; ``unknown_restrictions`` maps an entry to the organization its
    restriction names and the deployment does not hold.
    """

    shadowed: list[str]
    unknown_restrictions: dict[str, uuid.UUID]


class HostedProviderService:
    """Configure the deployment's hosted providers, and resolve one to serve a request."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        config: GatewayConfig,
        providers: HostedProviderRepository,
        regions: HostedProviderRegionRepository,
        sources: HostedSources,
        models: HostedProviderModelRepository,
        vendors: HostedProviderVendorRepository,
        endpoints: ProviderEndpointRepository,
        pricing: DeploymentPricingService,
        live_byo_pairs: LiveByoPairs,
        organization_exists: OrganizationExists,
        metadata_overrides: ModelMetadataOverrideService,
        serving: HostedServingBuilder,
    ) -> None:
        """Bind the unit of work and the collaborators this service composes.

        ``sources`` is the merged view of the stored rows and the configured
        entries, read over ``providers``. Rates are read and written through
        ``pricing``, the pricing domain's service on the same unit of work.
        ``live_byo_pairs`` answers which
        organizations hold a live key for each of the given providers, and
        ``organization_exists`` whether the deployment holds an organization a
        restriction names; callables, because the rows they read are another
        domain's. ``serving`` builds the resolver a request's candidates share.
        """
        self.metadata_overrides = metadata_overrides
        self.uow = uow
        self.config = config
        self.providers = providers
        self.models = models
        self.vendors = vendors
        self.organization_exists = organization_exists
        self.sources = sources
        self.regions = regions
        self.region_changes = HostedProviderRegions(
            uow,
            config=config,
            regions=regions,
            stored=self._stored_or_raise,
            lock=providers.lock_and_reload,
            taken=self._taken,
            validate_api_base=self._validate_api_base,
        )
        self.offers = HostedOffers(models, pricing)
        self.runtime = HostedProviderRuntime(uow, sources=self.sources, models=models, vendors=vendors, serving=serving)
        self.sweep = HostedCatalogSweep(
            uow,
            config=config,
            sources=self.sources,
            models=models,
            endpoints=endpoints,
            offers=self.offers,
            pricing=pricing,
            dial=self._dial,
            live_byo_pairs=live_byo_pairs,
        )

    async def list_providers(self, *, skip: int = 0, limit: int = 100) -> HostedProvidersPublic:
        """One page of hosted providers by name, enabled or not, stored and configured alike.

        Merged in memory: an operator configures them by hand, so there are few.
        """
        async with self.uow:
            sources = await self.sources.all()
            shown = sources[skip : skip + limit]
            names = [source.name for source in shown]
            states = await self.models.states_for_providers(names)
            disabled = await self.vendors.disabled_for_providers(names)
        summaries = _model_summaries(shown, states, disabled)
        return HostedProvidersPublic(
            data=[self._public(source).model_copy(update={"models": summaries[source.name]}) for source in shown],
            count=len(sources),
        )

    async def create_provider(
        self, request: HostedProviderCreateRequest, *, switch_on_listed: bool = False
    ) -> HostedProviderPublic:
        """Configure a provider, offering everything it lists on the new key.

        A name the configuration already defines may be created too, and the
        row then wins over the entry. A provider that will not list yields a
        provider with no models rather than a failed create: the credential may
        still be right for dispatch. ``switch_on_listed`` switches on every
        model it lists whether or not something prices it, for a provider that
        already served them elsewhere.

        Raises:
            HostedProviderUnknownProviderError: ``provider`` names no any-llm implementation.
            HostedProviderInvalidNameError: ``name`` cannot name a hosted provider.
            HostedProviderApiKeyMissingError: no key, for a provider that needs one at its default endpoint.
            HostedProviderUnsafeApiBaseError: ``api_base`` is refused by the SSRF gate, or its port cannot be parsed.
            SecretBoxUnavailableTenancyError: no usable ``OTARI_SECRET_KEY``.
            HostedProviderUnknownOrganizationError: the restriction names no organization here.
            HostedProviderAlreadyExistsError: a hosted provider of that name is already configured.
        """
        implementation = normalize_provider(request.provider)
        name = normalize_name(request.name, implementation)
        api_base = normalize_api_base(request.api_base)
        if request.api_key is None and not hosted_key_optional(implementation, api_base):
            raise HostedProviderApiKeyMissingError(implementation)
        await self._validate_api_base(api_base)
        encrypted = encrypt_key(request.api_key)
        encrypted_client_args = encrypt_client_args(request.client_args)

        async with self.uow:
            await self._require_organization(request.restricted_to_organization_id)
            if await self.providers.get_by_name(name) is not None:
                raise HostedProviderAlreadyExistsError(name)
            shadows_config = name in self.sources.entries()
            offered = await self.models.names_for_provider(name)

        credential = ResolvedHostedProvider(api_key=request.api_key, api_base=api_base, client_args=request.client_args)
        discovered = sorted(_listed(await self._dial(name, implementation, credential)) - offered)
        defaults = await self.offers.defaults_for(name, discovered, implementation=implementation)

        async with self.uow:
            try:
                row = await self.providers.insert(
                    name=name,
                    provider=implementation,
                    encrypted_api_key=encrypted,
                    api_key_last4=last4(request.api_key) if request.api_key is not None else None,
                    api_base=api_base,
                    encrypted_client_args=encrypted_client_args,
                    enabled=request.enabled,
                    restricted_to_organization_id=request.restricted_to_organization_id,
                    serves_unlisted_models=request.serves_unlisted_models,
                    supported_countries=request.supported_countries,
                    data_location=request.data_location,
                    zero_data_retention=request.zero_data_retention,
                    terms_url=request.terms_url,
                    privacy_url=request.privacy_url,
                )
            except HostedProviderConflict as conflict:
                # The pre-check races the insert; the unique constraint decides.
                raise HostedProviderAlreadyExistsError(conflict.name) from conflict
            await self.offers.offer(
                name, discovered, defaults, serves_unlisted=request.serves_unlisted_models or switch_on_listed
            )
            public = HostedProviderPublic.from_row(
                row,
                client_args=request.client_args,
                api_base=public_api_base(row.api_base),
                decryptable=True,
                shadows_config=shadows_config,
            )
        remember_hosted_name(name, implementation)
        remember_hosted_zero_data_retention(name, row.zero_data_retention)
        # Where the provider keeps data, for a workspace that accepts only some locations.
        try:
            await refresh_hosted_name_index(self.uow, self.config)
        except Exception:
            logger.warning(
                "Hosted provider name refresh after a create failed; the next refresh will retry", exc_info=True
            )
        return public

    async def update_provider(self, provider: str, request: HostedProviderUpdateRequest) -> HostedProviderPublic:
        """Rotate the key, repoint the base, change the extras, or toggle a provider.

        A field left unset is left alone. An empty ``api_base`` clears the
        endpoint back to the provider's default. ``api_key`` null removes the
        key, where the provider can be served without one. ``client_args``
        omitted is left alone, null clears, and an entry echoed back as the
        mask keeps the stored value. The restriction reads the same way:
        omitted keeps it, null lifts it, and so do the supported countries and
        the two policy links.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedProviderReadOnlyError: the provider is defined in configuration.
            HostedProviderUnknownOrganizationError: the restriction names no organization here.
            HostedProviderUnsafeApiBaseError: ``api_base`` is refused by the SSRF gate, or its port cannot be parsed.
            HostedProviderApiBaseMaskedError: ``api_base`` carries the mask but is not the stored one echoed back.
            HostedProviderKeyRequiredError: the base moves to another origin and no key came with it.
            HostedProviderApiKeyMissingError: the change leaves no key on a provider that needs one.
            HostedProviderClientArgsUnreadableError: a masked entry has nothing stored to keep.
            SecretBoxUnavailableTenancyError: no usable ``OTARI_SECRET_KEY``.
        """
        api_base = normalize_api_base(request.api_base)
        if request.api_base is not None:
            await self._validate_api_base(api_base)
        encrypted = encrypt_key(request.api_key) if request.api_key is not None else None
        removes_key = "api_key" in request.model_fields_set and request.api_key is None

        async with self.uow:
            row, source = await self._stored_or_raise(provider)
            moved = False
            if request.api_base is not None:
                if api_base is not None:
                    api_base = unmask_api_base(api_base, row.api_base)
                new_origin = safe_origin(api_base)
                moved = new_origin != safe_origin(row.api_base)
                if (
                    moved
                    and new_origin is not None
                    and encrypted is None
                    and row.encrypted_api_key is not None
                    and not removes_key
                ):
                    # The stored key would otherwise be sent to an endpoint the
                    # operator chose without ever having to know the key.
                    raise HostedProviderKeyRequiredError
                row.api_base = api_base
            if encrypted is not None and request.api_key is not None:
                row.encrypted_api_key = encrypted
                row.api_key_last4 = last4(request.api_key)
            elif removes_key:
                row.encrypted_api_key = None
                row.api_key_last4 = None
            if row.encrypted_api_key is None and not hosted_key_optional(row.provider, row.api_base):
                raise HostedProviderApiKeyMissingError(row.provider)
            if "client_args" in request.model_fields_set:
                stored = client_args_of(row)
                if stored is None and carries_redaction(request.client_args):
                    # Taken literally, the mask would be stored as the value.
                    raise HostedProviderClientArgsUnreadableError
                row.encrypted_client_args = encrypt_client_args(restore_redacted_values(request.client_args, stored))
            if request.enabled is not None:
                row.enabled = request.enabled
            if request.serves_unlisted_models is not None:
                row.serves_unlisted_models = request.serves_unlisted_models
            if request.zero_data_retention is not None:
                row.zero_data_retention = request.zero_data_retention
            if "restricted_to_organization_id" in request.model_fields_set:
                await self._require_organization(request.restricted_to_organization_id)
                row.restricted_to_organization_id = request.restricted_to_organization_id
            if "supported_countries" in request.model_fields_set:
                row.supported_countries = request.supported_countries
            if "data_location" in request.model_fields_set:
                row.data_location = request.data_location
            if "terms_url" in request.model_fields_set:
                row.terms_url = request.terms_url
            if "privacy_url" in request.model_fields_set:
                row.privacy_url = request.privacy_url
            await self.providers.lock(row.id)
            # Read under the lock, so a region added since is checked too.
            regions = await self.regions.list_for_provider(row.id, fresh=True)
            ensure_regions_follow(row, regions, moved=moved)
            await self.providers.save(row)
            public = self._public(source)
        remember_hosted_zero_data_retention(row.name, row.zero_data_retention)
        if "data_location" in request.model_fields_set:
            await refresh_hosted_name_index(self.uow, self.config)
        # The cached listing was made on what this request may just have changed.
        get_model_cache().clear(row.name)
        return public

    async def add_region(self, provider: str, request: HostedProviderRegionCreateRequest) -> HostedProviderPublic:
        """Add a region the provider serves from, and answer the provider as it now is.

        Raises:
            The errors :meth:`HostedProviderRegions.add` names.
        """
        return await self._public_by_name(await self.region_changes.add(provider, request))

    async def update_region(
        self, provider: str, slug: str, request: HostedProviderRegionUpdateRequest
    ) -> HostedProviderPublic:
        """Change one region of the provider, and answer the provider as it now is.

        Raises:
            The errors :meth:`HostedProviderRegions.update` names.
        """
        return await self._public_by_name(await self.region_changes.update(provider, slug, request))

    async def remove_region(self, provider: str, slug: str) -> HostedProviderPublic:
        """Remove one region of the provider, and answer the provider as it now is.

        Raises:
            The errors :meth:`HostedProviderRegions.remove` names.
        """
        return await self._public_by_name(await self.region_changes.remove(provider, slug))

    async def _taken(self, name: str) -> bool:
        """Whether a hosted provider or a ``providers:`` instance goes by exactly ``name``.

        Either would answer a selector of that name ahead of a region.
        """
        return name in self.config.providers or await self.sources.get(name) is not None

    async def _public_by_name(self, name: str) -> HostedProviderPublic:
        async with self.uow:
            return self._public(await self._provider_or_raise(name))

    async def delete_provider(self, provider: str) -> None:
        """Remove a provider, the roster offered on it and the model details set for it. Pricing history stays.

        A row that shadows a configuration entry takes neither with it: the
        entry serves again, on the same models.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedProviderReadOnlyError: the provider is defined in configuration.
        """
        async with self.uow:
            row, source = await self._stored_or_raise(provider)
            name = row.name
            if not source.shadows_config:
                await self.models.delete_for_provider(name)
                await self.vendors.delete_for_provider(name)
                await self.metadata_overrides.clear_provider(name)
            await self.providers.delete_row(row)
        if not source.shadows_config:
            self.metadata_overrides.forget_provider(name)
        forget_hosted_name(name)
        remember_hosted_zero_data_retention(name, False)
        # Its regions' names and every declared location go with it. The delete
        # is committed, so a failed refresh is left to the periodic one.
        try:
            await refresh_hosted_name_index(self.uow, self.config)
        except Exception:
            logger.warning(
                "Hosted provider name refresh after a delete failed; the next refresh will retry", exc_info=True
            )
        if source.shadows_config:
            # The configuration entry of the same name serves again, as its own implementation.
            entry = self.sources.entries()[name]
            remember_hosted_name(name, entry.provider)
            remember_hosted_zero_data_retention(name, entry.zero_data_retention)
        get_model_cache().clear(name)

    async def list_models(
        self,
        provider: str,
        *,
        skip: int = 0,
        limit: int = 500,
        model_type: OfferedModelType | None = None,
        search: str | None = None,
        enabled: bool | None = None,
        vendor: str | None = None,
        delisted: bool | None = None,
    ) -> HostedModelsPublic:
        """One page of a provider's offered models, of one kind or of every kind, each priced as it currently serves.

        ``search`` keeps the models whose name or vendor contains it, case-insensitively, ``enabled`` the models
        served (true) or withheld (false), a model of a vendor switched off counting as withheld, and ``vendor``
        the models of one vendor. ``delisted`` keeps the models the provider no longer lists (true) or still
        lists (false). All four narrow the kind counts too; the vendor counts cover the whole provider.

        Every row is read, because neither the kind nor the vendor is stored and each count covers the whole
        provider.

        Raises:
            HostedProviderNotFoundError: no such provider.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            rows = await self.models.list_all_for_provider(source.name)
            disabled = await self.vendors.disabled_for(source.name)
        names = [row.model for row in rows]
        kinds = _kinds(source, names)
        vendors = vendors_of(source.implementation, names)
        rates = await self.offers.current_rates(source.name, rows, implementation=source.implementation)
        defaults = await self._differing_defaults(source, rows)

        def served(row: HostedProviderModel) -> bool:
            return row.enabled and vendors[row.model] not in disabled

        narrowed: list[HostedProviderModel] = list(rows)
        if vendor is not None:
            narrowed = [row for row in narrowed if vendors[row.model] == vendor]
        needle = (search or "").strip().casefold()
        if needle:
            narrowed = [
                row for row in narrowed if needle in row.model.casefold() or needle in vendors[row.model].casefold()
            ]
        if enabled is not None:
            narrowed = [row for row in narrowed if served(row) is enabled]
        if delisted is not None:
            narrowed = [row for row in narrowed if (row.delisted_since is not None) is delisted]
        page = page_by_kind(narrowed, kinds, "model", model_type=model_type, skip=skip, limit=limit)
        regional = await self.offers.region_rates(source.name, [region.slug for region in source.regions], page.rows)
        return HostedModelsPublic(
            data=[
                HostedModelPublic.from_row(
                    model,
                    rates=rates.get(model.model),
                    model_type=kinds.get(model.model),
                    vendor=vendors[model.model],
                    default_rates=defaults.get(model.model),
                    region_rates=regional.get(model.model),
                )
                for model in page.rows
            ],
            count=page.count,
            type_counts=page.type_counts,
            vendors=_vendor_facets(rows, vendors, disabled, served, defaults),
        )

    async def set_vendor(self, provider: str, request: HostedVendorUpdateRequest) -> HostedVendorPublic:
        """Switch a vendor on or off on one provider, leaving each of its models' own switch as it is.

        Switching on needs no offered model by the vendor, so a switch stored under a vendor name
        no model goes by any more (models.dev renamed it, or its models were removed) can still be
        cleared.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedVendorNotFoundError: switching off a vendor the provider offers no model by.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            rows = await self.models.list_all_for_provider(source.name)
            vendors = vendors_of(source.implementation, [row.model for row in rows])
            if request.enabled:
                await self.vendors.switch_on(source.name, request.vendor)
            elif request.vendor not in vendors.values():
                raise HostedVendorNotFoundError(source.name, request.vendor)
            else:
                await self.vendors.switch_off(source.name, request.vendor)
            disabled = await self.vendors.disabled_for(source.name)
        get_model_cache().clear(source.name)
        defaults = await self._differing_defaults(source, rows)
        facets = _vendor_facets(
            rows, vendors, disabled, lambda row: row.enabled and vendors[row.model] not in disabled, defaults
        )
        return next(
            (facet for facet in facets if facet.vendor == request.vendor),
            HostedVendorPublic(
                vendor=request.vendor,
                enabled=request.enabled,
                total=0,
                serving=0,
                unpriced=0,
                unavailable=0,
                delisted=0,
                custom_differs=0,
            ),
        )

    async def switch_vendor_models(
        self, provider: str, request: HostedVendorModelsSwitchRequest
    ) -> HostedVendorModelsSwitchPublic:
        """Set the switch of every model of one vendor, as an operator's choice, in one transaction.

        Switching on serves only a model that has a rate and that its provider has neither refused
        nor delisted; the rest stay off and are counted as skipped. ``only_unpriced`` with switching off
        withholds only the models served without a rate. The vendor's own switch is left as it is.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedVendorNotFoundError: the provider offers no model by that vendor.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            rows = await self.models.list_all_for_provider(source.name)
        vendors = vendors_of(source.implementation, [row.model for row in rows])
        members = [row for row in rows if vendors[row.model] == request.vendor]
        if not members:
            raise HostedVendorNotFoundError(source.name, request.vendor)
        known = {row.model for row in members}
        # The default rung does not move with a deleted price, so it is read here, outside the
        # block; the stored prices are read inside it, with the rows.
        fallback = await self.offers.fallback_priced(source.name, known, implementation=source.implementation)
        targets: list[HostedProviderModel] = []
        skipped_unpriced = 0
        skipped_unavailable = 0
        skipped_delisted = 0
        async with self.uow:
            # Read again, so a switch flipped since the read above is not overwritten. A model
            # offered in between was not priced above, so it is left for the next press.
            stored = await self.offers.stored_priced(source.name, known)
            for row in await self.models.list_all_for_provider(source.name, lock=True):
                if row.model not in known:
                    continue
                priced = row.model in stored or row.model in fallback
                if request.enabled:
                    if row.enabled:
                        continue
                    if row.disabled_reason == DISABLED_UNAVAILABLE:
                        skipped_unavailable += 1
                        continue
                    if row.delisted_since is not None:
                        skipped_delisted += 1
                        continue
                    if not priced:
                        skipped_unpriced += 1
                        continue
                elif not row.enabled or (request.only_unpriced and priced):
                    continue
                targets.append(row)
            await self.offers.switch_many_priced_by_operator(targets, request.enabled)
        get_model_cache().clear(source.name)
        return HostedVendorModelsSwitchPublic(
            changed=len(targets),
            skipped_unpriced=skipped_unpriced,
            skipped_unavailable=skipped_unavailable,
            skipped_delisted=skipped_delisted,
        )

    async def reset_prices(self, provider: str, request: HostedPriceResetRequest) -> HostedPriceResetPublic:
        """Put models an operator priced back on the default rate, or say what that would change.

        The default rate is models.dev's, or for another Otari the one its own listing names,
        read by dialing it here, and never an estimate. A model the default does not price, or
        any model of an Otari whose listing cannot be read, keeps its price and is named as
        skipped. A rate the configuration stored, and a tiered rate a default would flatten, are
        left alone. A reset writes a new version, so requests already billed keep their cost,
        and every later refresh keeps the rate current.

        Raises:
            HostedProviderNotFoundError: no such provider.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            rows = await self.models.list_all_for_provider(source.name)
            credential = source.credential(quiet=True)
            declared = source.declared_models
        is_otari = source.implementation == OTARI_IMPLEMENTATION
        if is_otari and credential is not None:
            # Another Otari's default is the price its own listing names, which only a dial reads.
            await self._dial(source.name, source.implementation, credential, declared)
        vendors = vendors_of(source.implementation, [row.model for row in rows])
        wanted = None if request.models is None else set(request.models)
        scoped = [
            row.model
            for row in rows
            if (wanted is None or row.model in wanted)
            and (request.vendor is None or vendors[row.model] == request.vendor)
        ]
        # Never the models.dev estimate for another Otari: it is not what that Otari charges,
        # so a model its listing does not price, or a listing that could not be read, keeps its price.
        paired, skipped = await self.offers.custom_against_defaults(
            source.name, scoped, implementation=source.implementation, listed_only=is_otari
        )
        changes = [
            HostedPriceResetChangePublic(
                model=model,
                vendor=vendors[model],
                current=HostedModelRates.from_version(version, "deployment"),
                default=HostedModelRates.from_version(default, "defaults"),
                matches=matches,
            )
            for model, (version, default, matches) in sorted(paired.items())
        ]
        applied = not request.dry_run and bool(changes)
        if applied:
            async with self.uow:
                await self._provider_or_raise(provider)
                await self.offers.reset_to_defaults(
                    source.name, {model: default for model, (_, default, _) in paired.items()}
                )
        return HostedPriceResetPublic(changes=changes, skipped_no_default=skipped, applied=applied)

    async def _differing_defaults(
        self, source: HostedSource, rows: Sequence[HostedProviderModel]
    ) -> dict[str, HostedModelRates]:
        """The default rate of each operator-priced model the default rung prices differently, keyed by model.

        None for another Otari: its default is the price its listing names, which only a dial
        reads, and a list is no place to dial. Its price sync dials, and answers there.
        """
        if source.implementation == OTARI_IMPLEMENTATION:
            return {}
        paired, _ = await self.offers.custom_against_defaults(
            source.name, [row.model for row in rows], implementation=source.implementation
        )
        return {
            model: HostedModelRates.from_version(default, "defaults")
            for model, (_, default, matches) in paired.items()
            if not matches
        }

    async def add_model(self, provider: str, request: HostedModelCreateRequest) -> HostedModelPublic:
        """Offer a model on a provider, at the rate given or at the seeded default.

        Membership and rate land in one transaction, so a model offered at a
        rate cannot be served at another.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedModelNameRequiredError: the name is blank once trimmed.
            HostedModelAlreadyOfferedError: the model is already offered there.
        """
        name = request.model.strip()
        if not name:
            raise HostedModelNameRequiredError

        async with self.uow:
            source = await self._provider_or_raise(provider)
            provider, implementation = source.name, source.implementation
            if await self.models.get_by_model(provider, name) is not None:
                raise HostedModelAlreadyOfferedError(provider, name)

        priced = request.input_price_per_million is not None and request.output_price_per_million is not None
        defaults = {} if priced else await self.offers.defaults_for(provider, [name], implementation=implementation)

        async with self.uow:
            await self._provider_or_raise(provider)
            if priced:
                try:
                    [model] = await self.models.create_many(provider, [name])
                except HostedModelConflict as conflict:
                    raise HostedModelAlreadyOfferedError(provider, conflict.model) from conflict
                await self.offers.write_rate(provider, name, request)
            else:
                [model] = await self.offers.offer(
                    provider, [name], defaults, serves_unlisted=source.serves_unlisted_models
                )
        rates = await self.offers.current_rates(provider, [model], implementation=implementation)
        regional = await self.offers.region_rates(provider, [region.slug for region in source.regions], [model])
        return HostedModelPublic.from_row(
            model, rates=rates.get(name), model_type=_kinds(source, [name]).get(name), region_rates=regional.get(name)
        )

    async def update_model(
        self, provider: str, model_id: uuid.UUID, request: HostedModelUpdateRequest
    ) -> HostedModelPublic:
        """Reprice one offered model, toggle whether it is served, or both.

        A rate given for a model held off for want of one serves it, unless
        the same request switches it off.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedModelNotFoundError: no such model on that provider.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            provider = source.name
            model = await self._model_or_raise(provider, model_id)
            priced = request.input_price_per_million is not None and request.output_price_per_million is not None
            if priced:
                await self.offers.write_rate(provider, model.model, request)
                self.offers.serve_once_priced(model)
            if request.enabled is not None:
                await self.offers.switch_by_operator(provider, model, request.enabled)
            if priced or request.enabled is not None:
                await self.models.save(model)
        rates = await self.offers.current_rates(provider, [model], implementation=source.implementation)
        regional = await self.offers.region_rates(provider, [region.slug for region in source.regions], [model])
        return HostedModelPublic.from_row(
            model,
            rates=rates.get(model.model),
            model_type=_kinds(source, [model.model]).get(model.model),
            region_rates=regional.get(model.model),
        )

    async def serve_models_defaults_price(self) -> dict[str, list[str]]:
        """Serve every offered model held off for want of a rate that the default rates now price.

        For default pricing switched on after a provider was added: its models
        were held then, and nothing else lifts the hold short of a catalog
        update. Seeds each such model's default rate, as an offer made now
        would. Returns the models switched on, keyed by provider.
        """
        async with self.uow:
            held = {
                source.name: (source.implementation, await self.offers.held_for_a_price(source.name))
                for source in await self.sources.all()
            }
        served: dict[str, list[str]] = {}
        for provider, (implementation, models) in held.items():
            if not models:
                continue
            defaults = await self.offers.defaults_for(provider, models, implementation=implementation)
            if not defaults:
                continue
            async with self.uow:
                if names := await self.offers.serve_now_priced(provider, defaults):
                    served[provider] = names
        return served

    async def switch_off_models(self, models: Mapping[str, Collection[str]]) -> int:
        """Stop serving each named model under its provider, keyed by provider name. Prices and rows stay.

        A provider or model that does not exist, or is already off, is passed
        over. Returns how many models were switched off.
        """
        async with self.uow:
            return sum(
                [await self.offers.switch_off_by_operator(provider, names) for provider, names in models.items()]
            )

    async def switch_off_unavailable(self, provider: str, model: str) -> bool:
        """Stop serving ``model`` under ``provider``, which the provider refused to serve on the deployment's key.

        Returns whether this call switched it off, so the operators are told once
        however many requests met the refusal. An operator switches it back on.
        """
        async with self.uow:
            return await self.offers.switch_off_unavailable(provider, model)

    async def remove_model(self, provider: str, model_id: uuid.UUID) -> None:
        """Stop offering a model. Its pricing history stays.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedModelNotFoundError: no such model on that provider.
        """
        async with self.uow:
            provider = (await self._provider_or_raise(provider)).name
            model = await self._model_or_raise(provider, model_id)
            await self.models.delete_row(model)

    async def remove_delisted(self, provider: str, request: HostedDelistedRemoveRequest) -> HostedDelistedRemovePublic:
        """Stop offering every model flagged as delisted, of one vendor or of all. Pricing history stays.

        Raises:
            HostedProviderNotFoundError: no such provider.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            # Locked, so a refresh cannot list a model again between the read and the delete.
            rows = [
                row
                for row in await self.models.list_all_for_provider(source.name, lock=True)
                if row.delisted_since is not None
            ]
            if request.vendor is not None:
                vendors = vendors_of(source.implementation, [row.model for row in rows])
                rows = [row for row in rows if vendors[row.model] == request.vendor]
            removed = [row.model for row in rows]
            await self.models.delete_rows(rows)
        get_model_cache().clear(source.name)
        return HostedDelistedRemovePublic(removed=removed)

    async def refresh_models(self, provider: str) -> HostedModelsRefreshPublic:
        """Ask the provider again, offer what is newly listed, and move seeded rates.

        Additive: a model the provider no longer lists stays offered, and is
        flagged as delisted, then switched off once enough listings in a row
        lack it. A provider that serves unlisted models, a
        listing configuration declared and an empty one flag nothing, because
        a model missing from any of those may still be served.

        Raises:
            HostedProviderNotFoundError: no such provider.
            HostedModelAlreadyOfferedError: another refresh offered a model first.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            provider = source.name
            offered = await self.models.names_for_provider(provider)
            credential = source.credential()
            declared = source.declared_models
            dialed = source.identity

        if credential is None:
            return HostedModelsRefreshPublic(added=[], repriced=[], count=len(offered), error=UNDECRYPTABLE)
        discovery = await self._dial(provider, source.implementation, credential, declared)
        if discovery.error is not None or discovery.discovery_unsupported:
            return HostedModelsRefreshPublic(
                added=[],
                repriced=[],
                count=len(offered),
                error=discovery.error,
                discovery_unsupported=discovery.discovery_unsupported,
            )
        listed = _listed(discovery)
        added = sorted(listed - offered)
        defaults = await self.offers.defaults_for(provider, [*added, *offered], implementation=source.implementation)

        async with self.uow:
            current = await self._provider_or_raise(provider)
            # A provider replaced, pointed at another connection or set to
            # serve unlisted models during the dial is not held to a listing
            # that is no longer its own.
            counts = (
                current.identity == dialed
                and current.credential(quiet=True) == credential
                and listing_counts(discovery, serves_unlisted=current.serves_unlisted_models)
            )
            delisted = await self.offers.record_listing(provider, listed) if counts else NOT_DELISTED
            repriced = await self.offers.reseed(provider, defaults, serves_unlisted=source.serves_unlisted_models)
            await self.offers.offer(provider, added, defaults, serves_unlisted=source.serves_unlisted_models)
        return HostedModelsRefreshPublic(
            added=added,
            repriced=repriced,
            delisted=delisted.missing,
            switched_off=delisted.switched_off,
            count=len(offered) + len(added),
        )

    async def available_models(self, provider: str) -> HostedAvailableModelsPublic:
        """What the provider lists on its credential, without storing anything.

        Raises:
            HostedProviderNotFoundError: no such provider.
        """
        async with self.uow:
            source = await self._provider_or_raise(provider)
            provider = source.name
            credential = source.credential()
            declared = source.declared_models
        if credential is None:
            return HostedAvailableModelsPublic(provider=provider, models=[], error=UNDECRYPTABLE)
        discovery = await self._dial(provider, source.implementation, credential, declared)
        return HostedAvailableModelsPublic(
            provider=provider,
            models=sorted(model.id for model in discovery.models),
            error=discovery.error,
            discovery_unsupported=discovery.discovery_unsupported,
        )

    async def test_credentials(self, request: HostedProviderTestRequest) -> HostedProviderTestPublic:
        """Ask a provider what it lists on credentials that are not stored, or only partly.

        With ``name`` naming a stored provider, a field left out falls back to
        the stored one, an endpoint and extras echoed back masked keep the
        stored values, and the stored key is never sent to an origin the caller
        chose without typing the key again.

        Raises:
            HostedProviderUnknownProviderError: ``provider`` names no any-llm implementation.
            HostedProviderApiBaseMaskedError: ``api_base`` carries the mask but is not the stored one echoed back.
            HostedProviderKeyRequiredError: the stored key would be sent to another origin.
            HostedProviderClientArgsUnreadableError: a masked entry has nothing stored to keep.
        """
        implementation = normalize_provider(request.provider)
        api_key = request.api_key
        api_base = normalize_api_base(request.api_base)
        client_args = request.client_args
        stored = None
        if request.name is not None:
            async with self.uow:
                source = await self.sources.get(request.name)
                if source is not None and source.row is not None and source.implementation == implementation:
                    stored = source.row
        if stored is not None:
            if api_base is not None:
                api_base = unmask_api_base(api_base, stored.api_base)
            elif "api_base" not in request.model_fields_set:
                api_base = stored.api_base
            stored_credential = credential_of(stored, quiet=True)
            if api_key is None:
                if safe_origin(api_base) != safe_origin(stored.api_base) and stored.encrypted_api_key is not None:
                    raise HostedProviderKeyRequiredError
                api_key = stored_credential.api_key if stored_credential is not None else None
            stored_args = stored_credential.client_args if stored_credential is not None else None
            if "client_args" not in request.model_fields_set:
                client_args = stored_args
            elif stored_args is None and carries_redaction(client_args):
                raise HostedProviderClientArgsUnreadableError
            else:
                client_args = restore_redacted_values(client_args, stored_args)
        credential = ResolvedHostedProvider(api_key=api_key, api_base=api_base, client_args=client_args)
        discovery = await self._dial(request.name or implementation, implementation, credential)
        return HostedProviderTestPublic(
            ok=discovery.error is None,
            model_count=len(discovery.models),
            error=discovery.error,
            discovery_unsupported=discovery.discovery_unsupported,
        )

    async def reencrypt(self) -> HostedProvidersReencryptPublic:
        """Encrypt every stored key and set of extras again under the primary ``OTARI_SECRET_KEY``.

        A provider no configured key reads is left as it is and counted, to be
        re-entered; one edited while this ran is skipped, because its writer
        already encrypted it under the primary key.

        Raises:
            SecretBoxUnavailableTenancyError: no usable ``OTARI_SECRET_KEY``.
        """
        reencrypted_count = unreadable = skipped = 0
        async with self.uow:
            for row in await self.providers.list_encrypted():
                expected = (row.encrypted_api_key, row.encrypted_client_args)
                try:
                    replacement = (reencrypted(expected[0]), reencrypted(expected[1]))
                except SecretDecryptionError:
                    unreadable += 1
                    continue
                except SecretBoxUnavailableError:
                    raise SecretBoxUnavailableTenancyError("hosted provider credentials") from None
                if await self.providers.swap_ciphertexts(row.id, expected=expected, replacement=replacement):
                    reencrypted_count += 1
                else:
                    skipped += 1
            for region in await self.regions.list_encrypted():
                expected = (region.encrypted_api_key, region.encrypted_client_args)
                try:
                    replacement = (reencrypted(expected[0]), reencrypted(expected[1]))
                except SecretDecryptionError:
                    unreadable += 1
                    continue
                except SecretBoxUnavailableError:
                    raise SecretBoxUnavailableTenancyError("hosted provider credentials") from None
                if await self.regions.swap_ciphertexts(region.id, expected=expected, replacement=replacement):
                    reencrypted_count += 1
                else:
                    skipped += 1
        get_model_cache().clear()
        return HostedProvidersReencryptPublic(reencrypted=reencrypted_count, unreadable=unreadable, skipped=skipped)

    async def migrate_deployment_providers(
        self, *, apply: bool, reviewed: Mapping[str, datetime | None] | None = None
    ) -> DeploymentProviderMigrationPublic:
        """Move the deployment providers stored through the dashboard onto hosted providers, or preview it.

        Each becomes a hosted provider of the same name, every model it lists
        offered and switched on, priced or not, as the deployment provider
        served them. The deployment provider is removed once the hosted one
        offers a model, so a provider that will not list keeps serving as it
        did until the operator adds its models. One that cannot move (a name a
        hosted provider already holds, a key no configured key reads) is
        reported and left where it is; so is one edited while this ran.

        ``reviewed`` binds an apply to the preview the caller reviewed, by
        instance and the version it was shown at: a row it does not name, or
        one changed since, is reported and left where it is.
        """
        async with self.uow:
            hosted_names = {row.name for row in await self.providers.list_all()}
            stored = list(await self.providers.list_deployment_providers())
        configured = set(configured_instances(self.config))
        plans = [plan_move(row, hosted_names=hosted_names, configured_instances=configured) for row in stored]
        if apply:
            removed: set[str] = set()
            for plan in plans:
                if reviewed is not None and plan.create is not None:
                    if plan.row.instance not in reviewed:
                        plan.row.detail = (
                            "It was not in the reviewed preview, so it was not moved. Review the move again."
                        )
                        continue
                    if not _same_version(reviewed[plan.row.instance], plan.updated_at):
                        plan.row.detail = "It changed after the preview, so it was not moved. Review the move again."
                        continue
                if await self._move(plan):
                    removed.add(plan.row.instance)
            for instance in removed:
                get_model_cache().clear(instance)
        return DeploymentProviderMigrationPublic(rows=[plan.row for plan in plans])

    async def import_configured_providers(self, entries: Mapping[str, Mapping[str, Any]]) -> ConfiguredProviderImports:
        """Copy the ``providers:`` entries of config.yml onto hosted providers of their names, once each.

        An entry copied by an earlier start is not copied again, so removing
        its hosted provider sticks. Each is asked for its models, which are
        switched on, and one that lists none is not copied.
        """
        async with self.uow:
            done = await self.providers.imported_configured_names()
            hosted_names = {row.name for row in await self.providers.list_all()}
        imports = ConfiguredProviderImports(imported=[], already=[], kept={})
        for name, entry in entries.items():
            if name in done:
                imports.already.append(name)
                continue
            plan = plan_import(name, entry, hosted_names=hosted_names)
            if plan.create is None:
                imports.kept[name] = plan.reason or "it cannot be copied"
                continue
            try:
                await self.create_provider(plan.create, switch_on_listed=True)
            except TenancyError as exc:
                # Another replica may have copied it first.
                async with self.uow:
                    if name in await self.providers.imported_configured_names():
                        imports.already.append(name)
                    else:
                        imports.kept[name] = str(exc)
                continue
            async with self.uow:
                if not await self.models.names_for_provider(name):
                    # It would serve none of what the entry served, so the
                    # entry keeps serving, and the next start asks again.
                    row = await self.providers.get_by_name(name)
                    if row is not None:
                        await self.providers.delete_row(row)
                    listed = False
                else:
                    await self.providers.record_configured_import(name)
                    listed = True
            if not listed:
                forget_hosted_name(name)
                imports.kept[name] = "the provider listed no models, so a hosted provider would serve none of them"
                continue
            imports.imported.append(name)
        return imports

    async def discard_deployment_provider(self, instance: str) -> None:
        """Remove a deployment provider the move did not take, which serves nothing.

        Raises:
            DeploymentProviderNotFoundError: no such deployment provider.
        """
        async with self.uow:
            row = await self.providers.get_deployment_provider(instance)
            if row is None:
                raise DeploymentProviderNotFoundError(instance)
            await self.providers.delete_deployment_provider(row)

    async def _move(self, plan: PlannedMove) -> bool:
        """Create the hosted provider a plan names and remove its source; returns whether the source went."""
        if plan.create is None or plan.name is None:
            return False
        row = plan.row
        try:
            await self.create_provider(plan.create, switch_on_listed=True)
        except TenancyError as exc:
            row.outcome = "failed"
            row.detail = str(exc)
            return False
        row.outcome = "migrated"
        async with self.uow:
            row.models = len(await self.models.names_for_provider(plan.name))
            if row.models == 0:
                row.notes.append(
                    "The provider listed no models, so the deployment provider is kept. Add its models on the "
                    "hosted provider, then remove the deployment provider."
                )
                return False
            source = await self.providers.get_deployment_provider(row.instance)
            if source is None or source.updated_at != plan.updated_at:
                row.notes.append(
                    "The deployment provider changed while it was migrated, so it is kept. Compare the two, then "
                    "remove one."
                )
                return False
            await self.providers.delete_deployment_provider(source)
        row.source_removed = True
        return True

    async def refresh_catalog(self, *, apply: bool, remove: bool = True) -> HostedCatalogRefreshPublic:
        """Sweep the deployment price list against the roster, or preview the sweep.

        ``remove=False`` refreshes every provider's models and removes nothing.

        Raises:
            HostedCatalogEmptyError: no provider offers a model, and no orphaned roster is left.
        """
        return await self.sweep.run(apply=apply, remove=remove)

    async def serveable_models(self, *, organization_id: uuid.UUID | None) -> dict[str, frozenset[str]]:
        """Each provider serveable to ``organization_id``, with the models switched on under it.

        ``None`` is the deployment's own view, which sees every provider.
        """
        return await self.runtime.serveable_models(organization_id=organization_id)

    async def zero_data_retention_names(self, *, organization_id: uuid.UUID | None) -> frozenset[str]:
        """The enabled providers serveable to ``organization_id`` that declare zero data retention.

        ``None`` is the deployment's own view, which sees every provider.
        """
        async with self.uow:
            return await self.sources.zero_data_retention_names(organization_id)

    async def data_locations(
        self, *, organization_id: uuid.UUID | None, workspace_id: uuid.UUID | None = None
    ) -> HostedDataLocations:
        """Where each enabled provider serveable to ``organization_id`` keeps request data, and each of its regions.

        ``None`` is the deployment's own view, which sees every provider. A
        location is None where the connection declares none. For a
        ``workspace_id`` that accepts only some locations, only those are kept,
        as dispatch serves a request billed to it from no other.
        """
        async with self.uow:
            found = await self.sources.data_locations(organization_id)
        return found.within(workspace_allowed_data_locations(workspace_id))

    async def profiles(self) -> dict[str, HostedProviderProfile]:
        """Every hosted provider's implementation, terms of service and privacy policy, by name.

        Whoever reads this decides which providers a caller may be shown; a
        profile is public once its provider is.
        """
        async with self.uow:
            return {
                source.name: HostedProviderProfile(
                    implementation=source.implementation, terms_url=source.terms_url, privacy_url=source.privacy_url
                )
                for source in await self.sources.all()
            }

    async def resolve(
        self, name: str, model: str | None = None, *, organization_id: uuid.UUID | None
    ) -> ResolvedHostedProvider | None:
        """A usable credential for the hosted provider ``name`` on behalf of ``organization_id``, or None.

        For a provider with regions, its first enabled one, or the one ``name`` pins.
        """
        regions = await self.runtime.resolve(name, model, organization_id=organization_id)
        return regions[0] if regions else None

    def serving(self) -> HostedServing:
        """One request's resolver, reading the hosted providers once, however many candidates it is asked about."""
        return self.runtime.serving()

    async def discovery_dials(self) -> dict[str, DiscoveryDial]:
        """Each provider switched on, with the dial that lists its models on its credential.

        The deployment's view, for model discovery and provider health: a
        provider restricted to one organization is here too, and so is one
        defined in configuration. One whose ciphertext no configured key reads
        is here with a dial that reports that rather than calling out, because
        an operator checking health is the reader who has to learn it.
        """
        async with self.uow:
            serving = [
                (source.name, source.implementation, source.credential(quiet=True), source.declared_models)
                for source in await self.sources.all()
                if source.enabled
            ]
        dials: dict[str, DiscoveryDial] = {}
        for name, implementation, credential, declared in serving:
            dials[name] = (
                functools.partial(_undecryptable, name)
                if credential is None
                else functools.partial(self._dial, name, implementation, credential, declared)
            )
        return dials

    async def names_limited_to_countries(self) -> list[str]:
        """The enabled hosted providers that serve only some countries, by name."""
        async with self.uow:
            return await self.sources.names_limited_to_countries()

    async def audit_config(self) -> HostedConfigAudit:
        """What boot reports about the ``hosted_providers:`` block: shadowed entries and unknown restrictions."""
        async with self.uow:
            sources = await self.sources.all()
            unknown: dict[str, uuid.UUID] = {}
            for name, entry in self.sources.entries().items():
                restriction = entry.restricted_to_organization_id
                if restriction is not None and not await self.organization_exists(restriction):
                    unknown[name] = restriction
        return HostedConfigAudit(
            shadowed=[source.name for source in sources if source.shadows_config],
            unknown_restrictions=unknown,
        )

    async def _dial(
        self, name: str, implementation: str, credential: ResolvedHostedProvider, declared: tuple[str, ...] = ()
    ) -> ProviderDiscovery:
        """List the provider's models, falling back to ``declared`` where it has no listing to ask.

        Only a provider without a model-listing endpoint falls back, as a
        configured instance does. Any other failure, a bad key or an
        unreachable upstream, is reported as it came, so health still says so.
        The answer is reported under ``name``.
        """
        discovery = await test_provider_credentials(
            implementation,
            api_key=credential.api_key,
            api_base=credential.api_base,
            client_args=credential.client_args,
            # A hosted provider is the deployment's own declaration.
            declared=True,
            timeout=self.config.model_discovery_timeout_seconds,
            # What this call puts on the wire, so an upstream echoing its own
            # refusal cannot send the key or a header value back in the text.
            sent_values=[credential.api_key, *(_default_headers(credential.client_args) or {}).values()],
        )
        if declared and discovery.discovery_unsupported:
            models = [Model(id=model, created=0, object="model", owned_by=name) for model in declared]
            return ProviderDiscovery(provider=name, models=models, declared_only=True)
        if implementation == OTARI_IMPLEMENTATION and discovery.error is None:
            # A failed listing names no price, so it does not replace one that did.
            self.offers.remember_listing(name, discovery.models)
        return dataclasses.replace(discovery, provider=name)

    @staticmethod
    async def _validate_api_base(api_base: str | None) -> None:
        """Refuse an ``api_base`` the SSRF gate rejects, or one whose port will not parse; a no-op in the
        default allow-all state. An address urlsplit cannot read at all is left to the API, which shows it as
        None rather than whole."""
        if not api_base:
            return
        try:
            await validate_provider_api_base(api_base)
        except UnsafeURLError as exc:
            raise HostedProviderUnsafeApiBaseError(str(exc)) from None

        # An address urlsplit cannot read at all stays accepted, and the API shows it as None rather than whole.
        try:
            parts = urlsplit(api_base)
        except ValueError:
            return
        try:
            # The port is parsed lazily, so reading it is what refuses one out of range or not a number.
            _ = parts.port
        except ValueError as exc:
            raise HostedProviderUnsafeApiBaseError(str(exc)) from None
        if parts.netloc.rpartition("@")[2].endswith(":"):
            # An empty port reads as the default unless it is named here.
            raise HostedProviderUnsafeApiBaseError(
                "provider api_base port is empty; leave the colon out or give a number"
            )

    @staticmethod
    def _public(source: HostedSource) -> HostedProviderPublic:
        if source.row is not None:
            public = HostedProviderPublic.from_row(
                source.row,
                client_args=client_args_of(source.row),
                api_base=public_api_base(source.row.api_base),
                decryptable=credential_of(source.row, quiet=True) is not None,
                shadows_config=source.shadows_config,
            )
            public.regions = [region_public(source.row.name, region) for region in source.regions]
            return public
        entry = source.entry
        if entry is None:  # pragma: no cover - a source holds a row or an entry
            raise HostedProviderNotFoundError(source.name)
        return HostedProviderPublic.from_config(
            name=entry.name,
            provider=entry.provider,
            has_api_key=entry.api_key is not None,
            api_key_last4=last4(entry.api_key) if entry.api_key is not None else None,
            api_base=public_api_base(entry.api_base),
            client_args=entry.client_args,
            enabled=entry.enabled,
            restricted_to_organization_id=entry.restricted_to_organization_id,
            supported_countries=list(entry.supported_countries) if entry.supported_countries is not None else None,
            data_location=entry.data_location,
            zero_data_retention=entry.zero_data_retention,
            terms_url=entry.terms_url,
            privacy_url=entry.privacy_url,
        )

    async def _require_organization(self, organization_id: uuid.UUID | None) -> None:
        if organization_id is not None and not await self.organization_exists(organization_id):
            raise HostedProviderUnknownOrganizationError(organization_id)

    async def _provider_or_raise(self, provider: str) -> HostedSource:
        source = await self.sources.get(provider)
        if source is None:
            raise HostedProviderNotFoundError(provider)
        return source

    async def _stored_or_raise(self, provider: str) -> tuple[HostedProvider, HostedSource]:
        """The provider's row, which this API may change, refusing a provider defined in configuration."""
        source = await self._provider_or_raise(provider)
        if source.row is None:
            raise HostedProviderReadOnlyError(source.name)
        return source.row, source

    async def _model_or_raise(self, provider: str, model_id: uuid.UUID) -> HostedProviderModel:
        model = await self.models.get_in_provider(model_id, provider)
        if model is None:
            raise HostedModelNotFoundError(model_id)
        return model


def _vendor_facets(
    rows: Sequence[HostedProviderModel],
    vendors: Mapping[str, str],
    disabled: Collection[str],
    served: Callable[[HostedProviderModel], bool],
    defaults: Mapping[str, HostedModelRates],
) -> list[HostedVendorPublic]:
    """Each vendor among ``rows`` with its switch and counts, by name, ``Other`` last.

    A vendor switched off that no model goes by any more is listed with no models, so its
    switch can still be seen and cleared.
    """
    grouped: dict[str, list[HostedProviderModel]] = {vendor: [] for vendor in disabled}
    for row in rows:
        grouped.setdefault(vendors[row.model], []).append(row)
    return [
        HostedVendorPublic(
            vendor=vendor,
            enabled=vendor not in disabled,
            total=len(members),
            serving=sum(1 for row in members if served(row)),
            unpriced=sum(1 for row in members if row.disabled_reason == DISABLED_UNPRICED),
            unavailable=sum(1 for row in members if row.disabled_reason == DISABLED_UNAVAILABLE),
            delisted=sum(1 for row in members if row.delisted_since is not None),
            custom_differs=sum(1 for row in members if row.model in defaults),
        )
        for vendor, members in sorted(grouped.items(), key=lambda item: (item[0] == OTHER_VENDOR, item[0].casefold()))
    ]


def _model_summaries(
    sources: Sequence[HostedSource],
    states: Sequence[tuple[str, str, bool, str | None]],
    disabled: Mapping[str, set[str]],
) -> dict[str, HostedProviderModelSummary]:
    """How many models each provider offers and serves, for the provider list."""
    implementations = {source.name: source.implementation for source in sources}
    totals = dict.fromkeys(implementations, 0)
    serving = dict.fromkeys(implementations, 0)
    unpriced = dict.fromkeys(implementations, 0)
    for provider, model, enabled, reason in states:
        totals[provider] += 1
        off = disabled.get(provider)
        if enabled and not (off and vendor_of(implementations[provider], model) in off):
            serving[provider] += 1
        if reason == DISABLED_UNPRICED:
            unpriced[provider] += 1
    return {
        name: HostedProviderModelSummary(
            total=totals[name],
            serving=serving[name],
            unpriced=unpriced[name],
            vendors_off=len(disabled.get(name, ())),
        )
        for name in implementations
    }


async def _undecryptable(provider: str) -> ProviderDiscovery:
    return ProviderDiscovery(provider=provider, models=[], error=UNDECRYPTABLE)


def _kinds(source: HostedSource, models: Sequence[str]) -> dict[str, ModelType | None]:
    """What kind each model ``source`` offers is, by models.dev.

    Another Otari names a model ``vendor/model``, which models.dev knows under
    the vendor, so that is where its kind is read. The kind its own listing
    gives does not reach here: the client the listing is read with drops it.
    """
    catalog = cached_models_dev_catalog()
    if source.implementation != OTARI_IMPLEMENTATION:
        return offered_model_types(catalog, source.implementation, models)
    kinds: dict[str, ModelType | None] = {}
    for model in models:
        vendor, separator, name = model.partition("/")
        kinds[model] = offered_model_types(catalog, vendor, [name])[name] if separator else None
    return kinds


def _same_version(shown: datetime | None, stored: datetime | None) -> bool:
    """Whether a reviewed version is the stored one, a naive time read as UTC as SQLite stores it."""
    if shown is None or stored is None:
        return shown is stored
    return _as_utc(shown) == _as_utc(stored)


def _as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _listed(discovery: ProviderDiscovery) -> set[str]:
    if discovery.error is not None or discovery.discovery_unsupported:
        return set()
    return {model.id for model in discovery.models}


__all__ = [
    "HostedConfigAudit",
    "HostedProviderService",
    "LiveByoPairs",
    "OrganizationExists",
    "ResolvedHostedProvider",
]
