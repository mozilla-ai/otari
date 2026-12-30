"""This removes pricing history, which removing one model keeps; a model's rates are what keeps it
on the catalog.
"""

import uuid
from collections.abc import Awaitable, Callable, Collection

from gateway.core.config import GatewayConfig, region_instance
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.providers_exceptions import HostedCatalogEmptyError
from gateway.models.pricing import ModelPricing
from gateway.repositories.providers import HostedProviderModelRepository, ProviderEndpointRepository
from gateway.schemas.providers import HostedCatalogProviderRefreshPublic, HostedCatalogRefreshPublic
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.pricing import DeploymentPricingService
from gateway.services.provider_kwargs import split_selector
from gateway.services.providers._hosted_catalog import CATALOG_SAMPLE, classify_priced_keys, kept_groups
from gateway.services.providers._hosted_credentials import ResolvedHostedProvider
from gateway.services.providers._hosted_offers import HostedOffers, listing_counts
from gateway.services.providers._hosted_sources import HostedSource, HostedSources

Dial = Callable[[str, str, ResolvedHostedProvider, tuple[str, ...]], Awaitable[ProviderDiscovery]]
LiveByoPairs = Callable[[Collection[str]], Awaitable[set[tuple[uuid.UUID, str]]]]

UNDECRYPTABLE = (
    "The stored key cannot be decrypted. Was OTARI_SECRET_KEY rotated? Re-enter the credential, then try again."
)
CONNECTION_CHANGED = (
    "The provider was replaced or its connection changed while its models were being listed, so nothing was offered on "
    "it. Refresh it again."
)
REMOVED_MID_SWEEP = "The provider was removed or switched off while the sweep ran, so nothing was offered on it."


def _added_only(dialed: list[HostedCatalogProviderRefreshPublic]) -> HostedCatalogRefreshPublic:
    return HostedCatalogRefreshPublic(
        providers=dialed, removed=[], removed_count=0, removed_price_rows=0, removed_override_rows=0, kept=[]
    )


def _prefix(model_key: str) -> str | None:
    split = split_selector(model_key)
    return None if split is None else split[0]


class HostedCatalogSweep:
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        config: GatewayConfig,
        sources: HostedSources,
        models: HostedProviderModelRepository,
        endpoints: ProviderEndpointRepository,
        offers: HostedOffers,
        pricing: DeploymentPricingService,
        dial: Dial,
        live_byo_pairs: LiveByoPairs,
    ) -> None:
        self.uow = uow
        self.config = config
        self.sources = sources
        self.models = models
        self.endpoints = endpoints
        self.offers = offers
        self.pricing = pricing
        self.dial = dial
        self.live_byo_pairs = live_byo_pairs

    async def run(self, *, apply: bool, remove: bool = True) -> HostedCatalogRefreshPublic:
        """``apply=False`` dials and classifies exactly as apply does but writes nothing, so the
        preview cannot disagree with the apply.
        """
        async with self.uow:
            serving = [
                (
                    source,
                    source.credential(),
                    await self.models.names_for_provider(source.name),
                )
                for source in await self.sources.all()
                if source.enabled
            ]

        answers = [await self._dial_one(source, credential, offered) for source, credential, offered in serving]
        dialed = [answer for answer, _ in answers]
        listings = [listed for _, listed in answers]
        defaults: dict[str, dict[str, ModelPricing]] = {}
        if apply:
            for (source, _, offered), answer in zip(serving, dialed, strict=True):
                defaults[source.name] = await self.offers.defaults_for(
                    source.name, [*answer.added, *offered], implementation=source.implementation
                )

        async with self.uow:
            # Read again rather than carried across: a provider removed while the dials ran must not
            # get rows with nothing to own them.
            if apply:
                await self.sources.providers.lock_all()
            sources = await self.sources.all(fresh=True)
            defined = {source.name for source in sources}
            # A roster outlives what defined its provider and serves nothing; an apply removes it
            # with the prices it was keeping.
            orphaned = sorted(await self.models.rostered_providers() - defined)
            # Both paths drop what a provider removed, disabled, replaced or repointed mid-dial
            # listed, so a listing is never credited to a credential that did not answer.
            present = {source.name: source for source in sources if source.enabled}
            region_names = {
                source.name: [region_instance(source.name, region.slug) for region in source.regions]
                for source in sources
            }
            unlisted = frozenset(
                name
                for source in sources
                if source.serves_unlisted_models
                for name in (source.name, *region_names[source.name])
            )
            for (source, credential, _), answer, listed in zip(serving, dialed, listings, strict=True):
                current = present.get(answer.provider)
                current_credential = None if current is None else current.credential(quiet=True)
                if (
                    current is None
                    or current.identity != source.identity
                    or (
                        credential is not None
                        and (current_credential is None or current_credential.connection != credential.connection)
                    )
                ):
                    answer.added = []
                    answer.error = REMOVED_MID_SWEEP if current is None else CONNECTION_CHANGED
                    continue
                held = await self.models.names_for_provider(answer.provider)
                answer.added = [model for model in answer.added if model not in held]
                if apply:
                    serves_unlisted = current.serves_unlisted_models
                    # A listing dialed before the provider was set to serve unlisted models, or on a
                    # connection it has left, must not count as a miss.
                    if listed is not None and answer.provider not in unlisted:
                        delisting = await self.offers.record_listing(answer.provider, listed)
                        answer.delisted, answer.switched_off = delisting.missing, delisting.switched_off
                    answer.repriced = await self.offers.reseed(
                        answer.provider, defaults[answer.provider], serves_unlisted=serves_unlisted
                    )
                    await self.offers.offer(
                        answer.provider, answer.added, defaults[answer.provider], serves_unlisted=serves_unlisted
                    )
            if not remove:
                return _added_only(dialed)
            offered_keys = await self.models.offered_keys(defined)
            if not apply:
                offered_keys |= {f"{answer.provider}:{model}" for answer in dialed for model in answer.added}
            offered_keys |= {
                f"{region}:{model}"
                for key in list(offered_keys)
                for name, _, model in [key.partition(":")]
                for region in region_names.get(name, ())
            }
            if not offered_keys and not unlisted:
                if not orphaned:
                    raise HostedCatalogEmptyError
                # With nothing offered there is nothing to judge the price list against, so it is
                # left whole.
                if apply:
                    for provider in orphaned:
                        await self.models.delete_for_provider(provider)
                return HostedCatalogRefreshPublic(
                    providers=dialed,
                    removed=[],
                    removed_count=0,
                    removed_price_rows=0,
                    removed_override_rows=0,
                    kept=[],
                    orphaned_rosters=orphaned,
                )

            verdicts = classify_priced_keys(
                await self.pricing.all_keys(),
                offered=frozenset(offered_keys),
                deployment_instances=frozenset(self.config.providers),
                legacy_search_tool_keys=frozenset(self.config.legacy_search_tool_keys()),
                legacy_fetch_tool_keys=frozenset(self.config.legacy_fetch_tool_keys()),
                owned_endpoints=frozenset(row.name for row in await self.endpoints.list_all()),
                unlisted_providers=unlisted,
            )
            doomed = [verdict for verdict in verdicts if verdict.verdict == "removed"]
            removed = sorted(verdict.model_key for verdict in doomed)
            override_keys = sorted({verdict.canonical_key for verdict in doomed})
            override_ids = await self._doomed_override_ids(override_keys)
            if apply:
                price_rows, override_rows = await self.pricing.delete_keys(removed, override_ids)
                for provider in orphaned:
                    await self.models.delete_for_provider(provider)
            else:
                price_rows = sum(verdict.versions for verdict in doomed)
                override_rows = len(override_ids)

        return HostedCatalogRefreshPublic(
            providers=dialed,
            removed=removed[:CATALOG_SAMPLE],
            removed_count=len(removed),
            removed_price_rows=price_rows,
            removed_override_rows=override_rows,
            kept=kept_groups(verdicts),
            orphaned_rosters=orphaned,
        )

    async def _doomed_override_ids(self, canonical_keys: list[str]) -> list[uuid.UUID]:
        """An override is spared when its own organization holds a live key for the provider, since
        it reaches the model on its own key.
        """
        if not canonical_keys:
            return []
        overrides = await self.pricing.doomed_overrides(canonical_keys)
        providers = {prefix for _, _, key in overrides if (prefix := _prefix(key)) is not None}
        spared = await self.live_byo_pairs(providers) if providers else set()
        return [
            override_id
            for override_id, organization_id, key in overrides
            if (organization_id, _prefix(key)) not in spared
        ]

    async def _dial_one(
        self, source: HostedSource, credential: ResolvedHostedProvider | None, offered: set[str]
    ) -> tuple[HostedCatalogProviderRefreshPublic, set[str] | None]:
        provider = source.name
        if credential is None:
            return HostedCatalogProviderRefreshPublic(
                provider=provider, added=[], error=UNDECRYPTABLE, credential_unreadable=True, source=source.source
            ), None
        discovery = await self.dial(provider, source.implementation, credential, source.declared_models)
        if discovery.error is not None or discovery.discovery_unsupported:
            return HostedCatalogProviderRefreshPublic(
                provider=provider,
                added=[],
                error=discovery.error,
                discovery_unsupported=discovery.discovery_unsupported,
                source=source.source,
            ), None
        listed = {model.id for model in discovery.models}
        counts = listing_counts(discovery, serves_unlisted=source.serves_unlisted_models)
        return HostedCatalogProviderRefreshPublic(
            provider=provider, added=sorted(listed - offered), source=source.source
        ), (listed if counts else None)
