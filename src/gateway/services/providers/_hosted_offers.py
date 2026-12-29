"""A model nothing prices is offered but not served, so it cannot be billed at nothing; a refresh
serves it once the dataset prices it.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from any_llm.types.model import Model

from gateway.core.config import region_instance
from gateway.exceptions.providers_exceptions import HostedModelAlreadyOfferedError
from gateway.models.pricing import CONFIG_ORIGIN, LISTED_ORIGIN, SEED_ORIGIN, HostedPriceSource, ModelPricing
from gateway.models.providers import (
    DISABLED_BY_OPERATOR,
    DISABLED_DELISTED,
    DISABLED_UNAVAILABLE,
    DISABLED_UNPRICED,
    HostedProviderModel,
)
from gateway.repositories.providers import HostedModelConflict, HostedProviderModelRepository
from gateway.schemas.providers import HostedModelCreateRequest, HostedModelRates, HostedModelUpdateRequest
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.pricing import DeploymentPricingService
from gateway.services.pricing_service import default_pricing_enabled, normalize_effective_at

OTARI_IMPLEMENTATION = "otari"

PRICE_SOURCE_DEFAULT: HostedPriceSource = "defaults"
PRICE_SOURCE_PROVIDER: HostedPriceSource = "provider"

# The origins a refresh may move: nobody chose a rate that carries one.
_MOVABLE_ORIGINS = (SEED_ORIGIN, LISTED_ORIGIN)

# One short answer from a provider is not a retirement.
DELISTED_AFTER_MISSES = 3

_CACHE_RATE_FIELDS = (
    "cache_read_price_per_million",
    "cache_write_price_per_million",
)


_SOURCES: Mapping[str | None, HostedPriceSource] = {
    SEED_ORIGIN: PRICE_SOURCE_DEFAULT,
    LISTED_ORIGIN: PRICE_SOURCE_PROVIDER,
}


def _key(provider: str, model: str) -> str:
    return f"{provider}:{model}"


def listing_counts(discovery: ProviderDiscovery, *, serves_unlisted: bool) -> bool:
    """Not delisted when the listing failed or came back empty, since one bad answer would flag
    every model.
    """
    if serves_unlisted or discovery.error is not None or discovery.discovery_unsupported:
        return False
    return bool(discovery.models) and not discovery.declared_only


@dataclass(frozen=True)
class Delisting:
    missing: list[str]
    switched_off: list[str]


NOT_DELISTED = Delisting(missing=[], switched_off=[])


def _hold_for_a_price(row: HostedProviderModel) -> None:
    if row.disabled_reason not in (DISABLED_BY_OPERATOR, DISABLED_UNAVAILABLE, DISABLED_DELISTED):
        row.enabled = False
        row.disabled_reason = DISABLED_UNPRICED


def _release_price_hold(row: HostedProviderModel) -> None:
    if row.disabled_reason == DISABLED_UNPRICED:
        row.enabled = True
        row.disabled_reason = None


class HostedOffers:
    def __init__(self, models: HostedProviderModelRepository, pricing: DeploymentPricingService) -> None:
        self.models = models
        self.pricing = pricing
        self._listed: dict[str, dict[str, ModelPricing]] = {}

    def remember_listing(self, provider: str, listing: Sequence[Model]) -> None:
        """Another Otari lists each model with the price it sells it at, in the ``pricing`` block of
        its own listing.
        """
        blocks = {
            model.id: block
            for model in listing
            if isinstance(block := (model.model_extra or {}).get("pricing"), Mapping)
        }
        self._listed[provider] = self.pricing.listed_rates(provider, blocks)

    async def defaults_for(
        self, provider: str, models: Collection[str], *, implementation: str | None = None
    ) -> dict[str, ModelPricing]:
        """An ``otari`` provider is seeded even with the dataset off: nothing else prices its
        ``vendor:model`` ids.
        """
        listed = {model: rate for model, rate in self._listed.get(provider, {}).items() if model in models}
        if not default_pricing_enabled() and implementation != OTARI_IMPLEMENTATION:
            return listed
        estimated = [model for model in models if model not in listed]
        return {**await self.pricing.defaults_for(provider, estimated, implementation=implementation), **listed}

    async def offer(
        self,
        provider: str,
        names: Sequence[str],
        defaults: Mapping[str, ModelPricing],
        *,
        serves_unlisted: bool = False,
    ) -> Sequence[HostedProviderModel]:
        if not names:
            return []
        now = normalize_effective_at(None)
        keys = {name: _key(provider, name) for name in names}
        stored = await self.pricing.keys_with_a_price(keys.values())
        seeded = {
            keys[name]: default for name, default in defaults.items() if name in keys and keys[name] not in stored
        }
        await self.pricing.store_defaults(seeded, now)
        unpriced = [name for name in names if keys[name] not in stored and keys[name] not in seeded]
        try:
            if serves_unlisted:
                return await self.models.create_many(provider, names, unpriced_served=unpriced)
            return await self.models.create_many(provider, names, disabled=dict.fromkeys(unpriced, DISABLED_UNPRICED))
        except HostedModelConflict as conflict:
            raise HostedModelAlreadyOfferedError(provider, conflict.model) from conflict

    async def record_listing(self, provider: str, listed: Collection[str]) -> Delisting:
        """An operator who switches a delisted model back on is not overruled by the next listing."""
        now = datetime.now(UTC)
        missing: list[str] = []
        switched_off: list[str] = []
        # Locked, so a refresh and a catalog update at once do not lose a miss.
        for row in await self.models.list_all_for_provider(provider, lock=True):
            if row.model in listed:
                row.delisted_since = None
                row.delisted_misses = 0
                if row.disabled_reason == DISABLED_DELISTED:
                    row.enabled = True
                    row.disabled_reason = None
                continue
            if row.delisted_since is None:
                row.delisted_since = now
            row.delisted_misses += 1
            missing.append(row.model)
            if row.delisted_misses != DELISTED_AFTER_MISSES:
                continue
            if row.enabled:
                row.enabled = False
                row.disabled_reason = DISABLED_DELISTED
                switched_off.append(row.model)
            elif row.disabled_reason == DISABLED_UNPRICED:
                row.disabled_reason = DISABLED_DELISTED
        await self.models.flush()
        return Delisting(missing=sorted(missing), switched_off=sorted(switched_off))

    def serve_once_priced(self, row: HostedProviderModel) -> None:
        _release_price_hold(row)

    async def held_for_a_price(self, provider: str) -> list[str]:
        rows = await self.models.list_all_for_provider(provider)
        return [row.model for row in rows if row.disabled_reason == DISABLED_UNPRICED]

    async def serve_now_priced(self, provider: str, defaults: Mapping[str, ModelPricing]) -> list[str]:
        rows = await self.models.list_all_for_provider(provider, lock=True)
        held = [row for row in rows if row.disabled_reason == DISABLED_UNPRICED and row.model in defaults]
        if not held:
            return []
        keys = {row.model: _key(provider, row.model) for row in held}
        stored = await self.pricing.keys_with_a_price(keys.values())
        seeded = {keys[row.model]: defaults[row.model] for row in held if keys[row.model] not in stored}
        await self.pricing.store_defaults(seeded, normalize_effective_at(None))
        for row in held:
            _release_price_hold(row)
        await self.models.flush()
        return sorted(row.model for row in held)

    async def switch_by_operator(self, provider: str, row: HostedProviderModel, enabled: bool) -> None:
        """A row switched on while priced is not marked served-without-rate, so deleting its rate
        later still holds it rather than serving it free.
        """
        row.enabled = enabled
        row.disabled_reason = None if enabled else DISABLED_BY_OPERATOR
        row.serves_unpriced = enabled and not await self.pricing.keys_with_a_price([_key(provider, row.model)])

    async def switch_many_priced_by_operator(self, rows: Sequence[HostedProviderModel], enabled: bool) -> None:
        if not rows:
            return
        for row in rows:
            row.enabled = enabled
            row.disabled_reason = None if enabled else DISABLED_BY_OPERATOR
            row.serves_unpriced = False
        await self.models.flush()

    async def stored_priced(self, provider: str, models: Collection[str]) -> set[str]:
        keys = {_key(provider, model): model for model in models}
        return {keys[key] for key in await self.pricing.keys_with_a_price(keys)}

    async def fallback_priced(
        self, provider: str, models: Collection[str], *, implementation: str | None = None
    ) -> set[str]:
        """A dataset walk, so call it outside any block."""
        if not default_pricing_enabled():
            return set()
        return set(await self.defaults_for(provider, models, implementation=implementation))

    async def custom_against_defaults(
        self,
        provider: str,
        models: Collection[str],
        *,
        implementation: str | None = None,
        listed_only: bool = False,
    ) -> tuple[dict[str, tuple[ModelPricing, ModelPricing, bool]], list[str]]:
        """Left out: a rate the configuration stored (the next start rewrites it), one a refresh
        already moves, and a tiered rate a default would flatten.
        """
        keys = {_key(provider, model): model for model in models}
        versions = await self.pricing.current_versions(keys, normalize_effective_at(None))
        chosen = {
            keys[key]: version
            for key, version in versions.items()
            if version.origin not in (*_MOVABLE_ORIGINS, CONFIG_ORIGIN) and not version.pricing_tiers
        }
        if not chosen:
            return {}, []
        if listed_only:
            listed = self._listed.get(provider, {})
            defaults = {model: listed[model] for model in chosen if model in listed}
        else:
            defaults = await self.defaults_for(provider, list(chosen), implementation=implementation)
        paired = {
            model: (version, defaults[model], self.pricing.rates_match(version, defaults[model]))
            for model, version in chosen.items()
            if model in defaults
        }
        return paired, sorted(model for model in chosen if model not in defaults)

    async def switch_off_by_operator(self, provider: str, models: Collection[str]) -> int:
        return await self.models.switch_off(provider, models, reason=DISABLED_BY_OPERATOR)

    async def switch_off_unavailable(self, provider: str, model: str) -> bool:
        return await self.models.switch_off(provider, [model], reason=DISABLED_UNAVAILABLE) > 0

    async def reseed(
        self, provider: str, defaults: Mapping[str, ModelPricing], *, serves_unlisted: bool = False
    ) -> list[str]:
        rows = await self.models.list_all_for_provider(provider)
        if not rows:
            return []
        now = normalize_effective_at(None)
        keys = {row.model: _key(provider, row.model) for row in rows}
        latest = await self.pricing.latest_versions(keys.values())
        moved: dict[str, ModelPricing] = {}
        repriced: list[str] = []
        for row in rows:
            version = latest.get(keys[row.model])
            default = defaults.get(row.model)
            if version is None:
                if default is None:
                    if serves_unlisted:
                        _release_price_hold(row)
                    elif not row.serves_unpriced:
                        _hold_for_a_price(row)
                    continue
                moved[keys[row.model]] = default
                repriced.append(row.model)
                _release_price_hold(row)
                continue
            _release_price_hold(row)
            if version.origin not in _MOVABLE_ORIGINS or default is None:
                continue
            if self.pricing.rates_match(version, default) and version.origin == (default.origin or SEED_ORIGIN):
                continue
            moved[keys[row.model]] = default
            repriced.append(row.model)
        await self.models.flush()
        await self.pricing.store_defaults(moved, now)
        return sorted(repriced)

    async def current_rates(
        self, provider: str, rows: Sequence[HostedProviderModel], *, implementation: str | None = None
    ) -> dict[str, HostedModelRates]:
        if not rows:
            return {}
        now = normalize_effective_at(None)
        keys = {_key(provider, row.model): row.model for row in rows}
        versions = await self.pricing.current_versions(keys, now)
        rates: dict[str, HostedModelRates] = {}
        for key, version in versions.items():
            rates[keys[key]] = HostedModelRates.from_version(version, _SOURCES.get(version.origin, "deployment"))
        if not default_pricing_enabled():
            return rates
        missing = [model for model in keys.values() if model not in rates]
        for model, default in (await self.defaults_for(provider, missing, implementation=implementation)).items():
            rates[model] = HostedModelRates.from_version(default, PRICE_SOURCE_DEFAULT)
        return rates

    async def region_rates(
        self, provider: str, regions: Sequence[str], rows: Sequence[HostedProviderModel]
    ) -> dict[str, dict[str, HostedModelRates]]:
        """A region with no version under its own key settles at the provider's rate, so it is
        absent.
        """
        if not rows or not regions:
            return {}
        now = normalize_effective_at(None)
        keys: dict[str, tuple[str, str, int]] = {}
        for slug in regions:
            instance = region_instance(provider, slug)
            for row in rows:
                keys[_key(instance, row.model)] = (row.model, slug, 0)
                keys[f"{instance}/{row.model}"] = (row.model, slug, 1)
        versions = await self.pricing.current_versions(keys, now)
        chosen: dict[tuple[str, str], tuple[int, ModelPricing]] = {}
        for key, version in versions.items():
            model, slug, rank = keys[key]
            if (model, slug) not in chosen or rank < chosen[(model, slug)][0]:
                chosen[(model, slug)] = (rank, version)
        rates: dict[str, dict[str, HostedModelRates]] = {}
        for (model, slug), (_, version) in chosen.items():
            rates.setdefault(model, {})[slug] = HostedModelRates.from_version(
                version, _SOURCES.get(version.origin, "deployment")
            )
        return rates

    async def reset_to_defaults(self, provider: str, defaults: Mapping[str, ModelPricing]) -> None:
        """The version an operator chose stays in the history, so a request already billed keeps its
        cost.
        """
        await self.pricing.store_defaults(
            {_key(provider, model): default for model, default in defaults.items()}, normalize_effective_at(None)
        )

    async def write_rate(
        self, provider: str, model: str, request: HostedModelCreateRequest | HostedModelUpdateRequest
    ) -> None:
        """Only the cache rates the caller set travel: an omitted one inherits and an explicit null
        clears.
        """
        if request.input_price_per_million is None or request.output_price_per_million is None:
            msg = "a rate is the input/output pair"
            raise ValueError(msg)
        await self.pricing.write_rate(
            _key(provider, model),
            input_price_per_million=request.input_price_per_million,
            output_price_per_million=request.output_price_per_million,
            cache_rates={
                field: getattr(request, field) for field in _CACHE_RATE_FIELDS if field in request.model_fields_set
            },
            unit=request.unit,
        )
