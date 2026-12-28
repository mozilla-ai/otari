import uuid
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from gateway.core.config import DECISION_PROVIDERS_SELF_HOSTED, REGION_SEPARATOR, GatewayConfig
from gateway.core.settings.inference import data_location_admitted
from gateway.core.settings.providers import HostedProviderEntry
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.providers import HostedProvider, HostedProviderRegion
from gateway.repositories.providers import (
    HostedProviderModelRepository,
    HostedProviderRegionRepository,
    HostedProviderRepository,
    HostedProviderVendorRepository,
)
from gateway.services.providers._hosted_credentials import (
    ResolvedHostedProvider,
    credential_of,
    lookup_name,
    region_credential_of,
)
from gateway.services.providers._hosted_name_index import serving_data_locations, serving_region_data_locations
from gateway.services.providers._hosted_vendors import vendor_of
from gateway.services.url_safety import UnsafeURLError, validate_provider_api_base

HostedSourceKind = Literal["database", "config"]


@dataclass(frozen=True)
class HostedProviderProfile:
    implementation: str
    terms_url: str | None
    privacy_url: str | None


@dataclass(frozen=True)
class HostedDataLocations:
    """``regions`` is built from the region rows and never by splitting a name."""

    providers: dict[str, tuple[str | None, ...]]
    regions: dict[str, tuple[str | None, ...]]

    def within(self, allowed: frozenset[str] | None) -> "HostedDataLocations":
        if allowed is None:
            return self

        def kept(found: dict[str, tuple[str | None, ...]]) -> dict[str, tuple[str | None, ...]]:
            return {
                name: tuple(each for each in locations if data_location_admitted(each, allowed))
                for name, locations in found.items()
            }

        return HostedDataLocations(providers=kept(self.providers), regions=kept(self.regions))


@dataclass(frozen=True)
class HostedSource:
    row: HostedProvider | None = None
    entry: HostedProviderEntry | None = None
    shadows_config: bool = False
    regions: tuple[HostedProviderRegion, ...] = ()

    @property
    def source(self) -> HostedSourceKind:
        return "database" if self.row is not None else "config"

    @property
    def name(self) -> str:
        return self.row.name if self.row is not None else self._entry.name

    @property
    def implementation(self) -> str:
        return self.row.provider if self.row is not None else self._entry.provider

    @property
    def identity(self) -> tuple[str, uuid.UUID | None]:
        return (self.source, None if self.row is None else self.row.id)

    @property
    def enabled(self) -> bool:
        return self.row.enabled if self.row is not None else self._entry.enabled

    @property
    def serves_unlisted_models(self) -> bool:
        return self.row is not None and self.row.serves_unlisted_models

    @property
    def restricted_to_organization_id(self) -> uuid.UUID | None:
        if self.row is not None:
            return self.row.restricted_to_organization_id
        return self._entry.restricted_to_organization_id

    @property
    def supported_countries(self) -> Collection[str] | None:
        return self.row.supported_countries if self.row is not None else self._entry.supported_countries

    @property
    def zero_data_retention(self) -> bool:
        return self.row.zero_data_retention if self.row is not None else self._entry.zero_data_retention

    @property
    def terms_url(self) -> str | None:
        return self.row.terms_url if self.row is not None else self._entry.terms_url

    @property
    def privacy_url(self) -> str | None:
        return self.row.privacy_url if self.row is not None else self._entry.privacy_url

    @property
    def data_location(self) -> str | None:
        return self.row.data_location if self.row is not None else self._entry.data_location

    def region(self, slug: str) -> HostedProviderRegion | None:
        return next((region for region in self.regions if region.slug == slug), None)

    @property
    def declared_models(self) -> tuple[str, ...]:
        return () if self.entry is None else self.entry.models

    def credential(self, *, quiet: bool = False) -> ResolvedHostedProvider | None:
        regions = self.region_credentials(quiet=quiet)
        return regions[0] if regions else None

    def region_credentials(self, *, quiet: bool = False, slug: str | None = None) -> list[ResolvedHostedProvider]:
        """A provider whose own ciphertext no key reads serves nothing."""
        own = self._own_credential(quiet=quiet)
        if own is None:
            return []
        if not self.regions:
            return [own] if slug is None else []
        credentials: list[ResolvedHostedProvider] = []
        for region in self.regions:
            if not region.enabled or (slug is not None and region.slug != slug):
                continue
            credential = region_credential_of(own, region, quiet=quiet)
            if credential is not None:
                credentials.append(credential)
        return credentials

    def _own_credential(self, *, quiet: bool) -> ResolvedHostedProvider | None:
        if self.row is not None:
            return credential_of(self.row, quiet=quiet)
        entry = self._entry
        return ResolvedHostedProvider(
            api_key=entry.api_key,
            api_base=entry.api_base,
            client_args=entry.client_args,
            name=entry.name,
            implementation=entry.provider,
            supported_countries=entry.supported_countries,
            data_location=entry.data_location,
        )

    def withheld_from(self, organization_id: uuid.UUID | None) -> bool:
        restriction = self.restricted_to_organization_id
        return organization_id is not None and restriction is not None and restriction != organization_id

    @property
    def _entry(self) -> HostedProviderEntry:
        if self.entry is None:  # pragma: no cover - the constructor sets one of the two
            msg = "a hosted source holds a row or an entry"
            raise AssertionError(msg)
        return self.entry


def _region_selector(name: str) -> tuple[str, str] | None:
    base, separator, slug = name.rpartition(REGION_SEPARATOR)
    return (base, slug) if separator and slug else None


@dataclass(frozen=True)
class HostedSnapshot:
    by_name: dict[str, HostedSource]

    def provider_named(self, name: str) -> bool:
        return name in self.by_name

    def get_serving(self, name: str) -> tuple[HostedSource, str | None] | None:
        source = self.by_name.get(lookup_name(name))
        if source is not None:
            return source, None
        selector = _region_selector(name)
        if selector is None:
            return None
        base, slug = selector
        source = self.by_name.get(lookup_name(base))
        if source is None or source.region(slug) is None:
            return None
        return source, slug


class HostedSources:
    def __init__(
        self, config: GatewayConfig, providers: HostedProviderRepository, regions: HostedProviderRegionRepository
    ) -> None:
        self.config = config
        self.providers = providers
        self.regions = regions

    def entries(self) -> dict[str, HostedProviderEntry]:
        return self.config.hosted_provider_entries()

    async def all(self) -> list[HostedSource]:
        entries = self.entries()
        rows = await self.providers.list_all()
        regions = await self.regions.list_for_providers([row.id for row in rows])
        merged = {
            row.name: HostedSource(row=row, shadows_config=row.name in entries, regions=tuple(regions.get(row.id, ())))
            for row in rows
        }
        for name, entry in entries.items():
            merged.setdefault(name, HostedSource(entry=entry))
        return [merged[name] for name in sorted(merged)]

    async def snapshot(self) -> HostedSnapshot | None:
        rows = await self.providers.list_all_detached()
        if rows is None:
            return None
        entries = self.entries()
        regions = await self.regions.list_for_providers_detached([row.id for row in rows])
        merged = {
            row.name: HostedSource(row=row, shadows_config=row.name in entries, regions=tuple(regions.get(row.id, ())))
            for row in rows
        }
        for name, entry in entries.items():
            merged.setdefault(name, HostedSource(entry=entry))
        return HostedSnapshot(merged)

    async def zero_data_retention_names(self, organization_id: uuid.UUID | None) -> frozenset[str]:
        return frozenset(
            source.name
            for source in await self.all()
            if source.enabled and source.zero_data_retention and not source.withheld_from(organization_id)
        )

    async def data_locations(self, organization_id: uuid.UUID | None) -> HostedDataLocations:
        everything = await self.all()
        names = {source.name for source in everything}
        providers: dict[str, tuple[str | None, ...]] = {}
        regions: dict[str, tuple[str | None, ...]] = {}
        for source in everything:
            if not source.enabled or source.withheld_from(organization_id):
                continue
            providers[source.name] = serving_data_locations(source.name, source.data_location, source.regions, names)
            for instance, location in serving_region_data_locations(source.name, source.regions, names).items():
                regions[instance] = (location,)
        return HostedDataLocations(providers=providers, regions=regions)

    async def names_limited_to_countries(self) -> list[str]:
        return [
            source.name
            for source in await self.all()
            if source.enabled
            and (source.supported_countries or any(region.supported_countries for region in source.regions))
        ]

    async def get(self, name: str) -> HostedSource | None:
        """Exact: what the operator API changes is the provider of that whole name."""
        name = lookup_name(name)
        entries = self.entries()
        row = await self.providers.get_by_name(name)
        if row is not None:
            regions = await self.regions.list_for_provider(row.id)
            return HostedSource(row=row, shadows_config=name in entries, regions=tuple(regions))
        entry = entries.get(name)
        return None if entry is None else HostedSource(entry=entry)

    async def get_serving(self, name: str) -> tuple[HostedSource, str | None] | None:
        """A provider of that whole name wins, even one whose name holds the separator; otherwise
        ``tokenhub@sg`` is region ``sg`` of ``tokenhub``.
        """
        source = await self.get(name)
        if source is not None:
            return source, None
        selector = _region_selector(name)
        if selector is None:
            return None
        base, slug = selector
        source = await self.get(base)
        if source is None or source.region(slug) is None:
            return None
        return source, slug


@dataclass(frozen=True)
class HostedDecisionProvider:
    name: str
    implementation: str
    enabled: bool
    api_base: str | None
    zero_data_retention: bool
    models: tuple[str, ...]
    api_key: str | None = field(default=None, repr=False)
    provider_id: uuid.UUID | None = None
    serves_unlisted_models: bool = False
    disabled_models: frozenset[str] = frozenset()
    disabled_vendors: frozenset[str] = frozenset()
    has_usable_credential: bool = True

    def allows_model(self, model: str) -> bool:
        if model in self.disabled_models:
            return False
        if self.disabled_vendors and vendor_of(self.implementation, model) in self.disabled_vendors:
            return False
        return model in self.models or self.serves_unlisted_models


def _has_usable_credential(source: HostedSource) -> bool:
    credentials = source.region_credentials(quiet=True)
    if not credentials:
        return False
    self_hosted = source.implementation in DECISION_PROVIDERS_SELF_HOSTED
    for cred in credentials:
        if self_hosted:
            if not cred.api_base:
                continue
        elif cred.api_key is None:
            continue
        if cred.api_base is None:
            return True
        try:
            scheme = urlsplit(cred.api_base).scheme.lower()
        except ValueError:
            continue
        if scheme == "https" or (scheme == "http" and self_hosted and not cred.api_key):
            return True
    return False


def _to_hosted_decision_provider(
    source: HostedSource,
    states: Collection[tuple[str, str, bool, object]],
    disabled_vendors: Collection[str],
) -> HostedDecisionProvider:
    enabled_models = {model for provider, model, enabled, _ in states if provider == source.name and enabled}
    disabled_models = frozenset(
        model for provider, model, enabled, _ in states if provider == source.name and not enabled
    )
    disabled_vendor_set = frozenset(disabled_vendors)
    models = tuple(
        sorted(
            model
            for model in enabled_models
            if not (disabled_vendor_set and vendor_of(source.implementation, model) in disabled_vendor_set)
        )
    )
    return HostedDecisionProvider(
        name=source.name,
        implementation=source.implementation,
        enabled=source.enabled,
        api_key=None,
        api_base=None,
        zero_data_retention=source.zero_data_retention,
        models=models,
        provider_id=source.row.id if source.row is not None else None,
        serves_unlisted_models=source.serves_unlisted_models,
        disabled_models=disabled_models,
        disabled_vendors=disabled_vendor_set,
        has_usable_credential=_has_usable_credential(source),
    )


async def list_hosted_decision_providers(uow: UnitOfWork, config: GatewayConfig) -> list[HostedDecisionProvider]:
    sources = HostedSources(config, HostedProviderRepository(uow), HostedProviderRegionRepository(uow))
    models_repo = HostedProviderModelRepository(uow)
    vendors_repo = HostedProviderVendorRepository(uow)
    async with uow:
        all_sources = await sources.all()
        names = [source.name for source in all_sources]
        states = await models_repo.states_for_providers(names)
        disabled_vendors = await vendors_repo.disabled_for_providers(names)
    return [
        _to_hosted_decision_provider(source, states, disabled_vendors.get(source.name, ())) for source in all_sources
    ]


async def get_hosted_decision_provider(
    uow: UnitOfWork, config: GatewayConfig, name: str
) -> HostedDecisionProvider | None:
    sources = HostedSources(config, HostedProviderRepository(uow), HostedProviderRegionRepository(uow))
    models_repo = HostedProviderModelRepository(uow)
    vendors_repo = HostedProviderVendorRepository(uow)
    async with uow:
        source = await sources.get(name)
        if source is None:
            return None
        states = await models_repo.states_for_providers([source.name])
        disabled_vendors = await vendors_repo.disabled_for_providers([source.name])
    return _to_hosted_decision_provider(source, states, disabled_vendors.get(source.name, ()))


async def refuse_unsafe_configured_endpoints(config: GatewayConfig) -> None:
    """Run at boot rather than at config load, because the gate resolves the host; a no-op unless
    OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS=false.
    """
    problems: list[str] = []
    for name, entry in config.hosted_provider_entries().items():
        if not entry.api_base:
            continue
        try:
            await validate_provider_api_base(entry.api_base)
        except UnsafeURLError as exc:
            problems.append(f"hosted_providers.{name}.api_base: {exc}")
    if problems:
        raise ValueError("; ".join(problems))
