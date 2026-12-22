"""Project organization access rules onto the grouped model catalog."""

import uuid
from collections.abc import Awaitable, Callable, Collection, Container, Iterable
from typing import Protocol

from gateway.repositories.providers import StoredProviderFilter
from gateway.schemas.catalog import (
    CatalogCredential,
    ProviderFilterOption,
    ProviderFilterPreview,
    ProviderFilterPreviewRequest,
    ProviderFilterSource,
    VendorFilterOption,
)
from gateway.services.model_identity import ModelIdentity
from gateway.services.providers._hosted_vendors import OTHER_VENDOR
from gateway.services.providers._workspace_hosted_access import (
    filter_names_of,
    org_provider_filter,
    provider_filter_admits_provider,
    provider_filter_admits_vendor,
    provider_filters_suspended,
    trial_provider_filter,
    workspace_provider_filters,
)
from gateway.types.filter_level import FilterLevel


class FilterOffering(Protocol):
    provider: str
    provider_type: str
    credential: CatalogCredential


async def unfiltered_catalog[T](load: Callable[[], Awaitable[T]], *levels: FilterLevel) -> T:
    with provider_filters_suspended(*levels):
        return await load()


async def catalog_before_filters[T](
    load: Callable[[], Awaitable[T]],
    workspace_id: uuid.UUID | None,
    organization_id: Callable[[], Awaitable[uuid.UUID]],
) -> T | None:
    if not workspace_provider_filters(workspace_id) and org_provider_filter(await organization_id()) is None:
        return None
    return await unfiltered_catalog(load)


def catalog_identity(
    model_id: str, visible: Collection[ModelIdentity], all_models: Collection[ModelIdentity] | None
) -> ModelIdentity | None:
    if all_models is not None:
        original = next((model for model in all_models if model.id == model_id), None)
        if original is not None:
            return original
    named = next((model for model in visible if model.id == model_id), None)
    if named is None or all_models is None:
        return named
    # Removing offerings can change the name under which a model groups.
    selectors = set(named.selectors)
    return next((model for model in all_models if selectors.intersection(model.selectors)), None)


def split_by_filters(
    available: Container[str], identities: Iterable[ModelIdentity]
) -> tuple[list[ModelIdentity], list[ModelIdentity]]:
    """The unfiltered catalog's models, split by whether the filters leave any offering of each.

    Matched by offering rather than by id: a model left fewer offerings may group under another
    name, and is still the same model.
    """
    kept: list[ModelIdentity] = []
    hidden: list[ModelIdentity] = []
    for identity in identities:
        (kept if any(selector in available for selector in identity.selectors) else hidden).append(identity)
    return kept, hidden


def preview_filters(
    body: ProviderFilterPreviewRequest,
    identities: Collection[ModelIdentity],
    key_names: dict[str, str | None],
    slug_providers: dict[str, str],
    offering_for: Callable[[str], FilterOffering],
    display_name: Callable[[str, str], str],
    maker_of: Callable[[str, str], str],
    baseline: StoredProviderFilter | None = None,
    reachable: Container[str] | None = None,
) -> ProviderFilterPreview:
    """``baseline`` is the filter the draft sits inside, and ``reachable`` the selectors its
    workspace can call at all. Counts are what both leave; every option is still listed.
    """
    trial = trial_provider_filter(
        allowed_providers=body.allowed_providers,
        blocked_providers=body.blocked_providers,
        allowed_vendors=body.allowed_vendors,
        blocked_vendors=body.blocked_vendors,
    )

    def admits(stored: StoredProviderFilter, names: tuple[str, ...], vendor: str) -> bool:
        return provider_filter_admits_provider(stored, *names) and provider_filter_admits_vendor(stored, vendor)

    providers: dict[str, tuple[str, set[ProviderFilterSource], set[str]]] = {}
    vendors: dict[str, set[str]] = {}
    kept = 0
    total = 0
    for identity in identities:
        vendor = identity.vendor or OTHER_VENDOR
        offered = False
        left = False
        admitted = False
        for selector in identity.selectors:
            offering = offering_for(selector)
            names, source = _filter_names_of(offering, slug_providers)
            name = names[0]
            # A price set for a provider type lists it even where no key answers to it.
            if source is ProviderFilterSource.OWN_KEY and offering.provider not in key_names:
                continue
            offered = True
            key_name = key_names.get(offering.provider) if source is ProviderFilterSource.OWN_KEY else None
            display = key_name or display_name(name, offering.provider_type)
            entry = providers.setdefault(name, (display, set(), set()))
            entry[1].add(source)
            if reachable is not None and selector not in reachable:
                continue
            # Dispatch judges each offering by its own maker, which can differ from its group's.
            maker = maker_of(offering.provider_type, selector.split(":", 1)[-1])
            if baseline is not None and not admits(baseline, names, maker):
                continue
            left = True
            entry[2].add(identity.id)
            admitted = admitted or admits(trial, names, maker)
        if offered:
            models = vendors.setdefault(vendor, set())
            if left:
                models.add(identity.id)
        total += left
        kept += admitted
    return ProviderFilterPreview(
        total_models=total,
        kept_models=kept,
        providers=[
            ProviderFilterOption(
                name=name,
                provider_type=slug_providers.get(name),
                display_name=display,
                sources=sorted(sources),
                model_count=len(models),
            )
            for name, (display, sources, models) in sorted(providers.items(), key=lambda item: item[1][0].lower())
        ],
        vendors=[
            VendorFilterOption(name=name, model_count=len(models))
            for name, models in sorted(vendors.items(), key=lambda item: item[0].lower())
        ],
    )


def _filter_names_of(
    offering: FilterOffering, slug_providers: dict[str, str]
) -> tuple[tuple[str, ...], ProviderFilterSource]:
    """The names a list matches the offering by, the one its option stores first."""
    if offering.credential is CatalogCredential.ORGANIZATION:
        return filter_names_of(offering.provider, slug_providers.get(offering.provider)), ProviderFilterSource.OWN_KEY
    source = (
        ProviderFilterSource.HOSTED
        if offering.credential is CatalogCredential.HOSTED
        else ProviderFilterSource.CONFIGURED
    )
    return filter_names_of(offering.provider), source
