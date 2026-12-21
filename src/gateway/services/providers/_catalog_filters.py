"""Project organization access rules onto the grouped model catalog."""

from collections.abc import Callable, Collection, Container, Iterable
from typing import Protocol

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
    provider_filter_admits_provider,
    provider_filter_admits_vendor,
    trial_provider_filter,
)


class FilterOffering(Protocol):
    provider: str
    provider_type: str
    credential: CatalogCredential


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


def widest_identity(identities: Iterable[ModelIdentity], identity: ModelIdentity) -> ModelIdentity | None:
    selectors = set(identity.selectors)
    return next((wide for wide in identities if selectors & set(wide.selectors)), None)


def preview_filters(
    body: ProviderFilterPreviewRequest,
    identities: Collection[ModelIdentity],
    key_names: dict[str, str | None],
    slug_providers: dict[str, str],
    offering_for: Callable[[str], FilterOffering],
    display_name: Callable[[str, str], str],
) -> ProviderFilterPreview:
    trial = trial_provider_filter(
        allowed_providers=body.allowed_providers,
        blocked_providers=body.blocked_providers,
        allowed_vendors=body.allowed_vendors,
        blocked_vendors=body.blocked_vendors,
    )
    providers: dict[str, tuple[str, set[ProviderFilterSource], set[str]]] = {}
    vendors: dict[str, set[str]] = {}
    kept = 0
    for identity in identities:
        vendor = identity.vendor or OTHER_VENDOR
        vendors.setdefault(vendor, set()).add(identity.id)
        admitted = False
        for selector in identity.selectors:
            offering = offering_for(selector)
            names, source = _filter_names_of(offering, slug_providers)
            name = names[0]
            # A price set for a provider type lists it even where no key answers to it.
            is_keyless = source is ProviderFilterSource.OWN_KEY and offering.provider not in key_names
            if not is_keyless:
                key_name = key_names.get(offering.provider) if source is ProviderFilterSource.OWN_KEY else None
                display = key_name or display_name(name, offering.provider_type)
                entry = providers.setdefault(name, (display, set(), set()))
                entry[1].add(source)
                entry[2].add(identity.id)
            admitted = admitted or (
                provider_filter_admits_provider(trial, *names) and provider_filter_admits_vendor(trial, vendor)
            )
        kept += admitted
    return ProviderFilterPreview(
        total_models=len(identities),
        kept_models=kept,
        providers=[
            ProviderFilterOption(name=name, display_name=display, sources=sorted(sources), model_count=len(models))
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
