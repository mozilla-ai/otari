"""The vendor switch sits above each model's own switch, so turning a vendor back on restores every
model to the setting it had.
"""

from collections.abc import Iterable

from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.model_identity import identity_key, infer_vendor, vendor_publishing_on
from gateway.services.providers._hosted_offers import OTARI_IMPLEMENTATION

OTHER_VENDOR = "Other"
"""Where a model whose vendor nothing names is listed."""


def vendor_of(implementation: str, model: str, *, catalog_only: bool = False) -> str:
    """Another Otari names a model ``vendor/model`` under models.dev's own provider key for that
    vendor, so its entry is read there.
    """
    catalog = cached_models_dev_catalog()
    provider_type, model_id = implementation, model
    if implementation == OTARI_IMPLEMENTATION:
        vendor, separator, name = model.partition("/")
        if separator:
            provider_type, model_id = vendor, name
    entry = catalog.model_for(provider_type, model_id) if catalog is not None else None
    display = entry.name if entry is not None else None
    canonical = entry.canonical_model_id if entry is not None else None
    key = identity_key(provider_type, model_id, display)
    inferred = infer_vendor(model, key, canonical)
    if inferred:
        return inferred
    if catalog_only:
        return OTHER_VENDOR
    org, separator, _ = model.partition("/")
    if separator and org:
        return org
    return vendor_publishing_on(provider_type) or OTHER_VENDOR


def filter_vendor_of(implementation: str, model: str) -> str:
    """The maker a provider filter judges the model by."""
    return vendor_of(implementation, model, catalog_only=True)


def vendors_of(implementation: str, models: Iterable[str]) -> dict[str, str]:
    return {model: vendor_of(implementation, model) for model in models}
