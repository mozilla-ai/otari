"""How an OpenRouter model id reads in Otari. Pure."""

from collections.abc import Sequence

from gateway.schemas.account_import import ModelChange, ModelTranslation
from gateway.services.catalog import metadata_entry
from gateway.services.model_identity import clean_model_id, identity_key, normalize, strip_serving_path
from gateway.types.models_dev import ModelsDevCatalog

OPENROUTER = "openrouter"

# OpenRouter's documented suffixes. A model id carries at most one catalog variant and any
# number of routing variants, in any order. Each names how OpenRouter picks an endpoint, which
# Otari does not do the same way, so every one is dropped.
_ROUTING_VARIANTS = frozenset({"nitro", "floor", "exacto", "online"})
_CATALOG_VARIANTS = frozenset({"batch", "thinking", "extended"})
_FREE = "free"


def translate_model_id(source_id: str) -> ModelTranslation:
    """The id Otari reaches for ``source_id``, and what changed on the way."""
    if source_id.startswith("@preset/"):
        return ModelTranslation(before=source_id, after=source_id, change="preset_unsupported")
    if source_id.startswith("openrouter/"):
        return ModelTranslation(before=source_id, after=source_id, change="router_unsupported")
    if source_id.startswith("~"):
        return ModelTranslation(before=source_id, after=source_id, change="latest_alias")
    base, *suffixes = source_id.split(":")
    known = _ROUTING_VARIANTS | _CATALOG_VARIANTS | {_FREE}
    if not suffixes or not all(suffix in known for suffix in suffixes):
        return ModelTranslation(before=source_id, after=source_id, change="none")
    change: ModelChange = "free_to_paid" if _FREE in suffixes else "variant_dropped"
    return ModelTranslation(before=source_id, after=base, change=change)


def _model_keys(catalog: ModelsDevCatalog | None, provider: str, model_id: str) -> tuple[str | None, set[str]]:
    """Who makes one model id, when it says, and what it is known by: its cleaned id and catalog identity.

    The maker is the one the shared identity logic reads from an org segment or a dotted prefix, else the org
    segment left once a serving path (a Fireworks ``accounts/.../models/``) is stripped.
    """
    cleaned = clean_model_id(model_id)
    org = strip_serving_path(model_id).rpartition("/")[0].rpartition("/")[2]
    vendor = (cleaned.vendor_hint or org or "").lower() or None
    entry = metadata_entry(catalog, provider, model_id)
    return vendor, {normalize(cleaned.model), identity_key(provider, model_id, entry.name if entry else None)}


def match_allowed_models(
    catalog: ModelsDevCatalog | None, provider: str, allowed: Sequence[str], listed: Sequence[str]
) -> list[str]:
    """The models ``provider`` lists that are one of ``allowed``, OpenRouter's ids, in the provider's own ids.

    A listed id that names its maker matches only an allowed id of the same maker, so two makers' models
    sharing a name stay apart; one that names none matches only when every allowed id of that name has one
    maker. An allowed model nothing listed matches is left out, so the result never reaches more than
    ``allowed`` did.
    """
    wanted: set[tuple[str | None, str]] = set()
    for model in allowed:
        vendor, keys = _model_keys(catalog, OPENROUTER, model)
        wanted |= {(vendor, key) for key in keys}

    def _allowed(model: str) -> bool:
        vendor, keys = _model_keys(catalog, provider, model)
        if vendor is not None:
            return any((vendor, key) in wanted for key in keys)
        return len({maker for maker, key in wanted if key in keys}) == 1

    return [model for model in listed if _allowed(model)]
