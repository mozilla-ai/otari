"""The index answers on the dispatch path and must stay synchronous, so it is split from this build,
which reads the database, models.dev and discovery.
"""

import asyncio
import uuid
from collections.abc import Callable, Iterable, Mapping, Set
from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import REGION_SEPARATOR, GatewayConfig
from gateway.core.private_inference import PrivateInference, is_private_provider, private_route
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work_with_session
from gateway.log_config import logger
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.catalog import (
    Identities,
    ModelArchitecture,
    ModelReasoning,
    OfferingRow,
    OrganizationSelectors,
    apply_model_metadata,
    build_organization_selectors,
    build_selector_index,
    metadata_entry,
    resolve_catalog_offerings,
    set_selector_index,
)
from gateway.services.merged_catalog_service import (
    ALIAS_OWNED_BY,
    MergedCatalog,
    ModelObject,
    PrivateOffering,
    build_merged_catalog,
)
from gateway.services.model_catalog_service import ModelCatalogEntry
from gateway.services.model_identity import (
    ModelIdentity,
    OfferingSeed,
    group_offerings,
    identity_key,
    own_providers_for_vendor_slug,
    vendor_slug,
)
from gateway.services.pricing_service import (
    OverridePeriod,
    default_model_pricing,
    default_pricing_enabled,
    load_organization_override_index,
    normalize_effective_at,
    pricing_key_forms,
    resolve_organization_override,
)
from gateway.services.provider_kwargs import normalize_pricing_key
from gateway.services.providers import hosted_implementation
from gateway.services.tenancy.organization_model_access import (
    resolve_all_organizations_offered_keys,
    resolve_all_organizations_slug_providers,
    workspace_organizations,
)
from gateway.types.models_dev import ModelsDevCatalog


def split_offering_selector(obj: ModelObject) -> tuple[str, str]:
    instance, separator, model_id = obj.id.partition(":")
    if not separator:
        return obj.owned_by, obj.id
    return instance, model_id


def real_offerings(merged: MergedCatalog) -> list[ModelObject]:
    return sorted(
        (obj for obj in merged.models.values() if obj.owned_by != ALIAS_OWNED_BY and obj.pricing_source != "dynamic"),
        key=lambda obj: obj.id,
    )


def seed_for(
    config: GatewayConfig,
    catalog: ModelsDevCatalog | None,
    selector: str,
    instance: str,
    model_id: str,
    slug_providers: Mapping[str, str] | None = None,
) -> tuple[OfferingSeed, ModelCatalogEntry | None, str]:
    """slug_providers maps the organization's key slugs to their provider, since a slug is no
    configured instance.
    """
    provider_type = (slug_providers or {}).get(instance) or config.provider_instance_type(instance)
    metadata = metadata_entry(catalog, provider_type, model_id)
    seed = OfferingSeed(
        selector=selector,
        provider_type=provider_type,
        model_id=model_id,
        name=metadata.name if metadata else None,
        canonical_id=metadata.canonical_model_id if metadata else None,
    )
    return seed, metadata, provider_type


def offering_seed(
    config: GatewayConfig,
    catalog: ModelsDevCatalog | None,
    obj: ModelObject,
    slug_providers: Mapping[str, str] | None = None,
) -> tuple[OfferingSeed, ModelCatalogEntry | None, str, str, str]:
    instance, model_id = split_offering_selector(obj)
    seed, metadata, provider_type = seed_for(config, catalog, obj.id, instance, model_id, slug_providers)
    return seed, metadata, instance, model_id, provider_type


def answered_by_listing(model_id: str, aliases: Mapping[str, str]) -> bool:
    """A catalog id or routing policy is a row only the folded listing holds; a selector or alias
    resolves to its own entry.
    """
    return ":" not in model_id and model_id not in aliases


def models_by_identity(
    config: GatewayConfig,
    catalog: ModelsDevCatalog | None,
    listed: Iterable[ModelObject],
    *,
    organization_id: uuid.UUID | None = None,
    alias_targets: Set[str] = frozenset(),
    slug_providers: Mapping[str, str] | None = None,
    private_inference_allowed: bool = True,
    own_key_providers: Set[str] = frozenset(),
) -> list[ModelObject]:
    """Private offerings are served only through their relay, so they describe a row only if nothing
    else does and are listed in private_inference.
    """
    names: dict[str, ModelObject] = {}
    offerings: dict[str, ModelObject] = {}
    for obj in listed:
        if obj.owned_by == ALIAS_OWNED_BY or obj.pricing_source == "dynamic":
            names[obj.id] = obj
        else:
            offerings[obj.id] = obj
    seeded = {selector: offering_seed(config, catalog, offerings[selector], slug_providers) for selector in offerings}
    seeds = [seeded[selector][0] for selector in sorted(offerings)]
    private: dict[str, PrivateInference] = {}
    unreachable: set[str] = set()
    for selector, (_seed, _metadata, instance, model_id, provider_type) in seeded.items():
        implementation = offering_implementation(instance, provider_type)
        route = private_route(implementation, instance)
        if route is not None and private_inference_allowed and offerings[selector].pricing is not None:
            private[selector] = PrivateInference.of(implementation, route, model_id)
        elif is_private_provider(implementation):
            # Not for this caller, on an instance its relay does not serve, or unpriced, which the relay
            # refuses: no request of theirs reaches it.
            unreachable.add(selector)
    rows = dict(names)
    for identity in group_offerings(seeds).values():
        if identity.id in rows:
            continue
        members = set(identity.selectors) - unreachable
        if not members or all(normalize_pricing_key(config, selector) in alias_targets for selector in members):
            continue
        private_members = members & private.keys()
        if members - private_members:
            members -= private_members
        ranked = [
            selector
            for selector in resolve_catalog_offerings(identity.id, organization_id=organization_id)
            if selector in members
        ] or sorted(members, key=lambda selector: _cheapest_first(offerings[selector]))
        first = _read_under_slug(config, catalog, offerings[ranked[0]], organization_id, slug_providers)
        others = [offerings[selector] for selector in sorted(members - {ranked[0]})]
        reached = [_read_under_slug(config, catalog, obj, organization_id, slug_providers) for obj in others]
        row = first.model_copy(
            update={
                "id": identity.id,
                "owned_by": vendor_slug(identity.vendor) if identity.vendor else first.owned_by,
                "endpoints": list(described.endpoints) or None if (described := seeded[ranked[0]][1]) else None,
                **_limits_from_others(first, others),
                **_facts_from_others(first, reached),
                **_capabilities_from_others(first, reached),
            }
        )
        instance = seeded[ranked[0]][2]
        # Dispatch reads a configured instance's credential ahead of the organization's key.
        if ranked[0] not in private and instance in own_key_providers and instance not in config.providers:
            row = row.model_copy(update={"own_key": True})
        if any(getattr(row, field) is None for field in _DESCRIBED_FIELDS):
            row = _described_as_identity(catalog, row, identity)
        if private_members:
            row = row.model_copy(
                update={
                    "private_inference": [
                        PrivateOffering(
                            **private[selector].model_dump(), selector=selector, pricing=offerings[selector].pricing
                        )
                        for selector in sorted(private_members, key=lambda key: _cheapest_first(offerings[key]))
                    ],
                    "private_only": True if members == private_members else None,
                }
            )
        rows[identity.id] = row
    return [rows[model_id] for model_id in sorted(rows)]


_DESCRIBED_FIELDS = (
    "name",
    "type",
    "context_window",
    "max_output_tokens",
    "supported_parameters",
    "architecture",
    "reasoning",
    "description",
    "release_date",
    "knowledge_cutoff",
)

_entries_cache: tuple[ModelsDevCatalog, dict[str, list[tuple[str, str]]]] | None = None


def _entries_by_identity(catalog: ModelsDevCatalog) -> dict[str, list[tuple[str, str]]]:
    global _entries_cache
    if _entries_cache is not None and _entries_cache[0] is catalog:
        return _entries_cache[1]
    entries: dict[str, list[tuple[str, str]]] = {}
    for provider_type in sorted(catalog.providers):
        for model_id, model in catalog.providers[provider_type].models.items():
            entries.setdefault(identity_key(provider_type, model_id, model.name), []).append((provider_type, model_id))
    _entries_cache = (catalog, entries)
    return entries


def _described_as_identity(
    catalog: ModelsDevCatalog | None,
    row: ModelObject,
    identity: ModelIdentity,
) -> ModelObject:
    """An OpenAI-compatible endpoint's key is stored under openai, which models.dev lists none of
    its models under, so no offering read finds the model.
    """
    entries = _entries_by_identity(catalog).get(identity.key) if catalog is not None else None
    if not entries:
        return row
    own = own_providers_for_vendor_slug(vendor_slug(identity.vendor)) if identity.vendor else frozenset()
    provider_type, model_id = next((entry for entry in entries if entry[0] in own), entries[0])
    entry = metadata_entry(catalog, provider_type, model_id)
    if entry is None:
        return row
    described = _entry_fields(entry)
    update = {field: described[field] for field in _DESCRIBED_FIELDS if getattr(row, field) is None}
    if row.supported_parameters is not None and "reasoning" not in row.supported_parameters:
        update.pop("reasoning", None)
    window = row.context_window if row.context_window is not None else update.get("context_window")
    output = update.get("max_output_tokens")
    if window is not None and output is not None and output > window:
        update["max_output_tokens"] = window
    return row.model_copy(update=update)


def _entry_fields(entry: ModelCatalogEntry) -> dict[str, Any]:
    flags = (
        (entry.tool_call, ("tools", "tool_choice")),
        (entry.structured_output, ("response_format",)),
        (entry.reasoning, ("reasoning",)),
        (entry.temperature, ("temperature",)),
    )
    return {
        "name": entry.name,
        "type": entry.type,
        "context_window": entry.context_window,
        "max_output_tokens": entry.max_output_tokens,
        "supported_parameters": [parameter for flag, parameters in flags if flag for parameter in parameters],
        "architecture": ModelArchitecture(
            input_modalities=list(entry.input_modalities), output_modalities=list(entry.output_modalities)
        ),
        "reasoning": ModelReasoning.from_entry(entry) if entry.reasoning else None,
        "description": entry.description,
        "release_date": entry.release_date,
        "knowledge_cutoff": entry.knowledge_cutoff,
    }


def _read_under_slug(
    config: GatewayConfig,
    catalog: ModelsDevCatalog | None,
    obj: ModelObject,
    organization_id: uuid.UUID | None,
    slug_providers: Mapping[str, str] | None,
) -> ModelObject:
    """A key slug names no configured instance, so the metadata pass asked models.dev about the slug
    and got nothing; obj is copied, not changed.
    """
    resolved = (slug_providers or {}).get(obj.id.partition(":")[0])
    if resolved is None:
        return obj
    read = obj.model_copy()
    apply_model_metadata(config, catalog, read, organization_id=organization_id, provider_type=resolved)
    return read


def _limits_from_others(first: ModelObject, others: list[ModelObject]) -> dict[str, int]:
    """A self-hosted engine often knows its context length and is rarely tried first; the smallest
    is what every offering that reports one holds.
    """
    filled: dict[str, int] = {}
    contexts = [obj.context_window for obj in others if obj.context_window is not None]
    if first.context_window is None and contexts:
        filled["context_window"] = min(contexts)
    outputs = [obj.max_output_tokens for obj in others if obj.max_output_tokens is not None]
    if first.max_output_tokens is None and outputs:
        filled["max_output_tokens"] = min(outputs)
    window = filled.get("context_window", first.context_window)
    output = filled.get("max_output_tokens")
    if window is not None and output is not None and output > window:
        filled["max_output_tokens"] = window
    return filled


def _facts_from_others(first: ModelObject, others: list[ModelObject]) -> dict[str, str]:
    """The release date is the earliest any offering gives, so it does not move when routing
    reorders them.
    """
    filled: dict[str, str] = {}
    dates = [obj.release_date for obj in (first, *others) if obj.release_date]
    if dates:
        filled["release_date"] = min(dates)
    for field in ("description", "knowledge_cutoff"):
        if getattr(first, field) is None:
            value = next((getattr(obj, field) for obj in others if getattr(obj, field)), None)
            if value is not None:
                filled[field] = value
    return filled


def _capabilities_from_others(first: ModelObject, others: list[ModelObject]) -> dict[str, list[str]]:
    """None means nothing described the offering; an empty list is a report that it supports none of
    the parameters.
    """
    if first.supported_parameters is not None:
        return {}
    reported = next((obj.supported_parameters for obj in others if obj.supported_parameters is not None), None)
    return {} if reported is None else {"supported_parameters": reported}


def _cheapest_first(obj: ModelObject) -> tuple[bool, float, str]:
    rate = obj.pricing.input_price_per_million if obj.pricing is not None else None
    return (rate is None, 0.0 if rate is None else rate, obj.id)


def offering_implementation(instance: str, provider_type: str) -> str:
    """A hosted provider's seed names its instance and a region (tinfoil@us) its provider's, so
    privacy is decided on this return value.
    """
    if (implementation := hosted_implementation(instance)) is not None:
        return implementation
    base, separator, _slug = instance.rpartition(REGION_SEPARATOR)
    if separator and base:
        return hosted_implementation(base) or base
    return provider_type


def _row(seed: OfferingSeed, instance: str, input_rate: float | None) -> OfferingRow:
    return OfferingRow(
        selector=seed.selector,
        instance=instance,
        provider_type=seed.provider_type,
        input_rate=input_rate,
        private=is_private_provider(offering_implementation(instance, seed.provider_type)),
    )


def _identities(grouped: Iterable[ModelIdentity]) -> Identities:
    return {identity.id: (identity.key, identity.selectors) for identity in grouped}


def _names(grouped: Iterable[ModelIdentity]) -> dict[str, str]:
    return {identity.id: identity.name for identity in grouped}


def _organization_rate(
    overrides: dict[str, list[OverridePeriod]],
    selector: str,
    deployment_rate: float | None,
    *,
    provider: str,
    model_id: str,
    as_of: datetime,
) -> float | None:
    override = resolve_organization_override(overrides, pricing_key_forms(selector), as_of)
    if override is not None:
        return float(override.input_price_per_million)
    if deployment_rate is not None:
        return deployment_rate
    if not default_pricing_enabled():
        return None
    default = default_model_pricing(provider, model_id, as_of)
    return float(default.input_price_per_million) if default is not None else None


async def _organization_views(
    db: AsyncSession,
    config: GatewayConfig,
    catalog: ModelsDevCatalog | None,
    rows: list[OfferingRow],
    seeds: list[OfferingSeed],
) -> dict[uuid.UUID, OrganizationSelectors]:
    """Organization selectors join the deployment's before grouping so one identity folds both, re-
    rated at the organization's price.
    """
    offered = await resolve_all_organizations_offered_keys(db)
    if not offered:
        return {}
    slug_providers = await resolve_all_organizations_slug_providers(db)
    as_of = normalize_effective_at(None)
    deployment_rates = {row.selector: row.input_rate for row in rows}
    deployment_full = frozenset(deployment_rates)
    deployment_instance = {row.selector: row.instance for row in rows}
    by_selector = {seed.selector: seed for seed in seeds}
    views: dict[uuid.UUID, OrganizationSelectors] = {}
    for organization_id, keys in offered.items():
        own_seeds: list[tuple[OfferingSeed, str]] = []
        for selector in sorted(keys - deployment_full):
            instance, _separator, model_id = selector.partition(":")
            seed, _metadata, _provider_type = seed_for(
                config, catalog, selector, instance, model_id, slug_providers.get(organization_id)
            )
            own_seeds.append((seed, instance))
        # A key whose selector the deployment already prices is still this organization's offering.
        shared = [
            (by_selector[selector], deployment_instance[selector])
            for selector in sorted(keys & deployment_full)
            if selector in by_selector
        ]
        union = group_offerings([*seeds, *(seed for seed, _instance in own_seeds)])
        touched = {identity for identity in union.values() if any(selector in keys for selector in identity.selectors)}
        touched_selectors = {selector for identity in touched for selector in identity.selectors}
        overrides = await load_organization_override_index(
            db, organization_id, (key for selector in touched_selectors for key in pricing_key_forms(selector))
        )

        def rate(selector: str, instance: str, model_id: str) -> float | None:
            if selector not in touched_selectors:
                return deployment_rates.get(selector)
            return _organization_rate(
                overrides,
                selector,
                deployment_rates.get(selector),
                provider=instance,
                model_id=model_id,
                as_of=as_of,
            )

        deployment_rows = [
            OfferingRow(
                selector=row.selector,
                instance=row.instance,
                provider_type=row.provider_type,
                input_rate=rate(row.selector, row.instance, row.selector.partition(":")[2]),
                private=row.private,
            )
            for row in rows
        ]
        organization_rows = [
            _row(seed, instance, rate(seed.selector, instance, seed.model_id))
            for seed, instance in (*own_seeds, *shared)
        ]
        views[organization_id] = build_organization_selectors(
            deployment_rows, organization_rows, _identities(union.values()), _names(union.values())
        )
    return views


# Builds overlap, so each publishes only if no later-started build has, and an older snapshot never
# replaces a newer index.
_builds_started = 0
_build_published = 0


async def rebuild_selector_index(
    db: AsyncSession, config: GatewayConfig, *, model_provider: ModelProviderPort | None = None, fetch: bool = False
) -> None:
    """The deployment's view is the master key's, with no organization's own offerings, so what a
    catalog id resolves to must not depend on who asks.
    """
    global _builds_started, _build_published
    _builds_started += 1
    build = _builds_started
    merged = await build_merged_catalog(
        db,
        config,
        auth=(None, True),
        session_identity=None,
        cached_only=not fetch,
        model_provider=model_provider,
        include_offered=False,
        # Indexed by real offering, so an aliased model keeps its selectors.
        withhold_alias_targets=False,
    )
    catalog = merged.models_dev
    rows: list[OfferingRow] = []
    seeds: list[OfferingSeed] = []
    for obj in real_offerings(merged):
        seed, _metadata, instance, _model_id, _provider_type = offering_seed(config, catalog, obj)
        seeds.append(seed)
        rows.append(_row(seed, instance, obj.pricing.input_price_per_million if obj.pricing is not None else None))
    grouped = group_offerings(seeds).values()
    identities = _identities(grouped)
    organizations = await _organization_views(db, config, catalog, rows, seeds)
    workspace_organization = await workspace_organizations(db, organizations) if organizations else {}
    if build < _build_published:
        return
    _build_published = build
    set_selector_index(
        build_selector_index(
            rows,
            identities,
            organizations=organizations,
            workspace_organization=workspace_organization,
            names=_names(grouped),
        )
    )


SELECTOR_INDEX_INTERVAL_SECONDS = 60.0


async def run_selector_index_refresher(
    config: GatewayConfig,
    resolve_model_provider: Callable[[AsyncSession, UnitOfWork], ModelProviderPort] | None = None,
    interval: float | None = None,
) -> None:
    """Rebuilt on a short fixed interval, so a writer nothing hooks lags at most a minute; hosted-
    provider routes also rebuild after their write commits.
    """
    while True:
        try:
            async with create_unit_of_work_with_session() as (session, uow):
                model_provider = None if resolve_model_provider is None else resolve_model_provider(session, uow)
                await rebuild_selector_index(session, config, model_provider=model_provider)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("catalog selector index rebuild failed; retrying on the next tick", exc_info=True)
        await asyncio.sleep(interval if interval is not None else SELECTOR_INDEX_INTERVAL_SECONDS)
