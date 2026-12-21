"""The viewer's organization comes from the session or the API key's workspace, never a header, so
shown prices match settlement.
"""

import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    HostedProviderServiceDep,
    ModelProviderPortDep,
    OrganizationServiceDep,
    OrgProviderKeyServiceDep,
    UsageServiceDep,
    get_config,
    get_db,
    get_session_identity,
    require_deployment_operator,
    verify_catalog_reader_or_public,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import private_inference_allowed
from gateway.core.config import HOSTED_OFFERING_INSTANCE, GatewayConfig
from gateway.core.metered_pricing import effective_rates
from gateway.core.private_inference import PrivateInference, is_private_provider, private_route
from gateway.models.api_keys import APIKey
from gateway.models.pricing import PriceSource, PricingSnapshot
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.schemas.catalog import (
    CatalogCapabilities,
    CatalogFacets,
    CatalogModelSummary,
    CatalogProviderDetail,
    CatalogProviderModel,
    CatalogProvidersResponse,
    CatalogProviderSummary,
    CatalogQuery,
    ModelMetadataOverrideRequest,
)
from gateway.schemas.providers import MAX_FILTER_NAMES, filter_names
from gateway.services.catalog import (
    ModelMetadataOverrideService,
    ModelType,
    catalog_model_type,
    common_price_unit,
    current_selector_index,
    model_selector_for_slug,
    query_catalog,
    short_selector_for,
)
from gateway.services.merged_catalog_service import (
    MergedCatalog,
    ModelPricingInfo,
    build_real_model_catalog,
    served_on_deployment_key,
    viewer_data_locations,
    viewer_organization,
    viewer_price,
    viewer_reads_usage,
    viewer_zero_data_retention,
)
from gateway.services.model_catalog_service import ModelCatalogEntry
from gateway.services.model_identity import (
    ModelIdentity,
    OfferingSeed,
    clean_model_id,
    group_offerings,
    identity_key,
)
from gateway.services.pricing_refresh_service import MODELS_DEV_SOURCE
from gateway.services.pricing_service import (
    default_pricing_enabled,
    load_organization_override_index,
    normalize_effective_at,
    pricing_key_forms,
)
from gateway.services.providers import (
    OTHER_VENDOR,
    HostedProviderService,
    filter_names_of,
    org_provider_filter,
    provider_filter_admits_provider,
    provider_filter_admits_vendor,
    provider_filters_suspended,
    trial_provider_filter,
    workspace_provider_filter,
)
from gateway.services.selector_index_service import (
    offering_implementation,
    offering_seed,
    real_offerings,
    rebuild_selector_index,
)
from gateway.services.tenancy import OrganizationService, OrgProviderKeyService
from gateway.services.usage_and_telemetry import OfferingSpeed, UsageService
from gateway.types.model_endpoint import ModelEndpoint
from gateway.types.models_dev import ModelsDevCatalog, models_dev_provider_id

router = APIRouter(
    prefix="/catalog",
    tags=["catalog"],
    dependencies=[Depends(verify_catalog_reader_or_public)],
)
operator_router = APIRouter(
    prefix="/catalog",
    tags=["catalog"],
    dependencies=[Depends(require_deployment_operator)],
)

CatalogCaller = tuple[APIKey | None, bool] | None


class CatalogCredential(StrEnum):
    """Whose key serves a catalog offering, which also says who may price it."""

    DEPLOYMENT = "deployment"
    ORGANIZATION = "organization"
    HOSTED = "hosted"


class OfferingSpeedInfo(BaseModel):
    """How fast one offering answered the viewer's organization over the last 7 days.

    Read from the organization's own requests, so it describes that traffic rather
    than the provider in general: an offering that served the long prompts looks
    slower. Only a request a routing plan's first candidate served counts, and
    only one that ran no gateway tool.
    """

    ttft_samples: int = Field(description="Streamed requests the time to first token is read from.")
    ttft_ms_p50: int | None = Field(
        description="Median milliseconds to the first token. Null on fewer than 20 streamed requests."
    )
    ttft_ms_p95: int | None = Field(
        description="The 95th percentile of milliseconds to the first token, rounded: the slow tail."
    )
    throughput_samples: int = Field(
        description="Requests the throughput is read from: those with 20 or more output tokens."
    )
    output_tokens_per_second_p50: float | None = Field(
        description=(
            "Median output tokens per second over the whole request, time to first token included, as "
            "OpenRouter measures it. Null on fewer than 20 measured requests."
        )
    )
    output_tokens_per_second_p95: float | None = Field(
        description="The 5th percentile of output tokens per second: the slow tail."
    )

    @classmethod
    def of(cls, speed: OfferingSpeed) -> "OfferingSpeedInfo":
        return cls(
            ttft_samples=speed.ttft_samples,
            ttft_ms_p50=speed.ttft_ms_p50,
            ttft_ms_p95=speed.ttft_ms_p95,
            throughput_samples=speed.throughput_samples,
            output_tokens_per_second_p50=speed.output_tokens_per_second_p50,
            output_tokens_per_second_p95=speed.output_tokens_per_second_p95,
        )


def _metadata_override(
    selector: str, credential: CatalogCredential, organization_id: uuid.UUID | None
) -> ModelMetadataOverrideRequest | None:
    owner = organization_id if credential is CatalogCredential.ORGANIZATION else None
    override = ModelMetadataOverrideService.current(selector, owner)
    return ModelMetadataOverrideRequest.model_validate(asdict(override)) if override is not None else None


class CatalogOffering(BaseModel):
    """One way this deployment can call a model: a selector on a provider."""

    selector: str = Field(description="What to send as `model`, in `instance:model` form.")
    short_selector: str | None = Field(
        default=None,
        description=(
            "The pinned spelling the gateway also accepts for this offering: the instance with the model's catalog "
            "id (`fireworks:openai/gpt-oss-120b`), which pins the instance and reaches the model's best offering "
            "on it. Null for another build on the same instance, or until the gateway has indexed the catalog."
        ),
    )
    provider: str = Field(description="The provider instance the selector names.")
    provider_type: str = Field(description="The any-llm implementation behind the instance.")
    credential: CatalogCredential = Field(
        description=(
            "Whose key serves it: `deployment` for a `providers:` instance the operator configured, "
            "`hosted` for a provider the deployment pays for in any workspace of the viewer's organization, "
            "`organization` for one on the organization's own key, which it may set its own rate for. "
            "A workspace can still call a `hosted` provider with the organization's own key."
        ),
    )
    discovered: bool = Field(description="Whether the provider itself reported this model.")
    zero_data_retention: bool = Field(
        default=False,
        description=(
            "Whether whoever holds the serving key declared that the provider keeps no prompt or completion data: "
            "the operator for a `hosted` offering, the organization for one on its own keys, where every usable "
            "key of the provider must declare it. A declaration, not something the gateway can verify."
        ),
    )
    data_locations: list[str] = Field(
        default_factory=list,
        description=(
            "Where a `hosted` offering's provider keeps request data, one entry per place it may serve from, "
            "distinct and sorted; empty where it declares none and for every other offering."
        ),
    )
    private_inference: PrivateInference | None = Field(
        default=None,
        description=(
            "Set where the provider serves the model inside attested enclaves: the client calls the `relay` with the "
            "request encrypted for the enclave, Otari cannot read it, and a plain request never reaches it. Whether "
            "a workspace may use it is its organization's private inference setting."
        ),
    )
    context_window: int | None = None
    max_output_tokens: int | None = None
    metadata_override: ModelMetadataOverrideRequest | None = Field(
        default=None,
        description=(
            "What whoever holds the serving key set in place of the server's and models.dev's word: the "
            "organization for an `organization` offering, the operator otherwise. Null when nothing is set."
        ),
    )
    quantization: str | None = Field(default=None, description="From the provider's id, when it names one.")
    pricing: ModelPricingInfo | None = None
    price_source: PriceSource | None = Field(
        default=None,
        description=(
            "Which price list `pricing` came from, for this viewer: the organization's own override, the "
            "deployment's stored row, or the models.dev defaults. Null when nothing prices it."
        ),
    )
    price_reference: str | None = Field(
        default=None,
        description="For a default, the `models.dev:<provider>/<model>` entry that matched; the selector otherwise.",
    )
    metadata_input_price_per_million: float | None = Field(
        default=None,
        description=(
            "What the live models.dev catalog lists this provider charging. The default is billed from the "
            "accepted models.dev snapshot, which can lag the live catalog, so a difference means a price "
            "update is waiting for review."
        ),
    )
    metadata_output_price_per_million: float | None = None
    endpoints: list[ModelEndpoint] = Field(
        default_factory=list,
        description=(
            "The Otari routes its models.dev protocols map to, below the API base, in models.dev's order. "
            "`/decisions` and `/systemone` take only a `decision_providers` selector, not this one. "
            "Empty when not known: models.dev has no entry for the offering, or names no protocol Otari serves."
        ),
    )
    speed_7d: OfferingSpeedInfo | None = None
    provider_filtered: bool = Field(
        default=False,
        description=(
            "Whether the organization's provider or model maker filters exclude this offering. A filtered "
            "offering is listed so the page can say why it is not used, and never serves."
        ),
    )


class CatalogElsewhere(BaseModel):
    """A provider models.dev lists for this model that this deployment has not configured."""

    provider_type: str
    name: str


class CatalogModelDetail(CatalogModelSummary):
    """One model with everything the detail page shows."""

    default_pricing: bool = Field(
        description="Whether an unpriced model is metered at the models.dev default.",
    )
    offerings: list[CatalogOffering]
    also_available_from: list[CatalogElsewhere]
    hidden_by_provider_filters: bool = Field(
        default=False,
        description=(
            "Whether the organization's filters exclude every offering, so it cannot call the model. The prices "
            "are then every offering's."
        ),
    )


class CatalogResponse(BaseModel):
    """The grouped catalog, and the facts a reader needs to interpret its prices."""

    default_pricing: bool = Field(description="Whether an unpriced model is metered at the models.dev default.")
    defaults_as_of: datetime | None = Field(
        description="When the accepted models.dev snapshot, which the defaults are billed from, was taken. "
        "Null while the bundled snapshot serves.",
    )
    metadata_available: bool = Field(
        description="False when models.dev could not be read; descriptions are then absent."
    )
    count: int = Field(description="Models matching all filters before paging.")
    models: list[CatalogModelSummary]
    facets: CatalogFacets | None = Field(default=None, description="Present when include_facets is requested.")
    hidden_by_provider_filters: int = Field(
        default=0,
        description=(
            "How many models the organization's provider and model maker filters hide, before the request's own "
            "filters. Zero where it sets none."
        ),
    )


@dataclass
class _Offering:
    wire: CatalogOffering
    metadata: ModelCatalogEntry | None
    model_id: str
    """The provider's own id, which a usage row carries beside the instance."""
    type: ModelType | None
    """The kind the provider's listing or models.dev gives this offering."""


async def _defaults_as_of(db: AsyncSession) -> datetime | None:
    stmt = select(PricingSnapshot.updated_at).where(PricingSnapshot.source == MODELS_DEV_SOURCE)
    taken = (await db.execute(stmt)).scalar_one_or_none()
    return normalize_effective_at(taken) if taken is not None else None


@dataclass
class _Grouped:
    identities: dict[str, ModelIdentity]
    offerings: dict[str, _Offering]
    """By selector."""
    catalog: ModelsDevCatalog | None
    configured_types: set[str]
    organization_id: uuid.UUID | None
    """Whose overrides priced the offerings; None for a visitor."""


class SelectorIndexResponse(BaseModel):
    """What the rebuilt index knows."""

    offerings: int = Field(description="Selectors the deployment serves.")
    pinned_selectors: int = Field(description="Pinned spellings, one per instance a model is offered on.")
    models: int = Field(description="Slugs that resolve to an offering.")


@operator_router.post("/selectors/refresh", response_model=SelectorIndexResponse)
async def refresh_selector_index(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    model_provider: ModelProviderPortDep,
) -> SelectorIndexResponse:
    """Re-index the short spellings now, rather than on the refresher's next tick."""
    await rebuild_selector_index(db, config, model_provider=model_provider, fetch=True)
    index = current_selector_index()
    return SelectorIndexResponse(
        offerings=len(index.full), pinned_selectors=len(index.pinned), models=len(index.models)
    )


async def _group(
    db: AsyncSession,
    config: GatewayConfig,
    merged: MergedCatalog,
    *,
    caller: CatalogCaller,
    session_identity: TenancyUser | None,
    hosted_providers: HostedProviderService,
    org_provider_keys: OrgProviderKeyService,
    organizations: OrganizationService,
    workspace_id: uuid.UUID | None = None,
) -> _Grouped:
    catalog = merged.models_dev
    now = normalize_effective_at(None)
    real = real_offerings(merged)

    organization_id = await viewer_organization(db, caller, session_identity)
    overrides = (
        await load_organization_override_index(
            db, organization_id, (key for obj in real for key in pricing_key_forms(obj.id))
        )
        if organization_id is not None
        else {}
    )
    configured_types = {models_dev_provider_id(config.provider_instance_type(i)) for i in config.providers}
    zero_retention = await viewer_zero_data_retention(hosted_providers, org_provider_keys, organization_id)
    narrowing_workspace = (
        workspace_id if session_identity is not None else (caller[0].workspace_id if caller and caller[0] else None)
    )
    hosted_locations = await viewer_data_locations(hosted_providers, organization_id, narrowing_workspace)
    slug_providers = await org_provider_keys.slug_providers(organization_id) if organization_id is not None else {}
    private_allowed = await private_inference_allowed(db, organizations, caller, session_identity, workspace_id)
    seeds: list[OfferingSeed] = []
    offerings: dict[str, _Offering] = {}
    for obj in real:
        seed, metadata, instance, model_id, provider_type = offering_seed(config, catalog, obj, slug_providers)
        implementation = offering_implementation(instance, provider_type)
        route = private_route(implementation, instance)
        if is_private_provider(implementation) and (route is None or not private_allowed):
            continue
        credential = _get_credential(
            config,
            instance,
            hosted=obj.deployment_managed or served_on_deployment_key(merged.deployment_key_models, obj.id),
        )
        declared = zero_retention.declared(instance, credential.value)
        seeds.append(seed)

        pricing, source, reference = viewer_price(obj, overrides, instance=instance, model_id=model_id, as_of=now)

        offerings[obj.id] = _Offering(
            wire=CatalogOffering(
                selector=obj.id,
                short_selector=short_selector_for(obj.id, organization_id=organization_id),
                provider=instance,
                provider_type=provider_type,
                credential=credential,
                discovered=obj.id in merged.discovered_keys,
                zero_data_retention=declared,
                data_locations=hosted_locations.of(instance, credential.value),
                private_inference=None if route is None else PrivateInference.of(implementation, route, model_id),
                context_window=obj.context_window,
                max_output_tokens=obj.max_output_tokens,
                metadata_override=_metadata_override(obj.id, credential, organization_id),
                quantization=clean_model_id(model_id).quantization,
                pricing=pricing,
                price_source=source,
                price_reference=reference,
                metadata_input_price_per_million=metadata.cost_input if metadata else None,
                metadata_output_price_per_million=metadata.cost_output if metadata else None,
                endpoints=list(metadata.endpoints) if metadata else [],
            ),
            metadata=metadata,
            model_id=model_id,
            type=obj.type,
        )

    return _Grouped(
        identities=group_offerings(seeds),
        offerings=offerings,
        catalog=catalog,
        configured_types=configured_types,
        organization_id=organization_id,
    )


async def _with_speed(
    grouped: _Grouped,
    members: list[_Offering],
    caller: CatalogCaller,
    *,
    usage_service: UsageService,
    organizations: OrganizationService,
) -> list[CatalogOffering]:
    """Queried for these selectors alone: a usage row is matched on two unindexed columns."""
    if grouped.organization_id is None or not viewer_reads_usage(caller):
        return [member.wire for member in members]
    offerings = [(member.wire.selector, member.wire.provider, member.model_id) for member in members]
    speed = await usage_service.offering_speed(
        workspace_ids=await organizations.get_workspace_ids_in_organization(grouped.organization_id),
        offerings=offerings,
    )
    return [
        member.wire.model_copy(
            update={"speed_7d": OfferingSpeedInfo.of(found) if (found := speed.get(member.wire.selector)) else None}
        )
        for member in members
    ]


def _get_credential(config: GatewayConfig, instance: str, *, hosted: bool) -> CatalogCredential:
    if instance == HOSTED_OFFERING_INSTANCE:
        return CatalogCredential.HOSTED
    if instance in config.providers:
        return CatalogCredential.DEPLOYMENT
    return CatalogCredential.HOSTED if hosted else CatalogCredential.ORGANIZATION


def _first(values: Iterable[str | None]) -> str | None:
    return next((value for value in values if value), None)


def _rates_at_context(pricing: ModelPricingInfo, at_context: int | None) -> tuple[float, float]:
    if at_context is None:
        return (pricing.input_price_per_million, pricing.output_price_per_million)
    tiers = [tier if isinstance(tier, dict) else tier.model_dump() for tier in pricing.pricing_tiers]
    rates = effective_rates(pricing.model_copy(update={"pricing_tiers": tiers}), at_context)
    return (float(rates.input_price_per_million), float(rates.output_price_per_million))


def _summary(
    identity: ModelIdentity,
    members: list[_Offering],
    at_context: int | None = None,
    *,
    organization_id: uuid.UUID | None = None,
    described_by: list[_Offering] | None = None,
) -> CatalogModelSummary:
    """``described_by`` is every offering of the model where filters leave ``members`` fewer: what
    the model is does not change with who may serve it, only its prices and providers do.
    """
    about = described_by or members
    described = [member.metadata for member in about if member.metadata is not None]
    priced = [member.wire.pricing for member in members if member.wire.pricing is not None]
    price_unit = common_price_unit(pricing.unit for pricing in priced)
    rates = [_rates_at_context(pricing, at_context) for pricing in priced] if price_unit else []
    winners = [entry for entry in described if entry.name and entry.name.rsplit("/", 1)[-1] == identity.name]
    contexts = [member.wire.context_window for member in about if member.wire.context_window is not None]
    outputs = [member.wire.max_output_tokens for member in about if member.wire.max_output_tokens is not None]
    resolves_to = model_selector_for_slug(identity.id, organization_id=organization_id)
    return CatalogModelSummary(
        id=identity.id,
        selector=identity.id if resolves_to is not None else None,
        resolves_to=resolves_to,
        name=identity.name,
        vendor=identity.vendor,
        description=_first(entry.description for entry in [*winners, *described]),
        family=_first(entry.family for entry in described),
        type=catalog_model_type([(member.wire.provider_type, member.type) for member in about], identity.vendor),
        capabilities=CatalogCapabilities(
            reasoning=any(entry.reasoning for entry in described),
            tool_call=any(entry.tool_call for entry in described),
            structured_output=any(entry.structured_output for entry in described),
            attachment=any(entry.attachment for entry in described),
            temperature=any(entry.temperature for entry in described),
        ),
        input_modalities=sorted({modality for entry in described for modality in entry.input_modalities}),
        output_modalities=sorted({modality for entry in described for modality in entry.output_modalities}),
        context_window=max(contexts) if contexts else None,
        max_output_tokens=max(outputs) if outputs else None,
        release_date=min((entry.release_date for entry in described if entry.release_date), default=None),
        knowledge_cutoff=_first(entry.knowledge_cutoff for entry in described),
        open_weights=any(entry.open_weights for entry in described),
        deprecated=bool(described) and all(entry.deprecated for entry in described),
        offering_count=len(members),
        provider_count=len({member.wire.provider for member in members}),
        providers=sorted({member.wire.provider for member in members}),
        zero_data_retention_providers=sorted(
            {member.wire.provider for member in members if member.wire.zero_data_retention}
        ),
        data_locations=sorted({location for member in members for location in member.wire.data_locations}),
        selectors=sorted(member.wire.selector for member in members),
        price_sources=sorted({member.wire.price_source for member in members if member.wire.price_source}),
        unpriced_count=sum(1 for member in members if member.wire.pricing is None),
        discovered=any(member.wire.discovered for member in members),
        price_unit=price_unit,
        min_input_price_per_million=min((rate[0] for rate in rates), default=None),
        min_output_price_per_million=min((rate[1] for rate in rates), default=None),
    )


def _elsewhere(grouped: _Grouped, key: str, offered_types: set[str]) -> list[CatalogElsewhere]:
    if grouped.catalog is None:
        return []
    found: dict[str, str] = {}
    for provider_type, provider in grouped.catalog.providers.items():
        if provider_type in offered_types or provider_type in grouped.configured_types:
            continue
        for model_id, model in provider.models.items():
            if identity_key(provider_type, model_id, model.name) == key:
                found[provider_type] = provider.name or provider_type
                break
    return [
        CatalogElsewhere(provider_type=pid, name=name)
        for pid, name in sorted(found.items(), key=lambda i: i[1].lower())
    ]


async def _merged_for(
    db: AsyncSession,
    config: GatewayConfig,
    caller: CatalogCaller,
    session_identity: TenancyUser | None,
    model_provider: ModelProviderPort,
    workspace_id: uuid.UUID | None = None,
) -> MergedCatalog:
    if caller is None:
        return await build_real_model_catalog(
            db, config, auth=(None, False), session_identity=None, anonymous=True, model_provider=model_provider
        )
    return await build_real_model_catalog(
        db,
        config,
        auth=caller,
        session_identity=session_identity,
        model_provider=model_provider,
        workspace_id=workspace_id,
    )


@router.get("/models", openapi_extra=key_scope(None))
async def list_catalog(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
    hosted_providers: HostedProviderServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
    query: Annotated[CatalogQuery, Query()],
) -> CatalogResponse:
    """The models this caller may use, one entry each however many providers serve it.

    Prices are the caller's: an organization's override where one applies, else
    the deployment's row, else the models.dev default. Aliases and routing
    policies are not models and are not listed; see Routing. A visitor, where
    the catalog is public, sees the configured instances and the hosted
    models every organization reaches, at the deployment's rates, and nothing
    that belongs to a tenant.
    """
    group = _Grouper(
        db,
        config,
        caller=caller,
        session_identity=session_identity,
        model_provider=model_provider,
        hosted_providers=hosted_providers,
        org_provider_keys=org_provider_keys,
        organizations=organizations,
        workspace_id=query.workspace_id,
    )
    grouped = await group()
    unfiltered = await group.without_provider_filters()
    if unfiltered is None:
        models = [
            _summary(
                identity,
                [grouped.offerings[selector] for selector in identity.selectors],
                query.at_context,
                organization_id=grouped.organization_id,
            )
            for identity in grouped.identities.values()
        ]
        hidden: list[ModelIdentity] = []
    else:
        kept, hidden = _split_by_filters(grouped, unfiltered)
        listed = hidden if query.provider_filters == "hidden" else kept
        models = [
            _summary(
                identity,
                [grouped.offerings[selector] for selector in identity.selectors if selector in grouped.offerings]
                or [unfiltered.offerings[selector] for selector in identity.selectors],
                query.at_context,
                organization_id=unfiltered.organization_id,
                described_by=[unfiltered.offerings[selector] for selector in identity.selectors],
            )
            for identity in listed
        ]
    page = query_catalog(models, query)
    return CatalogResponse(
        default_pricing=default_pricing_enabled(),
        defaults_as_of=await _defaults_as_of(db),
        metadata_available=grouped.catalog is not None,
        count=page.count,
        models=page.models,
        facets=page.facets,
        hidden_by_provider_filters=len(hidden),
    )


@router.get("/models/{model_id:path}", openapi_extra=key_scope(None))
async def get_catalog_model(
    model_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
    hosted_providers: HostedProviderServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    usage_service: UsageServiceDep,
    organizations: OrganizationServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="For a signed-in caller, only the offerings a request billed to this workspace may call."),
    ] = None,
    include_speed: Annotated[
        bool,
        Query(description="Fill each offering's `speed_7d`, for a caller that reads usage."),
    ] = False,
) -> CatalogModelDetail:
    """One model and every offering of it this caller may use.

    The whole merged catalog is built and grouped to answer for one model. That
    is deliberate: the identity a model is found by is a property of the group,
    so narrowing the build to one model would need the grouping done first. The
    query count is constant; the cost is CPU per page view, growing with the
    size of the catalog rather than with the number of readers.

    A model the caller may not see answers 404, the same as one that does not
    exist, so the route cannot be used to probe the catalog behind an allow-list.
    With ``include_speed``, a signed-in caller's offerings also carry how fast
    each answered their organization over the last 7 days, and so do an API
    key's when it holds ``usage:read``. It is opt-in because it is read from the
    organization's usage rows, which costs a busy organization seconds.
    """
    group = _Grouper(
        db,
        config,
        caller=caller,
        session_identity=session_identity,
        model_provider=model_provider,
        hosted_providers=hosted_providers,
        org_provider_keys=org_provider_keys,
        organizations=organizations,
        workspace_id=workspace_id,
    )
    grouped = await group()
    unfiltered = await group.without_provider_filters()
    source = unfiltered or grouped
    shown = _identity_named(source, model_id)
    if shown is None and unfiltered is not None:
        # A filtered catalog may name the model by an id only its remaining offerings give it.
        named = _identity_named(grouped, model_id)
        shown = _widest(unfiltered, named) if named is not None else None
    if shown is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{model_id}' not found")
    members = [source.offerings[selector] for selector in shown.selectors]
    allowed = [grouped.offerings[selector] for selector in shown.selectors if selector in grouped.offerings]
    # The headline is the allowed offerings'; the table lists every offering and marks the filtered ones.
    summary = _summary(shown, allowed or members, organization_id=source.organization_id, described_by=members)
    kept = {member.wire.selector for member in allowed}
    offerings = sorted(
        (
            offering.model_copy(update={"provider_filtered": unfiltered is not None and offering.selector not in kept})
            for offering in (
                await _with_speed(source, members, caller, usage_service=usage_service, organizations=organizations)
                if include_speed
                else [member.wire for member in members]
            )
        ),
        key=lambda o: (o.pricing is None, o.pricing.input_price_per_million if o.pricing else 0.0, o.selector),
    )
    return CatalogModelDetail(
        **summary.model_dump(),
        default_pricing=default_pricing_enabled(),
        offerings=offerings,
        also_available_from=_elsewhere(source, shown.key, {models_dev_provider_id(o.provider_type) for o in offerings}),
        hidden_by_provider_filters=not allowed,
    )


class _Grouper:
    """Builds a caller's grouped catalog, and the same catalog with the organization's filters lifted."""

    def __init__(
        self,
        db: AsyncSession,
        config: GatewayConfig,
        *,
        caller: CatalogCaller,
        session_identity: TenancyUser | None,
        model_provider: ModelProviderPort,
        hosted_providers: HostedProviderService,
        org_provider_keys: OrgProviderKeyService,
        organizations: OrganizationService,
        workspace_id: uuid.UUID | None,
    ) -> None:
        self.db = db
        self.config = config
        self.caller = caller
        self.session_identity = session_identity
        self.model_provider = model_provider
        self.hosted_providers = hosted_providers
        self.org_provider_keys = org_provider_keys
        self.organizations = organizations
        self.workspace_id = workspace_id

    async def __call__(self) -> _Grouped:
        merged = await _merged_for(
            self.db, self.config, self.caller, self.session_identity, self.model_provider, self.workspace_id
        )
        return await _group(
            self.db,
            self.config,
            merged,
            caller=self.caller,
            session_identity=self.session_identity,
            hosted_providers=self.hosted_providers,
            org_provider_keys=self.org_provider_keys,
            organizations=self.organizations,
            workspace_id=self.workspace_id,
        )

    async def without_provider_filters(self) -> _Grouped | None:
        """None unless a signed-in caller's organization sets a filter."""
        if self.session_identity is None:
            return None
        if workspace_provider_filter(self.workspace_id) is None:
            organization_id = self.session_identity.active_organization_id
            if organization_id is None:
                organization = await self.organizations.get_active_organization_for_user(self.session_identity)
                organization_id = organization.id
            if org_provider_filter(organization_id) is None:
                return None
        with provider_filters_suspended():
            return await self()


def _identity_named(grouped: _Grouped, model_id: str) -> ModelIdentity | None:
    return next((identity for identity in grouped.identities.values() if identity.id == model_id), None)


def _split_by_filters(grouped: _Grouped, unfiltered: _Grouped) -> tuple[list[ModelIdentity], list[ModelIdentity]]:
    """The unfiltered catalog's models, split by whether the filters leave any offering of each.

    Matched by offering rather than by id: a model left fewer offerings may group under another
    name, and is still the same model.
    """
    kept: list[ModelIdentity] = []
    hidden: list[ModelIdentity] = []
    for identity in unfiltered.identities.values():
        (kept if any(selector in grouped.offerings for selector in identity.selectors) else hidden).append(identity)
    return kept, hidden


def _widest(unfiltered: _Grouped, identity: ModelIdentity) -> ModelIdentity | None:
    selectors = set(identity.selectors)
    return next((wide for wide in unfiltered.identities.values() if selectors & set(wide.selectors)), None)


@dataclass
class _Instance:
    provider_type: str
    models: dict[str, tuple[ModelIdentity, list[_Offering]]]
    """The instance's offerings, with the model they are offerings of, by that model's identity key."""


def _instances(grouped: _Grouped) -> dict[str, _Instance]:
    instances: dict[str, _Instance] = {}
    for identity in grouped.identities.values():
        for selector in identity.selectors:
            offering = grouped.offerings[selector]
            instance = instances.setdefault(offering.wire.provider, _Instance(offering.wire.provider_type, {}))
            instance.models.setdefault(identity.key, (identity, []))[1].append(offering)
    return instances


def _provider_display_name(grouped: _Grouped, name: str, provider_type: str) -> str:
    known = grouped.catalog.providers.get(models_dev_provider_id(provider_type)) if grouped.catalog else None
    if known is None or not known.name:
        return name
    return known.name if name == provider_type else f"{known.name} ({name})"


async def _provider_summaries(
    grouped: _Grouped, hosted_providers: HostedProviderService
) -> dict[str, tuple[CatalogProviderSummary, _Instance]]:
    profiles = await hosted_providers.profiles()
    summaries: dict[str, tuple[CatalogProviderSummary, _Instance]] = {}
    instances = _instances(grouped)
    for name, hosted in profiles.items():
        instances.setdefault(name, _Instance(hosted.implementation, {}))
    for name, instance in instances.items():
        profile = profiles.get(name)
        provider_type = profile.implementation if profile else instance.provider_type
        summaries[name] = (
            CatalogProviderSummary(
                name=name,
                provider=provider_type,
                display_name=_provider_display_name(grouped, name, provider_type),
                model_count=len(instance.models),
                terms_url=profile.terms_url if profile else None,
                privacy_url=profile.privacy_url if profile else None,
            ),
            instance,
        )
    return summaries


class ProviderFilterPreviewRequest(BaseModel):
    """Filters to try on an organization's catalog without saving them."""

    allowed_providers: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)
    blocked_providers: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)
    allowed_vendors: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)
    blocked_vendors: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)

    @field_validator("allowed_providers", "blocked_providers", "allowed_vendors", "blocked_vendors")
    @classmethod
    def _names(cls, value: list[str] | None) -> list[str] | None:
        return filter_names(value)


class ProviderFilterSource(StrEnum):
    HOSTED = "hosted"
    OWN_KEY = "own_key"
    CONFIGURED = "configured"


class ProviderFilterOption(BaseModel):
    name: str = Field(
        description=(
            "What a filter list stores: a hosted provider's name, or a key's slug. A key's provider type "
            "also matches it, so a list may hold one key or every key of a type."
        )
    )
    display_name: str
    sources: list[ProviderFilterSource] = Field(description="Who pays for it here, sorted.")
    model_count: int = Field(description="Catalog models it offers this organization, before any filter.")


class VendorFilterOption(BaseModel):
    name: str = Field(description="The maker as the catalog names it, which is what a maker list stores.")
    model_count: int


class ProviderFilterPreview(BaseModel):
    """What the organization could call with the filters sent, and every provider and maker they can name."""

    total_models: int = Field(description="Catalog models the organization reaches before any provider filter.")
    kept_models: int = Field(description="Of those, the ones at least one offering the filters admit serves.")
    providers: list[ProviderFilterOption]
    vendors: list[VendorFilterOption]


@router.post("/provider-filters/preview", openapi_extra=key_scope(None))
async def preview_provider_filters(
    body: ProviderFilterPreviewRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
    hosted_providers: HostedProviderServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
) -> ProviderFilterPreview:
    """How many models the caller's organization keeps under filters it has not saved yet, for the settings dialog.

    Only a signed-in caller may ask; the catalog is the caller's active organization's. Read with the
    organization's saved filters lifted, so the counts are what each provider and maker offers there before
    any filter.
    """
    if session_identity is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Sign in to preview provider filters.")
    organization = await organizations.get_active_organization_for_user(session_identity)
    group = _Grouper(
        db,
        config,
        caller=caller,
        session_identity=session_identity,
        model_provider=model_provider,
        hosted_providers=hosted_providers,
        org_provider_keys=org_provider_keys,
        organizations=organizations,
        workspace_id=None,
    )
    with provider_filters_suspended():
        grouped = await group()
    key_names = await org_provider_keys.key_names(organization.id)
    slug_providers = await org_provider_keys.slug_providers(organization.id)
    trial = trial_provider_filter(
        allowed_providers=body.allowed_providers,
        blocked_providers=body.blocked_providers,
        allowed_vendors=body.allowed_vendors,
        blocked_vendors=body.blocked_vendors,
    )
    providers: dict[str, tuple[str, set[ProviderFilterSource], set[str]]] = {}
    vendors: dict[str, set[str]] = {}
    kept = 0
    for identity in grouped.identities.values():
        vendor = identity.vendor or OTHER_VENDOR
        vendors.setdefault(vendor, set()).add(identity.id)
        admitted = False
        for selector in identity.selectors:
            offering = grouped.offerings[selector].wire
            names, source = _filter_names_of(offering, slug_providers)
            name = names[0]
            # A price set for a provider type lists it even where no key answers to it.
            is_keyless = source is ProviderFilterSource.OWN_KEY and offering.provider not in key_names
            if not is_keyless:
                key_name = key_names.get(offering.provider) if source is ProviderFilterSource.OWN_KEY else None
                display = key_name or _filter_display_name(grouped, name, offering.provider_type)
                entry = providers.setdefault(name, (display, set(), set()))
                entry[1].add(source)
                entry[2].add(identity.id)
            admitted = admitted or (
                provider_filter_admits_provider(trial, *names) and provider_filter_admits_vendor(trial, vendor)
            )
        kept += admitted
    return ProviderFilterPreview(
        total_models=len(grouped.identities),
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


def _filter_display_name(grouped: _Grouped, name: str, provider_type: str) -> str:
    """A hosted provider is often named for the models.dev provider it is, whatever its implementation."""
    known = grouped.catalog.providers.get(models_dev_provider_id(name)) if grouped.catalog else None
    return known.name if known is not None and known.name else _provider_display_name(grouped, name, provider_type)


def _filter_names_of(
    offering: CatalogOffering, slug_providers: dict[str, str]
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


@router.get("/providers", openapi_extra=key_scope(None))
async def list_catalog_providers(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
    hosted_providers: HostedProviderServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="For a signed-in caller, only count models a request billed to this workspace may call."),
    ] = None,
    skip: Annotated[int, Query(ge=0, description="Number of providers to skip.")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of providers to return.")] = 100,
) -> CatalogProvidersResponse:
    """List all hosted providers and any other providers with models visible to the caller.

    Model counts include only models visible in ``GET /catalog/models`` and may be zero.
    """
    merged = await _merged_for(db, config, caller, session_identity, model_provider, workspace_id)
    grouped = await _group(
        db,
        config,
        merged,
        caller=caller,
        session_identity=session_identity,
        hosted_providers=hosted_providers,
        org_provider_keys=org_provider_keys,
        organizations=organizations,
        workspace_id=workspace_id,
    )
    summaries = sorted(
        (summary for summary, _ in (await _provider_summaries(grouped, hosted_providers)).values()),
        key=lambda summary: (summary.display_name.casefold(), summary.name),
    )
    return CatalogProvidersResponse(count=len(summaries), providers=summaries[skip : skip + limit])


@router.get("/providers/{name}", openapi_extra=key_scope(None))
async def get_catalog_provider(
    name: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
    hosted_providers: HostedProviderServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="For a signed-in caller, only the models a request billed to this workspace may call."),
    ] = None,
    skip: Annotated[int, Query(ge=0, description="Number of the provider's models to skip.")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of the provider's models to return.")] = 100,
) -> CatalogProviderDetail:
    """One provider instance and a page of the models it offers this caller, at the caller's rates.

    A hosted provider with no visible models returns an empty list.
    """
    merged = await _merged_for(db, config, caller, session_identity, model_provider, workspace_id)
    grouped = await _group(
        db,
        config,
        merged,
        caller=caller,
        session_identity=session_identity,
        hosted_providers=hosted_providers,
        org_provider_keys=org_provider_keys,
        organizations=organizations,
        workspace_id=workspace_id,
    )
    found = (await _provider_summaries(grouped, hosted_providers)).get(name)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Provider '{name}' not found")
    summary, instance = found
    models: list[CatalogProviderModel] = []
    for identity, members in instance.models.values():
        folded = _summary(identity, members, organization_id=grouped.organization_id)
        models.append(
            CatalogProviderModel(
                id=folded.id,
                name=folded.name,
                vendor=folded.vendor,
                price_unit=folded.price_unit,
                input_price=folded.min_input_price_per_million,
                output_price=folded.min_output_price_per_million,
                context_length=folded.context_window,
            )
        )
    models.sort(key=lambda model: (model.name.casefold(), model.id))
    return CatalogProviderDetail(**summary.model_dump(), models=models[skip : skip + limit])
