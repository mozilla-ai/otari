"""The catalog grouped by model: one entry per model, one offering per selector.

``GET /api/v1/models`` answers an SDK, so it is flat and OpenAI-shaped: one object per
selector, and ``nebius:zai-org/GLM-5.3`` and ``fireworks:accounts/fireworks/models/glm-5p3``
are two unrelated rows. This router answers a person choosing a model. It reads
the same merged catalog (``models.build_merged_catalog``, so the two cannot
disagree about which selectors the caller may see), folds the selectors by
``services.model_identity``, and joins what a chooser needs onto each: the
models.dev description and capabilities, the provider's context and output
limits, and the price *this viewer* would be charged, with the rung it comes
from named.

That last part is the one thing the flat listing gets wrong for a tenant: it
prices from the deployment list, while a request from an organization holding a
negotiated override is billed at the override. Here the organization is
resolved the way settlement resolves it (the session's active organization, or
the API key's workspace's), never from a header.

Metadata is served to every catalog reader, where ``GET /api/v1/models/metadata``
is operator-only. That gate is inherited from the deployment-wide router the
route sits on and describes the operator's configured providers; a model's
public description and capabilities describe the model, and a member choosing
one needs them as much as an operator does.
"""

import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.api.deps import (
    HostedProviderServiceDep,
    OrganizationServiceDep,
    OrgProviderKeyServiceDep,
    RequestSessionModelProviderPortDep,
    UnitOfWorkDep,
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
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey
from gateway.models.pricing import PriceSource, PricingSnapshot
from gateway.models.tenancy import User as TenancyUser
from gateway.models.tenancy import Workspace
from gateway.models.usage import UsageLog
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
from gateway.services.providers import HostedProviderService
from gateway.services.selector_index_service import (
    offering_implementation,
    offering_seed,
    real_offerings,
    rebuild_selector_index,
)
from gateway.services.sovereignty import SovereigntyService
from gateway.services.tenancy import OrganizationService, OrgProviderKeyService
from gateway.services.usage_and_telemetry import OfferingSpeed, UsageService
from gateway.types.model_endpoint import ModelEndpoint
from gateway.types.models_dev import ModelsDevCatalog, models_dev_provider_id

# ``verify_catalog_reader_or_public`` rather than ``verify_catalog_reader``: a
# visitor reads too while ``public_catalog`` is on, and is answered from what
# the deployment itself serves. Every other route in the process keeps its gate.
router = APIRouter(
    prefix="/catalog",
    tags=["catalog"],
    dependencies=[Depends(verify_catalog_reader_or_public)],
)
# The one write on the catalog: an operator asking for the short spellings to
# be re-indexed now rather than on the next tick, after pricing or providers
# changed.
operator_router = APIRouter(
    prefix="/catalog",
    tags=["catalog"],
    dependencies=[Depends(require_deployment_operator)],
)

# The anonymous caller, as the dependency hands it over; the routes below read
# it as "nobody" rather than as a key that failed to verify.
CatalogCaller = tuple[APIKey | None, bool] | None


class CatalogCredential(StrEnum):
    """Whose key serves a catalog offering, which also says who may price it."""

    DEPLOYMENT = "deployment"
    ORGANIZATION = "organization"
    HOSTED = "hosted"


# The window the viewer's own usage is rolled up over on a detail read.
_USAGE_WINDOW = timedelta(days=30)


class OfferingUsage(BaseModel):
    """What the viewer's organization actually paid for one offering, last 30 days.

    The listed rate is what a token costs; this is what the tokens cost, which is
    lower wherever prompt caching hit. Absent for a visitor and for an offering
    the organization never called.
    """

    requests: int
    total_tokens: int
    cache_read_tokens: int
    spend_usd: float
    cache_hit_rate: float | None = Field(
        description="Cache-read tokens over prompt tokens. Null when no prompt tokens."
    )
    effective_price_per_million: float | None = Field(
        description="Spend over every token served, per million. Null when no tokens were served."
    )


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
    """The override the offering's key holder set, as the edit form reads it back."""
    owner = organization_id if credential is CatalogCredential.ORGANIZATION else None
    override = ModelMetadataOverrideService.current(selector, owner)
    return ModelMetadataOverrideRequest.model_validate(asdict(override)) if override is not None else None


class OfferingSovereignty(BaseModel):
    """The deployment's attestation of where an offering is served from."""

    level: int = Field(
        ge=1,
        le=4,
        description=(
            "The deployment's attestation of the offering's residency level, from a "
            "`providers.<instance>.sovereignty` config block or a stored attestation row "
            "(the viewer's organization's row wins over a deployment-wide row, and a "
            "model-specific row wins over a provider row). The four levels are 1 "
            "(`not_sovereign`, also the unattested fail-closed default), 2 (`canadian_hosted`), "
            "3 (`sovereign_hosting`), and 4 (`sovereign_model`)."
        ),
    )
    hosted_in: str = Field(
        description="Jurisdiction code where the offering's inference compute runs, as attested by the deployment."
    )
    operator_jurisdiction: str = Field(
        description="Legal jurisdiction of the entity operating the offering, as attested by the deployment."
    )
    model_origin: str | None = Field(
        default=None,
        description="Origin jurisdiction of the model weights when attested; null otherwise.",
    )
    vetted: bool = Field(
        default=False,
        description="Whether the attestation has been formally vetted against supporting evidence.",
    )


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
    sovereignty: OfferingSovereignty | None = Field(
        default=None,
        description=(
            "The deployment's sovereignty attestation for this offering (`providers.<instance>.sovereignty` in config "
            "or a stored attestation row). Null when unattested, which the residency gate treats as level 1 "
            "(`not_sovereign`, fail-closed against any residency bar above level 1)."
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
    usage_30d: OfferingUsage | None = None
    speed_7d: OfferingSpeedInfo | None = None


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


@dataclass
class _Offering:
    """An offering with the metadata it carried, before the wire shape drops it."""

    wire: CatalogOffering
    metadata: ModelCatalogEntry | None
    model_id: str
    """The provider's own id, which a usage row carries beside the instance."""
    type: ModelType | None
    """The kind the provider's listing or models.dev gives this offering."""


async def _usage_by_selector(
    db: AsyncSession, organization_id: uuid.UUID, offerings: Iterable[tuple[str, str, str]]
) -> dict[str, OfferingUsage]:
    """The organization's last 30 days against each offering, keyed by selector.

    One grouped query over the organization's workspaces. A usage row carries
    the instance and the provider's model id separately, and older rows carry
    the whole selector in ``model``, so both spellings are matched.
    """
    since = datetime.now(UTC) - _USAGE_WINDOW
    by_pair = {(instance, model_id): selector for selector, instance, model_id in offerings}
    if not by_pair:
        return {}
    matches = [
        (UsageLog.provider == instance) & (UsageLog.model == model_id) | (UsageLog.model == selector)
        for (instance, model_id), selector in by_pair.items()
    ]
    stmt = (
        select(
            UsageLog.provider,
            UsageLog.model,
            func.count().label("requests"),
            func.coalesce(func.sum(UsageLog.total_tokens), 0).label("total_tokens"),
            func.coalesce(func.sum(UsageLog.prompt_tokens), 0).label("prompt_tokens"),
            func.coalesce(func.sum(UsageLog.cache_read_tokens), 0).label("cache_read_tokens"),
            func.coalesce(func.sum(UsageLog.cost), 0).label("spend"),
        )
        .join(Workspace, col(Workspace.id) == UsageLog.workspace_id)
        .where(
            col(Workspace.organization_id) == organization_id,
            UsageLog.timestamp >= since,
            UsageLog.status == "success",
            or_(*matches),
        )
        .group_by(UsageLog.provider, UsageLog.model)
    )
    # Both spellings of one offering come back as separate groups, so the rows
    # are summed per selector rather than assigned: a row set that carries the
    # legacy spelling as well would otherwise report whichever group the
    # database happened to return last.
    selectors = set(by_pair.values())
    totals: dict[str, list[float]] = {}
    for row in (await db.execute(stmt)).all():
        selector = by_pair.get((row.provider or "", row.model))
        if selector is None and row.model in selectors:
            selector = row.model
        if selector is None:
            continue
        running = totals.setdefault(selector, [0.0, 0.0, 0.0, 0.0, 0.0])
        running[0] += int(row.requests)
        running[1] += int(row.total_tokens)
        running[2] += int(row.prompt_tokens)
        running[3] += int(row.cache_read_tokens)
        running[4] += float(row.spend)
    usage: dict[str, OfferingUsage] = {}
    for selector, (requests, total, prompt, cached, spend) in totals.items():
        usage[selector] = OfferingUsage(
            requests=int(requests),
            total_tokens=int(total),
            cache_read_tokens=int(cached),
            spend_usd=spend,
            cache_hit_rate=round(cached / prompt, 4) if prompt > 0 else None,
            effective_price_per_million=round(spend / total * 1_000_000, 6) if total > 0 else None,
        )
    return usage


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
    model_provider: RequestSessionModelProviderPortDep,
) -> SelectorIndexResponse:
    """Re-index the short spellings now, rather than on the refresher's next tick."""
    await rebuild_selector_index(db, config, model_provider=model_provider, fetch=True)
    index = current_selector_index()
    return SelectorIndexResponse(
        offerings=len(index.full), pinned_selectors=len(index.pinned), models=len(index.models)
    )


async def _group(
    db: AsyncSession,
    uow: UnitOfWork,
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
    """The merged catalog's offerings grouped into models, each priced at the viewer's rate.

    ``workspace_id`` is the one a session asked the catalog to be narrowed to; an API key's own workspace narrows it.
    """
    catalog = merged.models_dev
    now = normalize_effective_at(None)
    real = real_offerings(merged)

    organization_id = await viewer_organization(db, caller, session_identity)
    rows = await SovereigntyService.attestations(uow, organization_id=organization_id)
    smap = SovereigntyService.map_for(config, rows)
    overrides = (
        await load_organization_override_index(
            db, organization_id, (key for obj in real for key in pricing_key_forms(obj.id))
        )
        if organization_id is not None
        else {}
    )
    configured_types = {models_dev_provider_id(config.provider_instance_type(i)) for i in config.providers}
    zero_retention = await viewer_zero_data_retention(hosted_providers, org_provider_keys, organization_id)
    # The workspace the merged catalog was narrowed to, which is the one whose accepted locations bound
    # where a listed model is served from.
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
            # Its relay serves another instance, or the caller's workspace may not use private inference:
            # no request of theirs reaches it.
            continue
        credential = _get_credential(
            config,
            instance,
            hosted=obj.deployment_managed or served_on_deployment_key(merged.deployment_key_models, obj.id),
        )
        declared = zero_retention.declared(instance, credential.value)
        record = smap.record_for(instance, model_id)
        sovereignty = (
            OfferingSovereignty(
                level=record.level,
                hosted_in=record.hosted_in or "",
                operator_jurisdiction=record.operator_jurisdiction or "",
                model_origin=record.model_origin,
                vetted=record.vetted,
            )
            if record is not None
            else None
        )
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
                sovereignty=sovereignty,
                private_inference=None if route is None else PrivateInference.of(implementation, route, model_id),
                # From the merged catalog, so the flat listing reports the same limits.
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


async def _with_usage(
    db: AsyncSession,
    grouped: _Grouped,
    members: list[_Offering],
    caller: CatalogCaller,
    *,
    usage_service: UsageService,
    organizations: OrganizationService,
) -> list[CatalogOffering]:
    """One model's offerings with the viewer's 30-day usage of each, and how fast each answered it lately.

    Queried for these selectors alone rather than the whole catalog's: a usage
    row is matched on two unindexed columns, and a detail read asks about one
    model. A visitor has no organization, and a viewer that does not read usage
    may not read this one's, so both get the offerings as they are.
    """
    if grouped.organization_id is None or not viewer_reads_usage(caller):
        return [member.wire for member in members]
    offerings = [(member.wire.selector, member.wire.provider, member.model_id) for member in members]
    usage = await _usage_by_selector(db, grouped.organization_id, offerings)
    speed = await usage_service.offering_speed(
        workspace_ids=await organizations.get_workspace_ids_in_organization(grouped.organization_id),
        offerings=offerings,
    )
    return [
        member.wire.model_copy(
            update={
                "usage_30d": usage.get(member.wire.selector),
                "speed_7d": OfferingSpeedInfo.of(found) if (found := speed.get(member.wire.selector)) else None,
            }
        )
        for member in members
    ]


def _get_credential(config: GatewayConfig, instance: str, *, hosted: bool) -> CatalogCredential:
    """Returns whose key serves an offering.

    ``config`` refuses the reserved hosted instance name in ``providers:``,
    so an offering carrying it came from an overlay.
    """
    if instance == HOSTED_OFFERING_INSTANCE:
        return CatalogCredential.HOSTED
    if instance in config.providers:
        return CatalogCredential.DEPLOYMENT
    return CatalogCredential.HOSTED if hosted else CatalogCredential.ORGANIZATION


def _first(values: Iterable[str | None]) -> str | None:
    return next((value for value in values if value), None)


def _rates_at_context(pricing: ModelPricingInfo, at_context: int | None) -> tuple[float, float]:
    """The input and output rate a request of ``at_context`` tokens is metered at.

    Through the cost core's own tier selection, so a compare-at rate on the list
    page cannot drift from the rate settlement charges. No context asked for
    means the base rates.
    """
    if at_context is None:
        return (pricing.input_price_per_million, pricing.output_price_per_million)
    # ``effective_rates`` reads a tier as a mapping; a stored row keeps them as
    # dicts already, while a configured one arrives as the model.
    tiers = [tier if isinstance(tier, dict) else tier.model_dump() for tier in pricing.pricing_tiers]
    rates = effective_rates(pricing.model_copy(update={"pricing_tiers": tiers}), at_context)
    return (float(rates.input_price_per_million), float(rates.output_price_per_million))


def _summary(
    identity: ModelIdentity,
    members: list[_Offering],
    at_context: int | None = None,
    *,
    organization_id: uuid.UUID | None = None,
) -> CatalogModelSummary:
    """Fold a group's offerings into the model they are offerings of.

    A limit is the largest any offering serves, because the model can do that
    much somewhere; the list page says "up to". A capability is true when any
    offering reports it. Deprecated is the one conjunction: a model is retired
    when everyone who describes it says so, not when one reseller has moved on.
    """
    described = [member.metadata for member in members if member.metadata is not None]
    priced = [member.wire.pricing for member in members if member.wire.pricing is not None]
    price_unit = common_price_unit(pricing.unit for pricing in priced)
    rates = [_rates_at_context(pricing, at_context) for pricing in priced] if price_unit else []
    # The description from the offering whose spelling won the name, so the two
    # read as one source; any offering's when none of them named the model.
    winners = [entry for entry in described if entry.name and entry.name.rsplit("/", 1)[-1] == identity.name]
    contexts = [member.wire.context_window for member in members if member.wire.context_window is not None]
    outputs = [member.wire.max_output_tokens for member in members if member.wire.max_output_tokens is not None]
    resolves_to = model_selector_for_slug(identity.id, organization_id=organization_id)
    return CatalogModelSummary(
        id=identity.id,
        selector=identity.id if resolves_to is not None else None,
        resolves_to=resolves_to,
        name=identity.name,
        vendor=identity.vendor,
        description=_first(entry.description for entry in [*winners, *described]),
        family=_first(entry.family for entry in described),
        type=catalog_model_type([(member.wire.provider_type, member.type) for member in members], identity.vendor),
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
    """Providers models.dev lists for this model that nothing here reaches.

    A scan of the whole dataset, a few thousand entries, once per detail read.
    Cheap, and it answers "should I add a provider" with the same identity rule
    that grouped the offerings, so it cannot name a provider that would then
    land in a different group.
    """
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
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: RequestSessionModelProviderPortDep,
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
    merged = await _merged_for(db, config, caller, session_identity, model_provider, query.workspace_id)
    grouped = await _group(
        db,
        uow,
        config,
        merged,
        caller=caller,
        session_identity=session_identity,
        hosted_providers=hosted_providers,
        org_provider_keys=org_provider_keys,
        organizations=organizations,
        workspace_id=query.workspace_id,
    )
    models = [
        _summary(
            identity,
            [grouped.offerings[selector] for selector in identity.selectors],
            query.at_context,
            organization_id=grouped.organization_id,
        )
        for identity in grouped.identities.values()
    ]
    page = query_catalog(models, query)
    return CatalogResponse(
        default_pricing=default_pricing_enabled(),
        defaults_as_of=await _defaults_as_of(db),
        metadata_available=grouped.catalog is not None,
        count=page.count,
        models=page.models,
        facets=page.facets,
    )


@router.get("/models/{model_id:path}", openapi_extra=key_scope(None))
async def get_catalog_model(
    model_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: RequestSessionModelProviderPortDep,
    hosted_providers: HostedProviderServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    usage_service: UsageServiceDep,
    organizations: OrganizationServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="For a signed-in caller, only the offerings a request billed to this workspace may call."),
    ] = None,
) -> CatalogModelDetail:
    """One model and every offering of it this caller may use.

    The whole merged catalog is built and grouped to answer for one model. That
    is deliberate: the identity a model is found by is a property of the group,
    so narrowing the build to one model would need the grouping done first. The
    query count is constant; the cost is CPU per page view, growing with the
    size of the catalog rather than with the number of readers.

    A model the caller may not see answers 404, the same as one that does not
    exist, so the route cannot be used to probe the catalog behind an allow-list.
    A signed-in caller's offerings also carry their organization's own usage of
    each over the last 30 days, and how fast each answered it over the last 7, and
    so do an API key's when it holds ``usage:read``.
    """
    merged = await _merged_for(db, config, caller, session_identity, model_provider, workspace_id)
    grouped = await _group(
        db,
        uow,
        config,
        merged,
        caller=caller,
        session_identity=session_identity,
        hosted_providers=hosted_providers,
        org_provider_keys=org_provider_keys,
        organizations=organizations,
        workspace_id=workspace_id,
    )
    identity = next((identity for identity in grouped.identities.values() if identity.id == model_id), None)
    if identity is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{model_id}' not found")

    members = [grouped.offerings[selector] for selector in identity.selectors]
    summary = _summary(identity, members, organization_id=grouped.organization_id)
    # The cheapest offering first, unpriced ones last, so the comparison the
    # page exists for is the order the rows arrive in.
    offerings = sorted(
        await _with_usage(db, grouped, members, caller, usage_service=usage_service, organizations=organizations),
        key=lambda o: (o.pricing is None, o.pricing.input_price_per_million if o.pricing else 0.0, o.selector),
    )
    return CatalogModelDetail(
        **summary.model_dump(),
        default_pricing=default_pricing_enabled(),
        offerings=offerings,
        also_available_from=_elsewhere(
            grouped, identity.key, {models_dev_provider_id(o.provider_type) for o in offerings}
        ),
    )


@dataclass
class _Instance:
    """One provider instance's share of the grouped catalog."""

    provider_type: str
    models: dict[str, tuple[ModelIdentity, list[_Offering]]]
    """The instance's offerings, with the model they are offerings of, by that model's identity key."""


def _instances(grouped: _Grouped) -> dict[str, _Instance]:
    """The grouped catalog split by provider instance, so a provider is listed only where a model is."""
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
    for name, instance in _instances(grouped).items():
        profile = profiles.get(name)
        # An offering names its instance's implementation only where the
        # selector index knows it; a hosted provider's own record always does.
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


@router.get("/providers", openapi_extra=key_scope(None))
async def list_catalog_providers(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: RequestSessionModelProviderPortDep,
    hosted_providers: HostedProviderServiceDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="For a signed-in caller, only the providers a request billed to this workspace may call."),
    ] = None,
    skip: Annotated[int, Query(ge=0, description="Number of providers to skip.")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of providers to return.")] = 100,
) -> CatalogProvidersResponse:
    """The provider instances offering a model this caller may use, with each one's policy links.

    Read from the same grouped catalog as ``GET /catalog/models``, so a provider
    is listed exactly when that listing shows one of its models.
    """
    merged = await _merged_for(db, config, caller, session_identity, model_provider, workspace_id)
    grouped = await _group(
        db,
        uow,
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
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller: Annotated[CatalogCaller, Depends(verify_catalog_reader_or_public)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: RequestSessionModelProviderPortDep,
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

    An instance offering the caller nothing answers 404, the same as one that
    does not exist, so the route cannot be used to probe for a restricted provider.
    """
    merged = await _merged_for(db, config, caller, session_identity, model_provider, workspace_id)
    grouped = await _group(
        db,
        uow,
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
        # The model as this instance alone offers it, folded the way the list folds every offering.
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
