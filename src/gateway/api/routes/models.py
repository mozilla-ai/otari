"""OpenAI-compatible models listing endpoint with auto-discovery."""

import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    HostedProviderServiceDep,
    OrganizationServiceDep,
    OrgProviderKeyServiceDep,
    RequestSessionBillingPortDep,
    RequestSessionModelProviderPortDep,
    UnitOfWorkDep,
    get_config,
    get_db,
    get_session_identity,
    require_deployment_operator,
    verify_catalog_reader,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import private_inference_allowed
from gateway.core.config import GatewayConfig
from gateway.core.surface import Surface
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.catalog import ModelType, apply_model_metadata, load_catalog_metadata
from gateway.services.inference import describe_port_error
from gateway.services.merged_catalog_service import (
    CatalogScope,
    ModelObject,
    alias_model,
    apply_default_pricing,
    apply_organization_pricing,
    build_merged_catalog,
    catalog_aliases,
    catalog_scope,
    created_timestamp,
    get_pricing_map,
    mark_deployment_managed,
    model_from_pricing,
    normalized_pricing_lookup,
    owner_from_key,
    pricing_info,
    pricing_key_candidates,
    viewer_organization,
    withheld_as_unadvertised,
)
from gateway.services.model_access import is_model_allowed
from gateway.services.model_catalog_service import (
    ModelCatalogEntry,
    background_catalog_enabled,
    build_metadata_map,
    load_models_dev_catalog,
)
from gateway.services.model_discovery_service import (
    background_discovery_enabled,
    discover_models_with_status,
    get_model_cache,
)
from gateway.services.pricing_service import latest_price_version
from gateway.services.provider_kwargs import normalize_pricing_key
from gateway.services.selector_index_service import answered_by_listing, models_by_identity
from gateway.services.sovereignty import SovereigntyService
from gateway.services.tenancy import OrganizationService, OrgProviderKeyService

if TYPE_CHECKING:
    pass

# Two routers under one prefix, one per authorization rule, so that adding a
# route defaults to refusing a caller who is not a deployment operator and
# opening one up to any catalog reader has to be spelled by the router it is
# declared on. The catalog reads name ``verify_catalog_reader`` a second time as
# a parameter because they use what it resolves; ``Depends`` caching means it
# still runs once per request.
operator_router = APIRouter(
    tags=["models"],
    dependencies=[Depends(require_deployment_operator)],
)
catalog_router = APIRouter(
    tags=["models"],
    dependencies=[Depends(verify_catalog_reader)],
)

SURFACE = Surface("models")


class ModelListResponse(BaseModel):
    """OpenAI-compatible model list response."""

    object: str = "list"
    data: list[ModelObject]


class DiscoverableModel(BaseModel):
    """A model one provider instance reports as available."""

    id: str = Field(description="Bare model id as the provider reports it.")
    key: str = Field(description="Selector to send as `model`, in `instance:model` form.")


class DiscoverableProvider(BaseModel):
    """One provider instance's discovery result."""

    provider: str
    ok: bool = Field(description="False when this instance could not be queried.")
    error: str | None = Field(
        default=None,
        description="Why discovery failed. Null when `ok` is true.",
    )
    discovery_unsupported: bool = Field(
        default=False,
        description=(
            "True when discovery failed only because this backend serves no model-listing endpoint. "
            "The provider may still handle requests for models declared in config."
        ),
    )
    checked_at: str | None = Field(
        default=None,
        description=(
            "When this instance was last dialed, ISO 8601. Null when it has not been checked yet, "
            "which is what the first read after a restart sees while the background refresh runs."
        ),
    )
    models: list[DiscoverableModel]


class DiscoverableModelsResponse(BaseModel):
    """Per-provider discovery results for operator model selection."""

    providers: list[DiscoverableProvider]


class ModelMetadata(BaseModel):
    """models.dev metadata for one model, for the dashboard's detail view."""

    name: str | None = None
    description: str | None = None
    family: str | None = None
    input_modalities: list[str] = Field(default_factory=list)
    output_modalities: list[str] = Field(default_factory=list)
    reasoning: bool = False
    tool_call: bool = False
    structured_output: bool = False
    attachment: bool = False
    temperature: bool = False
    context_window: int | None = None
    max_output_tokens: int | None = None
    knowledge_cutoff: str | None = None
    release_date: str | None = None
    last_updated: str | None = None
    open_weights: bool = False
    deprecated: bool = False
    cost_input: float | None = None
    cost_output: float | None = None
    type: ModelType | None = Field(
        default=None,
        description="What kind of model models.dev says it is. Null where the catalog gives no kind.",
    )


class ModelMetadataResponse(BaseModel):
    """models.dev metadata keyed by ``provider:model``."""

    source: str = "models.dev"
    available: bool = Field(
        description="False when no models.dev catalog could be read, not even the one bundled with the gateway.",
    )
    models: dict[str, ModelMetadata] = Field(default_factory=dict)


def _to_metadata_schema(entry: ModelCatalogEntry) -> ModelMetadata:
    return ModelMetadata(
        name=entry.name,
        description=entry.description,
        family=entry.family,
        input_modalities=entry.input_modalities,
        output_modalities=entry.output_modalities,
        reasoning=entry.reasoning,
        tool_call=entry.tool_call,
        structured_output=entry.structured_output,
        attachment=entry.attachment,
        temperature=entry.temperature,
        context_window=entry.context_window,
        max_output_tokens=entry.max_output_tokens,
        knowledge_cutoff=entry.knowledge_cutoff,
        release_date=entry.release_date,
        last_updated=entry.last_updated,
        open_weights=entry.open_weights,
        deprecated=entry.deprecated,
        cost_input=entry.cost_input,
        cost_output=entry.cost_output,
        type=entry.type,
    )


@catalog_router.get("/models", response_model_exclude_none=True, openapi_extra=key_scope(None))
async def list_models(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: RequestSessionModelProviderPortDep,
    billing: RequestSessionBillingPortDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
    provider: Annotated[
        str | None, Query(description="Only the models this provider instance serves, described as served there.")
    ] = None,
    residency: Annotated[
        str | None,
        Query(
            description=(
                "Filter models by residency: domestic (level 2+), sovereign (level 3+), or sovereign_model (level 4)."
            )
        ),
    ] = None,
    free_tier: Annotated[
        bool,
        Query(
            description=(
                "Only the models free credit can pay for on at least one provider serving them. "
                "A deployment that grants no free credit lists none."
            )
        ),
    ] = False,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="For a signed-in caller, only the models a request billed to this workspace may call."),
    ] = None,
) -> ModelListResponse:
    """List all available models, one entry per model however many providers serve it.

    Each `id` is the model's catalog id (`deepseek/deepseek-v4.1-flash`), which a
    request sends as `model` to let the gateway choose the provider: it tries the
    model's offerings best first and falls back down the list. An entry's price,
    token limits and capabilities are those of the offering tried first, at the
    caller's own rate; a token limit or capability that offering does not know
    comes from the model's other offerings, the smallest limit or the parameters
    the first of them reports, and an output limit filled that way is capped at
    the entry's context window. A field no offering reports is read
    from models.dev's entry for the model, preferring the vendor's own, so a
    model reached on an organization's key to an OpenAI-compatible endpoint is
    described too. A value nobody knows is omitted rather than sent as null.

    Aliases and routing policies are listed beside the models. An
    `instance:model` selector still pins a request to one provider, and
    GET /api/v1/catalog/models/{model_id} lists the offerings of a model.

    A model a provider serves inside attested enclaves lists those offerings in
    `private_inference`: a client calls one through its `relay`, with the request
    encrypted for the enclave, and a plain request never reaches it. A model only
    such offerings serve is marked `private_only`. They are listed where the
    caller's organization allows private inference.
    """
    return ModelListResponse(
        data=await _listing(
            db,
            uow,
            config,
            auth,
            session_identity,
            model_provider,
            org_provider_keys,
            organizations=organizations,
            provider=provider,
            residency=residency,
            free_tier_from=billing if free_tier else None,
            workspace_id=workspace_id,
        )
    )


async def _listing(
    db: AsyncSession,
    uow: UnitOfWork,
    config: GatewayConfig,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    model_provider: ModelProviderPort,
    org_provider_keys: OrgProviderKeyService,
    *,
    organizations: OrganizationService,
    provider: str | None = None,
    residency: str | None = None,
    free_tier_from: BillingPort | None = None,
    workspace_id: uuid.UUID | None = None,
) -> list[ModelObject]:
    # Alias targets are kept so a model's row is chosen among the offerings a
    # request by its catalog id tries; ``models_by_identity`` still hides them.
    catalog = await build_merged_catalog(
        db,
        config,
        auth=auth,
        session_identity=session_identity,
        provider=provider,
        model_provider=model_provider,
        withhold_alias_targets=False,
        workspace_id=workspace_id,
    )
    models = list(catalog.models.values())
    organization_id = await viewer_organization(db, auth, session_identity)
    org_floor = await organizations.get_residency_floor(organization_id)
    try:
        required_level, _ = SovereigntyService.combine_bars(residency, org_floor)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    dynamic_reachable = {
        name: [normalize_pricing_key(config, selector) for selector in spec.static_selectors()]
        for name, spec in catalog.dynamic_policies.items()
    }

    def _candidates(model_id: str) -> list[str]:
        """The ``instance:model`` selectors a request for ``model_id`` may be served on."""
        candidates = dynamic_reachable.get(model_id)
        if candidates is None:
            target = catalog.aliases.get(model_id, model_id)
            candidates = [normalize_pricing_key(config, target)]
        return candidates

    if required_level > 1:
        rows = await SovereigntyService.attestations(uow, organization_id=organization_id)
        sovereignty_map = SovereigntyService.map_for(config, rows)

        def _clears_bar(model_id: str) -> bool:
            return any(
                SovereigntyService.is_enough(
                    sovereignty_map,
                    (parts := candidate.partition(":"))[0],
                    parts[2] if parts[1] else None,
                    required_level,
                )[0]
                for candidate in _candidates(model_id)
            )

        models = [model for model in models if _clears_bar(model.id)]
    if free_tier_from is not None:
        models = await _free_tier_only(models, free_tier_from, _candidates)
    await apply_organization_pricing(db, config, models, catalog.aliases, organization_id)
    slug_providers = await org_provider_keys.slug_providers(organization_id) if organization_id is not None else {}
    return models_by_identity(
        config,
        catalog.models_dev,
        models,
        organization_id=organization_id,
        alias_targets=catalog.alias_targets,
        slug_providers=slug_providers,
        private_inference_allowed=await private_inference_allowed(
            db, organizations, auth, session_identity, workspace_id
        ),
    )


async def _free_tier_only(
    models: list[ModelObject], billing: BillingPort, candidates: Callable[[str], list[str]]
) -> list[ModelObject]:
    """The models free credit can pay for on at least one of the offerings a request for them may reach.

    A port that fails to answer is logged and covers nothing, so the filter
    never lists a model as free that the funding gate would bill.
    """
    offerings: dict[str, list[tuple[str, str]]] = {}
    for model in models:
        split = (candidate.partition(":") for candidate in candidates(model.id))
        offerings[model.id] = [(instance, name) for instance, sep, name in split if sep]
    asked = frozenset(pair for pairs in offerings.values() for pair in pairs)
    if not asked:
        return []
    try:
        covered = await billing.free_tier_offerings(asked)
    except Exception as exc:
        logger.error("BillingPort failed to name its free-tier offerings: %s", describe_port_error(exc))
        return []
    return [model for model in models if any(pair in covered for pair in offerings[model.id])]


# Served before GET /models/{model_id:path}, which FastAPI would otherwise match
# first and hand "discoverable" to as a model id. The two are now on different
# routers, so what keeps this true is the order ``api/main.py`` mounts them in,
# not the order they are declared in here. The corollary is that a provider model
# literally named "discoverable" is unreachable via GET /api/v1/models/discoverable;
# that is accepted, and such a model is still listed by GET /api/v1/models.
@operator_router.get("/models/discoverable")
async def list_discoverable_models(
    config: Annotated[GatewayConfig, Depends(get_config)],
    hosted: HostedProviderServiceDep,
    refresh: Annotated[
        bool,
        Query(description="Re-dial every provider instead of answering from the discovery cache."),
    ] = False,
) -> DiscoverableModelsResponse:
    """List every model the configured provider credentials can reach.

    Operator-facing counterpart to GET /api/v1/models, which serves a curated catalog
    to API callers. This reports each provider separately and keeps its error, so
    a provider with a bad key is distinguishable from one with no models. It is
    operator-gated because a provider error message describes the gateway's own
    configuration.

    Covers the configured provider instances and every hosted provider switched
    on, whatever organization it is restricted to. A hosted provider that a
    configured instance of the same name shadows is not listed.

    Answers from the discovery cache, which a background refresher keeps warm, so
    the call does not wait on a slow or unreachable provider. Each provider
    carries the ``checked_at`` its result was produced at; a null one has not been
    dialed yet. Pass ``refresh=true`` to force a live re-dial of every provider.
    """
    serve_stale = background_discovery_enabled(config) and not refresh
    discoveries = await discover_models_with_status(
        config, hosted=hosted.discovery_dials, serve_stale=serve_stale, force=refresh
    )
    cache = get_model_cache()
    providers = [
        DiscoverableProvider(
            provider=discovery.provider,
            ok=discovery.error is None,
            error=discovery.error,
            discovery_unsupported=discovery.discovery_unsupported,
            checked_at=checked.isoformat() if (checked := cache.checked_at(discovery.provider)) else None,
            models=sorted(
                (DiscoverableModel(id=model.id, key=f"{discovery.provider}:{model.id}") for model in discovery.models),
                key=lambda m: m.id,
            ),
        )
        for discovery in discoveries
    ]
    return DiscoverableModelsResponse(providers=sorted(providers, key=lambda p: p.provider))


# Ahead of GET /models/{model_id:path} for the same reason as /models/discoverable.
@operator_router.get("/models/metadata")
async def list_model_metadata(
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> ModelMetadataResponse:
    """Per-model metadata for the dashboard's detail view, from models.dev.

    Covers every model models.dev lists under a configured provider, keyed by the
    ``instance:model`` selector the dashboard uses. Until models.dev has been
    fetched, and always when ``models_dev_metadata`` is off, it comes from the
    catalog bundled with the gateway. ``available`` is false only when no catalog
    could be read; the response is then empty.
    Operator-gated: it describes the gateway's configured providers.

    Answers from the cached catalog, kept warm by a background refresher, so the
    dashboard never waits on the models.dev fetch timeout.
    """
    catalog = await load_models_dev_catalog(config, serve_stale=background_catalog_enabled(config))
    entries = build_metadata_map(config, catalog)
    return ModelMetadataResponse(
        available=catalog is not None,
        models={key: _to_metadata_schema(entry) for key, entry in entries.items()},
    )


@catalog_router.get("/models/{model_id:path}", response_model_exclude_none=True, openapi_extra=key_scope(None))
async def get_model(
    model_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: RequestSessionModelProviderPortDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
) -> ModelObject:
    """Get details for a specific model, by catalog id, alias or `instance:model` selector.

    A value the gateway does not know is omitted rather than sent as null.
    """
    scope, aliases = await _caller_scope(db, config, auth, session_identity, model_provider)
    if answered_by_listing(model_id, aliases):
        listed = await _listing(
            db, uow, config, auth, session_identity, model_provider, org_provider_keys, organizations=organizations
        )
        found = next((obj for obj in listed if obj.id == model_id), None)
        if found is not None:
            return found
    obj = await _find_model(db, config, model_id, scope, aliases)
    organization_id = await viewer_organization(db, auth, session_identity)
    await apply_organization_pricing(db, config, [obj], aliases, organization_id)
    return obj


async def _caller_scope(
    db: AsyncSession,
    config: GatewayConfig,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    model_provider: ModelProviderPort,
) -> tuple[CatalogScope, dict[str, str]]:
    """The caller's catalog scope and the aliases it reads."""
    api_key, _is_master_key = auth
    # Same scoping as the listing, the workspace layer included: the caller's own
    # aliases, plus their workspace's and the configured ones. A master-key caller
    # has neither, so it reads the configured layer and the default workspace's.
    scope = await catalog_scope(db, config, auth=auth, session_identity=session_identity, model_provider=model_provider)
    aliases = catalog_aliases(
        config,
        caller_user_id=api_key.user_id if api_key is not None else None,
        caller_workspace_id=api_key.workspace_id if api_key is not None else None,
        workspace_layer=scope.reads_workspace_layer,
    )
    return scope, aliases


async def _find_model(
    db: AsyncSession, config: GatewayConfig, model_id: str, scope: CatalogScope, aliases: dict[str, str]
) -> ModelObject:
    """The model ``model_id`` names, priced from the deployment's list."""
    # Model access control: a denied model returns 404, indistinguishable from a
    # missing one, so this endpoint cannot be used to probe which models exist
    # behind an allow-list. Uses the same matcher/canonical key as the listing and
    # inference. Master key bypasses.
    key_allowlist = scope.allowlist
    if key_allowlist is not None:
        target = aliases.get(model_id, model_id)
        if not is_model_allowed(key_allowlist, normalize_pricing_key(config, target)):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{model_id}' not found")
    # A hosted model the deployment no longer advertises is withheld as the
    # listing withholds it; an alias is a display name, not a hosted model.
    if model_id not in aliases and withheld_as_unadvertised(config, scope, normalize_pricing_key(config, model_id)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{model_id}' not found")

    # An alias resolves to its own entry, with pricing read from the resolved
    # target so the underlying provider/model stays hidden. Only the target's own
    # rows are loaded rather than the whole pricing table.
    alias_target = aliases.get(model_id)
    if alias_target is not None:
        pricing_map = await get_pricing_map(db, model_keys=pricing_key_candidates(config, alias_target))
        return alias_model(
            config,
            model_id,
            alias_target,
            normalized_pricing_lookup(config, pricing_map),
            models_dev=await load_catalog_metadata(config),
            organization_id=scope.organization_id,
        )

    # Check the pricing table first.
    pricing = await latest_price_version(db, model_id)

    # Check the discovery cache for this model. Parse provider from model_id
    # ("provider:model_name") for a targeted lookup instead of scanning all
    # cached providers.
    #
    # Read stale-tolerantly, matching the listing above, because nothing on the
    # request path renews ``cached_at`` any more: the refresher sleeps its
    # interval *after* each round finishes, so an entry stored at T is already
    # expired when the next round starts and stays expired until that round's
    # dials complete. A TTL-bounded peek here would 404 a model that GET
    # /api/v1/models is listing in the same instant, for any provider model with no
    # pricing row and no models.dev fallback. This endpoint never dials, so
    # serving the last known answer is the only way to agree with the listing.
    discovered_model = None
    discovered_provider = None
    if config.model_discovery and ":" in model_id:
        provider_prefix, model_name = model_id.split(":", 1)
        cache = get_model_cache()
        if background_discovery_enabled(config):
            stale = cache.stale(provider_prefix)
            cached_models = stale.models if stale is not None and stale.error is None else None
        else:
            cached_models = cache.get(provider_prefix, config.model_cache_ttl_seconds)
        if cached_models is not None:
            for model in cached_models:
                if model.id == model_name:
                    discovered_model = model
                    discovered_provider = provider_prefix
                    break

    if not pricing and not discovered_model:
        # Neither priced nor discoverable, yet the gateway may still serve this
        # model and bill it at the models.dev default: request-time lookup
        # consults the same fallback. Reporting 404 for a model that is being
        # charged for is the lie phase 3 of the listing exists to avoid, so
        # answer with the effective rate when there is one.
        fallback = ModelObject(id=model_id, created=0, owned_by=owner_from_key(model_id))
        apply_default_pricing(fallback)
        if fallback.pricing is not None:
            apply_model_metadata(
                config, await load_catalog_metadata(config), fallback, organization_id=scope.organization_id
            )
            return mark_deployment_managed(
                config, fallback, deployment_supplied_providers=scope.deployment_supplied_providers
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found",
        )

    # Build the response, merging both sources.
    if discovered_model:
        assert discovered_provider is not None
        model_key = f"{discovered_provider}:{discovered_model.id}"
        obj = ModelObject(
            id=model_key,
            created=created_timestamp(discovered_model),
            owned_by=discovered_provider,
            pricing=pricing_info(pricing) if pricing else None,
            pricing_source="configured" if pricing else "none",
        )
        apply_default_pricing(obj)
        apply_model_metadata(config, await load_catalog_metadata(config), obj, organization_id=scope.organization_id)
        return mark_deployment_managed(config, obj, deployment_supplied_providers=scope.deployment_supplied_providers)

    # Pricing-only model (no discovery data).
    assert pricing is not None
    obj = model_from_pricing(pricing)
    apply_model_metadata(config, await load_catalog_metadata(config), obj, organization_id=scope.organization_id)
    return mark_deployment_managed(config, obj, deployment_supplied_providers=scope.deployment_supplied_providers)
