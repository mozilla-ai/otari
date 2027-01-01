import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    HostedProviderServiceDep,
    ModelProviderPortDep,
    OrganizationServiceDep,
    OrgProviderKeyServiceDep,
    authentication_unavailable,
    detached_key,
    get_config,
    get_db,
    get_session_identity,
    listing_services_on,
    refuse_access_tokens,
    require_deployment_operator,
    verify_catalog_reader,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import private_inference_allowed
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, create_session, release_session
from gateway.core.single_flight import SingleFlightCache
from gateway.core.surface import Surface
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services.catalog import ModelType, apply_model_metadata, load_catalog_metadata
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
    discovered_models,
    get_pricing_map,
    mark_deployment_managed_models,
    model_from_pricing,
    normalized_pricing_lookup,
    owner_from_key,
    pricing_info,
    pricing_key_candidates,
    viewer_organization,
    withheld_as_unadvertised,
)
from gateway.services.model_access import is_model_allowed, resolve_request_allowlist
from gateway.services.model_catalog_service import (
    ModelCatalogEntry,
    background_catalog_enabled,
    build_metadata_map,
    load_models_dev_catalog,
)
from gateway.services.model_discovery_service import (
    background_discovery_enabled,
    discover_models_with_status,
    discovery_would_dial,
    get_model_cache,
)
from gateway.services.pricing_service import normalize_effective_at, price_in_effect, pricing_key_forms
from gateway.services.provider_kwargs import normalize_pricing_key
from gateway.services.selector_index_service import answered_by_listing, models_by_identity
from gateway.services.tenancy import OrganizationService, OrgProviderKeyService

if TYPE_CHECKING:
    from any_llm.types.model import Model

# Catalog reads sit on a separate router so adding a route defaults to operator-only; Depends
# caching runs verify_catalog_reader once.
operator_router = APIRouter(
    tags=["models"],
    dependencies=[Depends(require_deployment_operator)],
)
catalog_router = APIRouter(
    tags=["models"],
    dependencies=[Depends(verify_catalog_reader)],
)

SURFACE = Surface("models")

# An API key's listing is kept this long from the start of its build, on every worker. The master key
# and dashboard sessions are never served from it.
LISTING_CACHE_TTL_SECONDS = 5.0
LISTING_CACHE_MAX_ENTRIES = 64
# Builds are CPU-bound: run together, each finishes later and keeps less of its 5 seconds.
LISTING_MAX_CONCURRENT_BUILDS = 1
# Waiting and building together. Not `db_pool_timeout`: a deployment may set that below a build's own time.
LISTING_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class ListingKey:
    key_id: str
    user_id: str | None
    workspace_id: uuid.UUID
    allowlist: tuple[str, ...] | None
    provider: str | None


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


@catalog_router.get(
    "/models", response_model=ModelListResponse, response_model_exclude_none=True, openapi_extra=key_scope(None)
)
async def list_models(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
    provider: Annotated[
        str | None, Query(description="Only the models this provider instance serves, described as served there.")
    ] = None,
    workspace_id: Annotated[
        uuid.UUID | None,
        Query(description="For a signed-in caller, only the models a request billed to this workspace may call."),
    ] = None,
) -> ModelListResponse | Response:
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

    A model a request tries first on the organization's own provider key is marked
    `own_key`, for a caller acting in one workspace.

    A listing read with an API key can be a few seconds old, while the dashboard and the master key read the
    current state.
    """
    api_key = auth[0]
    if session_identity is not None or api_key is None:
        # A dashboard session or the master key is an operator reading back its own change.
        return ModelListResponse(
            data=await _listing(
                db,
                config,
                auth,
                session_identity,
                model_provider,
                org_provider_keys,
                organizations=organizations,
                provider=provider,
                workspace_id=workspace_id,
            )
        )
    # What an API key's listing depends on. Only `provider` comes from the query: the workspace it
    # names is ignored for a key, which lists for its own.
    allowlist = await resolve_request_allowlist(db, api_key)
    key = ListingKey(
        key_id=api_key.id,
        user_id=api_key.user_id,
        workspace_id=api_key.workspace_id,
        allowlist=None if allowlist is None else tuple(allowlist),
        provider=provider,
    )
    # The build lists with the allow-list in its key, from values copied before the request's session is
    # released: a failed release rolls back and expires `api_key`.
    caller = detached_key(api_key, allowlist)

    discovered: list[tuple[str, Model]] | None = None

    async def read_discovery() -> None:
        # Before the build's turn, so a provider that is slow to answer holds up no other listing.
        nonlocal discovered
        discovered = await discovered_models(config, provider=provider)

    async def build() -> bytes:
        # Its own session: the request's closes when the caller that began the build is done.
        async with create_session() as session:
            services = listing_services_on(request, session, config)
            listed = await _listing(
                session,
                config,
                (caller, False),
                None,
                services.model_provider,
                services.org_provider_keys,
                organizations=services.organizations,
                provider=provider,
                discovered=discovered,
            )
        # Kept as the body it is sent as, so a later call does not encode it again.
        return ModelListResponse(data=listed).model_dump_json(by_alias=True, exclude_none=True).encode()

    # Authentication has run. Waiting on a shared build must not hold the request's connection.
    await release_session(db)
    try:
        body = await _listing_cache(request).get(key, build, prepare=read_discovery)
    except DATABASE_ERRORS as exc:
        raise authentication_unavailable("db_error") from exc
    return Response(content=body, media_type="application/json")


def new_listing_cache(
    ttl_seconds: float = LISTING_CACHE_TTL_SECONDS, timeout_seconds: float = LISTING_TIMEOUT_SECONDS
) -> SingleFlightCache[ListingKey, bytes]:
    return SingleFlightCache(
        ttl_seconds=ttl_seconds,
        timeout_seconds=timeout_seconds,
        max_entries=LISTING_CACHE_MAX_ENTRIES,
        max_concurrent_builds=LISTING_MAX_CONCURRENT_BUILDS,
        group_of=lambda key: key.key_id,
    )


def _listing_cache(request: Request) -> SingleFlightCache[ListingKey, bytes]:
    cache: SingleFlightCache[ListingKey, bytes] | None = getattr(request.app.state, "models_listing", None)
    if cache is None:
        cache = new_listing_cache()
        request.app.state.models_listing = cache
    return cache


async def _listing(
    db: AsyncSession,
    config: GatewayConfig,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    model_provider: ModelProviderPort,
    org_provider_keys: OrgProviderKeyService,
    *,
    organizations: OrganizationService,
    provider: str | None = None,
    workspace_id: uuid.UUID | None = None,
    discovered: list[tuple[str, "Model"]] | None = None,
) -> list[ModelObject]:
    catalog = await build_merged_catalog(
        db,
        config,
        auth=auth,
        session_identity=session_identity,
        provider=provider,
        model_provider=model_provider,
        withhold_alias_targets=False,
        workspace_id=workspace_id,
        discovered=discovered,
    )
    models = list(catalog.models.values())
    organization_id = await viewer_organization(db, auth, session_identity)
    await apply_organization_pricing(db, config, models, catalog.aliases, organization_id)
    slug_providers = await org_provider_keys.slug_providers(organization_id) if organization_id is not None else {}
    serving_workspace_id = None
    if auth[0] is not None:
        serving_workspace_id = auth[0].workspace_id
    elif session_identity is not None:
        serving_workspace_id = workspace_id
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
        own_key_providers=await org_provider_keys.get_workspace_byo_providers(workspace_id=serving_workspace_id)
        if serving_workspace_id is not None
        else frozenset(),
    )


# Must be mounted before GET /models/{model_id:path}, which would match first; a model literally
# named discoverable is unreachable there.
@operator_router.get("/models/discoverable")
async def list_discoverable_models(
    request: Request,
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
    An access token may not: it is refused on ``refresh=true``, on a configuration
    that dials on every read (``model_cache_ttl_seconds`` 0 or ``model_discovery``
    off), and on a provider the cache holds nothing for yet, since reading the
    cache never covers the cost of those.
    """
    serve_stale = background_discovery_enabled(config) and not refresh
    if await discovery_would_dial(config, hosted=hosted.discovery_dials, refresh=refresh):
        refuse_access_tokens(request)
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
    config: Annotated[GatewayConfig, Depends(get_config)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    organizations: OrganizationServiceDep,
) -> ModelObject:
    """Get details for a specific model, by catalog id, alias or `instance:model` selector.

    A value the gateway does not know is omitted rather than sent as null.
    """
    scope, aliases = await _caller_scope(db, config, auth, session_identity, model_provider)
    if answered_by_listing(model_id, aliases):
        listed = await _listing(
            db, config, auth, session_identity, model_provider, org_provider_keys, organizations=organizations
        )
        found = next((obj for obj in listed if obj.id == model_id), None)
        if found is not None:
            return found
    obj = await _find_model(db, config, model_id, scope, aliases, model_provider)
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
    api_key, _is_master_key = auth
    scope = await catalog_scope(db, config, auth=auth, session_identity=session_identity, model_provider=model_provider)
    aliases = catalog_aliases(
        config,
        caller_user_id=api_key.user_id if api_key is not None else None,
        caller_workspace_id=api_key.workspace_id if api_key is not None else None,
        workspace_layer=scope.reads_workspace_layer,
    )
    return scope, aliases


async def _find_model(
    db: AsyncSession,
    config: GatewayConfig,
    model_id: str,
    scope: CatalogScope,
    aliases: dict[str, str],
    model_provider: ModelProviderPort,
) -> ModelObject:
    # A denied model returns 404, indistinguishable from a missing one, so this endpoint cannot
    # probe an allow-list.
    key_allowlist = scope.allowlist
    if key_allowlist is not None:
        target = aliases.get(model_id, model_id)
        if not is_model_allowed(key_allowlist, normalize_pricing_key(config, target)):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{model_id}' not found")
    if model_id not in aliases and withheld_as_unadvertised(config, scope, normalize_pricing_key(config, model_id)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{model_id}' not found")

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

    # The key forms settlement tries, in its order, so the rate shown is the one billed.
    forms = pricing_key_forms(model_id)
    pricing = await price_in_effect(db, forms, normalize_effective_at(None))
    if pricing is None:
        scheduled = await get_pricing_map(db, model_keys=forms)
        pricing = next((scheduled[form] for form in forms if form in scheduled), None)

    # Read stale-tolerantly like the listing: the refresher sleeps after each round, so a TTL-bound
    # peek would 404 models the listing shows.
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
        # A model with no price or discovery may still be served and billed at the models.dev
        # default, so answer with that rate rather than 404.
        fallback = ModelObject(id=model_id, created=0, owned_by=owner_from_key(model_id))
        apply_default_pricing(fallback)
        if fallback.pricing is not None:
            apply_model_metadata(
                config, await load_catalog_metadata(config), fallback, organization_id=scope.organization_id
            )
            await mark_deployment_managed_models(db, config, [fallback], scope=scope, model_provider=model_provider)
            return fallback
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found",
        )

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
        await mark_deployment_managed_models(db, config, [obj], scope=scope, model_provider=model_provider)
        return obj

    assert pricing is not None
    obj = model_from_pricing(pricing).model_copy(update={"id": model_id, "owned_by": owner_from_key(model_id)})
    apply_model_metadata(config, await load_catalog_metadata(config), obj, organization_id=scope.organization_id)
    await mark_deployment_managed_models(db, config, [obj], scope=scope, model_provider=model_provider)
    return obj
