import calendar
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal, NamedTuple

from pydantic import BaseModel, Field
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.private_inference import PrivateInference
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.money import as_float
from gateway.models.pricing import MODEL_KIND, ModelPricing, PriceRow, PriceSource, rates_of
from gateway.models.pricing_schemas import PricingTier
from gateway.models.routing import PolicySpec
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.model_provider_port import NO_ORGANIZATION, HostedModels, ModelProviderPort
from gateway.repositories.organizations import BootstrapMarkerRepository
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.alias_service import effective_aliases
from gateway.services.catalog import (
    ModelArchitecture,
    ModelReasoning,
    ModelType,
    apply_model_metadata,
    load_catalog_metadata,
)
from gateway.services.identity import DeploymentAdministrationAccess
from gateway.services.model_access import is_model_allowed, resolve_request_allowlist, workspace_serves_target
from gateway.services.model_discovery_service import background_discovery_enabled, discover_all_models
from gateway.services.organization_pricing_service import OrganizationPricingService
from gateway.services.organizations import BootstrapOperatorMarker
from gateway.services.policy_store import effective_policies
from gateway.services.pricing_service import (
    GATEWAY_TOOL_PRICING_PROVIDER,
    OverridePeriod,
    default_model_pricing,
    default_pricing_enabled,
    default_pricing_reference,
    legacy_tool_price_keys,
    load_organization_override_index,
    normalize_effective_at,
    pricing_key_forms,
    resolve_organization_override,
)
from gateway.services.provider_kwargs import (
    is_deployment_instance_key,
    normalize_pricing_key,
    split_selector,
)
from gateway.services.providers import (
    filter_names_of,
    hosted_implementation,
    load_request_provider_filter,
    narrow_hosted_models,
    org_provider_filter,
    org_provider_filter_refusal,
    workspace_provider_filters,
    workspace_requires_zero_data_retention,
)
from gateway.services.tenancy.org_provider_key_service import OrgProviderKeyService
from gateway.services.tenancy.organization_model_access import (
    hosted_allowlist_entries,
    resolve_default_workspace_offered_keys,
    resolve_hosted_models,
    resolve_organization_byo_providers,
    resolve_organization_offered_keys,
    resolve_session_catalog_scope,
    resolve_workspace_byo_providers,
    resolve_workspace_offered_keys,
)
from gateway.services.workspace_scope import (
    lookup_default_workspace_id,
    organization_for_key_id,
    organization_for_workspace_id,
)
from gateway.types.key_scope import KeyScope
from gateway.types.model_endpoint import ModelEndpoint
from gateway.types.models_dev import ModelsDevCatalog
from gateway.types.price_rates import RatesDocument, stored_rates
from gateway.types.price_unit import PriceUnit

if TYPE_CHECKING:
    from any_llm.types.model import Model

    from gateway.services.providers import HostedProviderService


# Aliases hide the underlying provider, so the gateway is named as owner.
ALIAS_OWNED_BY = "otari"


class ModelPricingInfo(BaseModel):
    """Pricing information for a model."""

    input_price_per_million: float
    output_price_per_million: float
    cache_read_price_per_million: float | None = None
    cache_write_price_per_million: float | None = None
    # Stays on pydantic's smart union: left_to_right would write null price keys per tier and reject
    # catalog-derived tiers.
    pricing_tiers: Sequence[PricingTier | dict[str, float | int]] = Field(default_factory=list)
    # A gateway-run tool's row is per million requests, so a reader assuming tokens would be wrong
    # by the whole unit.
    unit: PriceUnit = "token"
    rates: RatesDocument | None = Field(
        default=None,
        description=(
            "Every price of the row as a models.dev cost block: each modality's input and output price with its "
            "unit, web_search, and the overrides and multipliers that change a price when a condition holds. "
            "The fields above are its text view. Null where the stored block cannot be read."
        ),
    )


def _deployment_access(db: AsyncSession) -> DeploymentAdministrationAccess:
    return DeploymentAdministrationAccess(
        UserRepository(db),
        OrganizationMemberRepository(db),
        BootstrapOperatorMarker(BootstrapMarkerRepository(db)),
    )


def pricing_info(pricing: PriceRow) -> ModelPricingInfo:
    try:
        rates: RatesDocument | None = stored_rates(rates_of(pricing))
    except ValueError:
        logger.warning("The rates of %s cannot be read for the catalog", pricing.model_key)
        rates = None
    return ModelPricingInfo(
        input_price_per_million=float(pricing.input_price_per_million),
        output_price_per_million=float(pricing.output_price_per_million),
        cache_read_price_per_million=as_float(pricing.cache_read_price_per_million),
        cache_write_price_per_million=as_float(pricing.cache_write_price_per_million),
        pricing_tiers=pricing.pricing_tiers or [],
        # A transient row (default, override) lacks the column default an insert applies, so unit
        # reads back None.
        unit=pricing.unit or "token",
        rates=rates,
    )


class ModelObject(BaseModel):
    """OpenAI-compatible model object."""

    id: str
    object: str = "model"
    created: int
    owned_by: str
    pricing: ModelPricingInfo | None = None
    # One of organization, configured, default (models.dev, when default_pricing is on), dynamic
    # (policy priced per request) or none.
    pricing_source: str = "none"
    # Limits come from the live models.dev catalog (context also from the pricing snapshot),
    # independent of default_pricing; None where unknown.
    context_window: int | None = None
    max_output_tokens: int | None = None
    # Capabilities come from models.dev; None means unknown, not unsupported.
    name: str | None = None
    supported_parameters: list[str] | None = None
    architecture: ModelArchitecture | None = None
    reasoning: ModelReasoning | None = None
    type: ModelType | None = None
    # None for an alias, whose target they would name.
    description: str | None = None
    release_date: str | None = None
    knowledge_cutoff: str | None = None
    deployment_managed: bool = Field(
        default=False,
        description=(
            "Whether the deployment pays for this model in at least one of the caller's organization's "
            "workspaces, so the organization may not set its own rate for it. True for a configured provider "
            "instance regardless of caller. False for an alias or policy, which is a name rather than a model."
        ),
    )
    private_inference: "list[PrivateOffering] | None" = None
    private_only: bool | None = None
    own_key: bool | None = Field(
        default=None,
        description=(
            "Whether a request for this model is tried first on the organization's own provider key. It can still "
            "fall back to an offering that needs funds here, as when the key is failing. Sent only where it is true, "
            "to a caller acting in one workspace."
        ),
    )
    endpoints: list[ModelEndpoint] | None = Field(
        default=None,
        description=(
            "The routes, below the API base, that models.dev says the offering tried first takes. Listed under a "
            "catalog id only."
        ),
    )


class PrivateOffering(PrivateInference):
    """One private offering of a listed model."""

    selector: str = Field(description="The offering's `instance:model` selector.")
    pricing: ModelPricingInfo | None = None


ModelObject.model_rebuild()


def mark_deployment_managed(
    config: GatewayConfig, model: ModelObject, *, deployment_supplied_models: HostedModels
) -> ModelObject:
    # The roster answer, for a caller with no organization whose rate the flag
    # could withhold. A caller with one is marked by
    # ``mark_deployment_managed_models`` from the rate gate's own decision.
    model.deployment_managed = is_deployment_instance_key(config, model.id) or served_on_deployment_key(
        deployment_supplied_models, model.id
    )
    return model


def owner_from_key(model_key: str) -> str:
    provider, separator, _ = model_key.partition(":")
    return provider if separator else "unknown"


def created_timestamp(model: "Model") -> int:
    """Model.created is typed int but the OpenAI SDK skips validation, so a provider reporting null
    reaches us as is; raising would fail the listing.
    """
    try:
        return int(model.created)
    except (TypeError, ValueError):
        return 0


def model_from_pricing(pricing: ModelPricing) -> ModelObject:
    created = int(calendar.timegm(pricing.created_at.utctimetuple()))
    return ModelObject(
        id=pricing.model_key,
        created=created,
        owned_by=owner_from_key(pricing.model_key),
        pricing=pricing_info(pricing),
        pricing_source="configured",
    )


def alias_model(
    config: GatewayConfig,
    alias: str,
    target: str,
    pricing_lookup: dict[str, ModelPricing],
    *,
    models_dev: ModelsDevCatalog | None,
    organization_id: uuid.UUID | None = None,
) -> ModelObject:
    """Priced from the target's canonical key so an alias shows the real price without revealing the
    provider/model.
    """
    canonical_target = normalize_pricing_key(config, target)
    pricing = pricing_lookup.get(canonical_target)
    obj = ModelObject(
        id=alias,
        created=0,
        owned_by=ALIAS_OWNED_BY,
        pricing=pricing_info(pricing) if pricing else None,
        pricing_source="configured" if pricing else "none",
    )
    # Priced from the target, never the display name, or an alias to an unpriced model would show no
    # price while billing the default.
    apply_default_pricing(obj, pricing_selector=canonical_target)
    # Limits and capabilities come from the target too; they do not reveal it, but its display name
    # would.
    apply_model_metadata(
        config,
        models_dev,
        obj,
        metadata_selector=canonical_target,
        with_name=False,
        organization_id=organization_id,
    )
    return obj


def alias_target_keys(config: GatewayConfig, aliases: dict[str, str]) -> set[str]:
    return {normalize_pricing_key(config, target) for target in aliases.values()}


def dynamic_policy_model(policy_name: str) -> ModelObject:
    """A dynamic policy has no single price; it reports pricing_source dynamic and null pricing
    rather than guess the default candidate's.
    """
    return ModelObject(
        id=policy_name,
        created=0,
        owned_by=ALIAS_OWNED_BY,
        pricing=None,
        pricing_source="dynamic",
    )


def catalog_aliases(
    config: GatewayConfig,
    *,
    caller_user_id: str | None,
    caller_workspace_id: uuid.UUID | None,
    workspace_layer: bool,
) -> dict[str, str]:
    """An alias name is not filtered by the model allow-list, since its target can be one every
    tenant may reach.
    """
    if not workspace_layer:
        return dict(config.aliases)
    return effective_aliases(config, caller_user_id, workspace_id=caller_workspace_id)


def policy_catalog_entries(
    config: GatewayConfig,
    caller_user_id: str | None,
    caller_workspace_id: uuid.UUID | None,
    *,
    workspace_layer: bool = True,
) -> tuple[dict[str, str], dict[str, PolicySpec]]:
    """Reads through effective_policies so stored and user-scoped policies are listed as they apply
    at request time.
    """
    if not workspace_layer:
        policies = dict(config.routing.policies) if config.routing.enabled else {}
    else:
        policies = effective_policies(config, caller_user_id, workspace_id=caller_workspace_id)
    static: dict[str, str] = {}
    dynamic: dict[str, PolicySpec] = {}
    for name, spec in policies.items():
        if spec.is_dynamic:
            dynamic[name] = spec
        else:
            static[name] = spec.default_target
    return static, dynamic


def pricing_key_candidates(config: GatewayConfig, target: str) -> list[str]:
    """Rows predating canonical writes may still use the legacy provider/model separator."""
    canonical = normalize_pricing_key(config, target)
    return sorted({target, canonical, canonical.replace(":", "/", 1)})


def normalized_pricing_lookup(config: GatewayConfig, pricing_map: dict[str, ModelPricing]) -> dict[str, ModelPricing]:
    return {normalize_pricing_key(config, key): row for key, row in pricing_map.items()}


def apply_default_pricing(obj: ModelObject, pricing_selector: str | None = None) -> None:
    """Database pricing always wins; pricing_selector prices an alias from its target."""
    if obj.pricing is not None or not default_pricing_enabled():
        return
    selector = pricing_selector if pricing_selector is not None else obj.id
    provider_part, separator, model_part = selector.partition(":")
    provider = provider_part if separator else None
    model_name = model_part if separator else selector
    default = default_model_pricing(provider, model_name, normalize_effective_at(None))
    if default is not None:
        obj.pricing = pricing_info(default)
        obj.pricing_source = "default"


async def get_pricing_map(
    db: AsyncSession,
    provider_filter: str | None = None,
    model_keys: Sequence[str] | None = None,
) -> dict[str, ModelPricing]:
    """Model-kind rows at the rate in force, or the earliest scheduled one where none is yet, the rule
    current_rates_page follows. A tool price is not a model.
    """
    lookup_time = normalize_effective_at(None)
    latest_effective = (
        select(
            ModelPricing.model_key.label("model_key"),
            func.coalesce(
                func.max(case((ModelPricing.effective_at <= lookup_time, ModelPricing.effective_at))),
                func.min(ModelPricing.effective_at),
            ).label("effective_at"),
        )
        .where(ModelPricing.kind == MODEL_KIND)
        .group_by(ModelPricing.model_key)
        .subquery()
    )

    stmt = select(ModelPricing).join(
        latest_effective,
        (ModelPricing.kind == MODEL_KIND)
        & (ModelPricing.model_key == latest_effective.c.model_key)
        & (ModelPricing.effective_at == latest_effective.c.effective_at),
    )

    if provider_filter:
        # Stored keys may use the canonical provider:model or the legacy provider/model form.
        stmt = stmt.where(
            ModelPricing.model_key.startswith(f"{provider_filter}:")
            | ModelPricing.model_key.startswith(f"{provider_filter}/")
        )

    if model_keys is not None:
        stmt = stmt.where(ModelPricing.model_key.in_(model_keys))

    stmt = stmt.order_by(ModelPricing.model_key)
    result = await db.execute(stmt)
    pricings = result.scalars().all()
    return {p.model_key: p for p in pricings}


def _one_spelling_per_model(config: GatewayConfig, pricing_map: dict[str, ModelPricing]) -> dict[str, ModelPricing]:
    """A model priced under both spellings keeps the one settlement bills: the canonical key, unless
    only the legacy key has a rate in force.
    """
    now = normalize_effective_at(None)
    kept = dict(pricing_map)
    for model_key, pricing in pricing_map.items():
        canonical = normalize_pricing_key(config, model_key)
        twin = pricing_map.get(canonical) if canonical != model_key else None
        if twin is None:
            continue
        legacy_wins = normalize_effective_at(pricing.effective_at) <= now < normalize_effective_at(twin.effective_at)
        kept.pop(canonical if legacy_wins else model_key, None)
    return kept


@dataclass(frozen=True)
class CatalogScope:
    allowlist: list[str] | None
    """``None`` is unrestricted."""

    reads_workspace_layer: bool
    """Whether the workspace-scoped alias and policy rows may be read at all.

    False only for a dashboard session that may not see the workspace those rows
    would come from. Every other caller keeps the layer it always read: an API
    key names its own workspace, and a master key reads the deployment's default,
    which is where its own writes land.
    """

    deployment_supplied_models: HostedModels
    """Hosted models the deployment pays for in at least one of the organization's workspaces.

    The pricing question, decided organization-wide and per model. What the caller
    reaches on the deployment's key from where they dispatch is
    ``deployment_key_models``; the two differ for a workspace that calls the same
    provider on the organization's own key.
    """

    offered_keys: frozenset[str]
    """Selectors the caller's organization offers on its own provider keys.

    Listed by nothing else. Discovery (phase 1) dials ``config.providers``
    instances, and the pricing-only pass (phase 2) lists keys the *deployment*
    price list names, so a model an organization adopted on its own credential is
    permitted by the allow-list and published by neither. See phase 2b.
    """

    hosted_keys: frozenset[str] = frozenset()
    """Selectors a hosted provider switched on and the caller reaches on the deployment's key.

    Listed by nothing else either: discovery does not dial a hosted provider,
    so without these an unpriced model switched on would be served and listed
    nowhere. See phase 2b.
    """

    hosted_models: HostedModels = field(default_factory=dict)
    """What the hosted port advertises, for the phase-2 withhold.

    Filled for every API key and for an operator session, whose narrowing is
    this or nothing. A non-operator session carries the same narrowing in its
    allow-list instead and is left empty here: narrowing it twice would hide,
    from an organization holding its own key for the provider, a model it
    reaches on that key.
    """

    byo_providers: frozenset[str] = frozenset()
    """Providers the caller reaches on a key of its own, which the withhold leaves alone.

    Any workspace's key for an operator, who is answered from the whole
    organization; the key active in the caller's own workspace for an API key
    and for the master key, which dispatch from one workspace.
    """

    withheld_providers: frozenset[str] = frozenset()
    """Hosted providers the deployment serves that the caller's organization may not reach.

    A provider restricted to another organization is absent from this caller's
    hosted view, which phase 2 would otherwise read as "says nothing" and list
    its priced models anyway.
    """

    withhold_unserved: bool = False
    """Whether a priced model nothing would serve this caller is withheld too.

    Set for an organization API key on a deployment that hosts at least one
    provider, whose view is otherwise the whole price list: a provider the
    operator switched off or deleted leaves its rates behind, and without this
    they would keep listing models dispatch refuses. A non-operator session is
    narrowed by its allow-list instead, and the deployment's own callers see its
    whole price list. A deployment hosting nothing lists its price list as it
    always has.
    """

    deployment_key_models: HostedModels = field(default_factory=dict)
    """What the caller reaches on a deployment-owned key, by provider, for the credential label.

    The hosted roster less every provider the organization's own key serves
    wherever this caller dispatches from. Wider than
    ``deployment_supplied_models`` for an operator, who may price a hosted
    model and so sees it unflagged, but still does not hold its key.
    """

    organization_id: uuid.UUID | None = None
    """The organization whose ``offered_keys`` these are, whose own keys say how their servers serve each model."""

    deployment_supplied_organization_id: uuid.UUID | None = None
    """The organization whose rate the flag withholds, when there is one.

    Set for a session answered as an organization and for a non-master API
    key, whose flag must agree with the rate gate. An operator who selected
    a workspace is answered as that workspace's organization, so it is set
    for them too and their hosted models are flagged as the organization's
    are. Left unset for an operator viewing the deployment as a whole, a
    master key and a visitor, who are marked from the roster in
    ``deployment_supplied_models``.
    """


def served_on_deployment_key(hosted_models: HostedModels, model_key: str) -> bool:
    """Decided per model, not per provider: a model the port does not advertise is reached on the
    organization's own key or not at all.
    """
    split = split_selector(model_key)
    if split is None:
        return False
    provider, model = split
    if provider not in hosted_models:
        return False
    roster = hosted_models[provider]
    return roster is None or model in roster


def _listed_hosted_keys(hosted_models: HostedModels) -> frozenset[str]:
    """A provider that advertises no particular models names none; whatever is priced on it is
    listed already.
    """
    entries = hosted_allowlist_entries(hosted_models, frozenset(hosted_models))
    return frozenset(entry for entry in entries if not entry.endswith(":*"))


def _without(hosted_models: HostedModels, providers: frozenset[str]) -> HostedModels:
    return {provider: roster for provider, roster in hosted_models.items() if provider not in providers}


async def mark_deployment_managed_models(
    db: AsyncSession,
    config: GatewayConfig,
    models: Sequence[ModelObject],
    *,
    scope: CatalogScope,
    model_provider: ModelProviderPort | None,
    unflagged_ids: frozenset[str] = frozenset(),
) -> None:
    """Flag each model from the same per-model decision as the rate gate.

    The roster answers for the models it names: ``deployment_supplied_models``
    already drops a provider the organization's own key serves in every
    workspace, so a roster model in it is the deployment's to price. Only a
    model the roster does not name needs the gate's per-model decision, since
    a hosted provider that serves unlisted models supplies a model its roster
    does not name and a roster flag would offer a rate edit the gate then
    refuses. Asking the port about every listed model instead would cost a
    query per hosted model on each catalog read. ``unflagged_ids`` are
    aliases and policies, which are names rather than models.
    """
    organization_id = scope.deployment_supplied_organization_id
    if organization_id is None:
        for model in models:
            mark_deployment_managed(config, model, deployment_supplied_models=scope.deployment_supplied_models)
            if model.id in unflagged_ids:
                model.deployment_managed = False
        return
    keys = {
        model.id: normalize_pricing_key(config, model.id)
        for model in models
        if model.id not in unflagged_ids and split_selector(model.id) is not None
    }
    supplied = {
        key for key in keys.values() if served_on_deployment_key(scope.deployment_supplied_models, key)
    }
    unlisted = set(keys.values()) - supplied
    if unlisted:
        pricing = OrganizationPricingService(db, config, model_provider=model_provider)
        supplied |= await pricing.deployment_supplied_keys(organization_id, unlisted)
    for model in models:
        model.deployment_managed = keys.get(model.id) in supplied


def withheld_as_unadvertised(config: GatewayConfig, scope: CatalogScope, model_key: str) -> bool:
    split = split_selector(model_key)
    if split is None:
        return False
    provider, model = split
    if is_deployment_instance_key(config, model_key) or provider in scope.byo_providers:
        return False
    if provider in scope.withheld_providers:
        return True
    if provider not in scope.hosted_models:
        # Nothing reaches an undeclared provider without a key of its own.
        return scope.withhold_unserved
    advertised = scope.hosted_models[provider]
    if advertised is None:
        return False
    return model not in advertised


async def hosted_providers_withheld_from(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    model_provider: ModelProviderPort | None,
) -> frozenset[str]:
    """Used for reads outside the catalog so a restricted provider's model names and rates are not
    published to every reader.
    """
    organization_id: uuid.UUID | None
    if session_identity is not None:
        if await _deployment_access(db).has_administration_access(session_identity):
            return frozenset()
        organization_id = session_identity.active_organization_id
    else:
        api_key, is_master_key = auth
        if is_master_key:
            return frozenset()
        organization_id = await organization_for_key_id(db, api_key.id if api_key is not None else None)
    every = frozenset(await resolve_hosted_models(model_provider, None))
    if not every:
        return frozenset()
    reachable = frozenset(await resolve_hosted_models(model_provider, organization_id or NO_ORGANIZATION))
    withheld = every - reachable - frozenset(config.providers)
    if withheld:
        withheld -= await resolve_organization_byo_providers(db, organization_id)
    return withheld


async def _operator_offered_keys(db: AsyncSession, identity: TenancyUser) -> frozenset[str]:
    if identity.active_organization_id is None:
        return frozenset()
    return await resolve_organization_offered_keys(db, identity.active_organization_id)


async def catalog_scope(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    anonymous: bool = False,
    model_provider: ModelProviderPort | None,
    include_offered: bool = True,
    workspace_id: uuid.UUID | None = None,
) -> CatalogScope:
    """include_offered=False omits offered models for the deployment-wide selector index, which
    reads every organization's offerings separately.
    """
    # A visitor sees only what the deployment itself serves, never anything belonging to a tenant.
    if anonymous:
        hosted_models = await resolve_hosted_models(model_provider, NO_ORGANIZATION)
        hosted = frozenset(hosted_models)
        allowlist = {f"{instance}:*" for instance in config.providers}
        allowlist |= hosted_allowlist_entries(hosted_models, hosted)
        return CatalogScope(
            allowlist=sorted(allowlist),
            reads_workspace_layer=False,
            deployment_supplied_models=hosted_models,
            offered_keys=frozenset(),
            hosted_keys=_listed_hosted_keys(hosted_models),
            deployment_key_models=hosted_models,
        )
    if session_identity is not None:
        if workspace_id is None and await _deployment_access(db).has_administration_access(session_identity):
            # Unrestricted still carries its own organization's offered models, not every
            # organization's and not none.
            organization_id: uuid.UUID | None = session_identity.active_organization_id
            hosted_models = await resolve_hosted_models(model_provider, organization_id)
            # Read only once something is advertised, since each key costs a decryption.
            operator_byo_providers: frozenset[str] = frozenset()
            organization_key_providers: frozenset[str] = frozenset()
            if hosted_models:
                operator_byo_providers = await resolve_organization_byo_providers(db, organization_id)
                if organization_id is not None:
                    organization_key_providers = await OrgProviderKeyService(db).get_byo_providers(
                        organization_id=organization_id
                    )
            deployment_key_models = _without(hosted_models, organization_key_providers)
            return CatalogScope(
                allowlist=None,
                reads_workspace_layer=True,
                deployment_supplied_models={},
                offered_keys=await _operator_offered_keys(db, session_identity) if include_offered else frozenset(),
                organization_id=organization_id,
                hosted_models=hosted_models,
                byo_providers=operator_byo_providers,
                # A key one workspace calls on leaves the deployment paying for the others, so only
                # a key every workspace calls on withholds a provider.
                deployment_key_models=deployment_key_models,
                hosted_keys=_listed_hosted_keys(deployment_key_models),
            )
        # Before the narrowing, which would otherwise read this worker's last snapshot.
        await load_request_provider_filter(db, session_identity.active_organization_id, workspace_id)
        scope = await resolve_session_catalog_scope(
            db, config, user=session_identity, model_provider=model_provider, workspace_id=workspace_id
        )
        return CatalogScope(
            allowlist=scope.allowlist,
            reads_workspace_layer=scope.reads_default_workspace,
            deployment_supplied_models=scope.deployment_supplied_models,
            offered_keys=scope.offered_keys if include_offered else frozenset(),
            hosted_keys=scope.hosted_keys,
            deployment_key_models=scope.deployment_key_models,
            organization_id=session_identity.active_organization_id,
            deployment_supplied_organization_id=session_identity.active_organization_id,
        )
    api_key, is_master_key = auth
    workspace_id = api_key.workspace_id if api_key is not None else None
    organization_id = None if workspace_id is None else await organization_for_workspace_id(db, workspace_id)
    hosted_models = await resolve_hosted_models(model_provider, None if is_master_key else organization_id)
    # Decided before the workspace narrowing below, as the session path decides it: the flag says
    # whether the organization may price the model, which is an organization-wide question. A
    # master key stays unflagged, because an operator may price any model.
    deployment_supplied_models: HostedModels = {}
    if not is_master_key and organization_id is not None and hosted_models:
        organization_byo_providers = await OrgProviderKeyService(db).get_byo_providers(organization_id=organization_id)
        deployment_supplied_models = _without(hosted_models, organization_byo_providers)
    if not is_master_key:
        await load_request_provider_filter(db, organization_id, workspace_id)
        hosted_models = narrow_hosted_models(hosted_models, workspace_id)
    withheld_providers: frozenset[str] = frozenset()
    deployment_hosts = frozenset[str]()
    if not is_master_key:
        deployment_hosts = frozenset(await resolve_hosted_models(model_provider, None))
    if organization_id is not None:
        withheld_providers = deployment_hosts - frozenset(hosted_models)
    # For the master key this is the default workspace; never read for the selector index's
    # deployment-wide view.
    byo_providers: frozenset[str] = frozenset()
    withhold_unserved = include_offered and bool(deployment_hosts)
    default_workspace_id = await lookup_default_workspace_id(db) if is_master_key and include_offered else None
    if (hosted_models or withhold_unserved) and include_offered:
        dispatch_workspace_id = default_workspace_id if is_master_key else workspace_id
        byo_providers = await resolve_workspace_byo_providers(db, dispatch_workspace_id)
    deployment_key_models = _without(hosted_models, byo_providers)
    if default_workspace_id is not None:
        organization_id = await organization_for_workspace_id(db, default_workspace_id)
    return CatalogScope(
        organization_id=organization_id if include_offered else None,
        allowlist=None if is_master_key else await resolve_request_allowlist(db, api_key),
        reads_workspace_layer=True,
        deployment_supplied_models=deployment_supplied_models,
        # A master key lands in the default workspace; a real key is shown what its own workspace's
        # organization offers.
        offered_keys=(
            frozenset()
            if not include_offered
            else await resolve_default_workspace_offered_keys(db)
            if is_master_key
            else await resolve_workspace_offered_keys(db, workspace_id)
        ),
        hosted_models=hosted_models,
        byo_providers=byo_providers,
        withheld_providers=withheld_providers,
        withhold_unserved=withhold_unserved,
        deployment_key_models=deployment_key_models,
        hosted_keys=_listed_hosted_keys(deployment_key_models),
        deployment_supplied_organization_id=None if is_master_key else organization_id,
    )


@dataclass
class MergedCatalog:
    models: dict[str, ModelObject]
    aliases: dict[str, str]
    dynamic_policies: dict[str, PolicySpec]
    discovered_keys: set[str]
    """The selectors phase 1 heard from a provider, as opposed to only priced."""
    deployment_key_models: HostedModels = field(default_factory=dict)
    """What the caller reaches on a deployment-owned key; see :attr:`CatalogScope.deployment_key_models`."""
    models_dev: ModelsDevCatalog | None = None
    """The models.dev catalog the limits were read from, for a reader that joins more of it."""
    alias_targets: set[str] = field(default_factory=set)
    """Canonical keys of the caller's alias targets, whether or not the listing withheld them."""


async def discovered_models(
    config: GatewayConfig, *, provider: str | None = None, cached_only: bool = False
) -> list[tuple[str, "Model"]]:
    """What a catalog build asks providers: it dials one never dialed on this worker, and every call when
    ``model_cache_ttl_seconds`` is 0. The models.dev catalog is read separately.
    """
    if not config.model_discovery:
        return []
    try:
        # Cache-only: forcing a fanout across every provider is an operator action, so the
        # listing has no refresh.
        return await discover_all_models(
            config,
            provider_filter=provider,
            serve_stale=background_discovery_enabled(config),
            cached_only=cached_only,
        )
    except Exception:
        logger.exception("Model discovery failed unexpectedly")
        return []


async def build_merged_catalog(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    provider: str | None = None,
    anonymous: bool = False,
    cached_only: bool = False,
    model_provider: ModelProviderPort | None,
    include_offered: bool = True,
    withhold_alias_targets: bool = True,
    workspace_id: uuid.UUID | None = None,
    discovered: list[tuple[str, "Model"]] | None = None,
) -> MergedCatalog:
    """withhold_alias_targets=False keeps an alias's target listed, or a real-models-only reader
    would list the model nowhere once aliased. ``discovered`` is what ``discovered_models`` returned
    for this ``provider``, read beforehand so this call dials nothing.
    """
    # Aliases are scoped to the caller's workspace and user layer; a master key sees the configured
    # layer plus the default workspace's.
    caller_user_id = auth[0].user_id if auth[0] is not None else None
    caller_workspace_id = auth[0].workspace_id if auth[0] is not None else None
    # Scope is resolved first because it decides whether workspace-scoped rows may be read at all.
    scope = await catalog_scope(
        db,
        config,
        auth=auth,
        session_identity=session_identity,
        anonymous=anonymous,
        model_provider=model_provider,
        include_offered=include_offered,
        workspace_id=workspace_id,
    )
    await load_request_provider_filter(
        db, scope.organization_id, caller_workspace_id if session_identity is None else workspace_id
    )
    pricing_map = _one_spelling_per_model(config, await get_pricing_map(db, provider_filter=provider))
    # Snapshot before phase 1 pops matched keys; canonicalized because legacy provider/model rows
    # would otherwise never match their alias.
    pricing_lookup = normalized_pricing_lookup(config, pricing_map)
    # Read once so phases 2 and 3 agree if a write lands between them; a static policy counts as an
    # alias here.
    configured_aliases = catalog_aliases(
        config,
        caller_user_id=caller_user_id,
        caller_workspace_id=caller_workspace_id,
        workspace_layer=scope.reads_workspace_layer,
    )
    static_policies, dynamic_policies = policy_catalog_entries(
        config,
        caller_user_id,
        caller_workspace_id,
        workspace_layer=scope.reads_workspace_layer,
    )
    aliases = {**configured_aliases, **static_policies}
    # Alias targets are withheld from every phase so the name the alias hides is never published; a
    # policy's candidates are not withheld.
    targets = alias_target_keys(config, configured_aliases)
    alias_targets = targets if withhold_alias_targets else set()
    models_dev = await load_catalog_metadata(config, cached_only=cached_only)

    merged: dict[str, ModelObject] = {}
    discovered_keys: set[str] = set()

    if discovered is None:
        discovered = await discovered_models(config, provider=provider, cached_only=cached_only)
    for provider_name, model in discovered:
        model_key = f"{provider_name}:{model.id}"
        if normalize_pricing_key(config, model_key) in alias_targets:
            continue
        discovered_keys.add(model_key)
        pricing = pricing_map.pop(model_key, None) or pricing_map.pop(f"{provider_name}/{model.id}", None)
        merged[model_key] = ModelObject(
            id=model_key,
            created=created_timestamp(model),
            owned_by=provider_name,
            pricing=pricing_info(pricing) if pricing else None,
            pricing_source="configured" if pricing else "none",
        )

    # An alias target is skipped: billing forces it a pricing entry, and listing that entry would
    # expose the hidden name.
    legacy_tool_keys = legacy_tool_price_keys(config)
    for model_key, pricing in pricing_map.items():
        if model_key in merged or normalize_pricing_key(config, model_key) in alias_targets:
            continue
        if withheld_as_unadvertised(config, scope, model_key):
            continue
        # Tools priced under the reserved otari: provider are not models; listing one would read a
        # per-request rate as per-million-token.
        if model_key.startswith(f"{GATEWAY_TOOL_PRICING_PROVIDER}:"):
            continue
        # Tool rates still under the old <provider>:<instance> key are skipped too.
        if model_key in legacy_tool_keys:
            continue
        merged[model_key] = model_from_pricing(pricing)

    # Compared canonically, since a price stored under the legacy provider/model spelling would
    # otherwise list the model twice.
    listed = {normalize_pricing_key(config, model_key) for model_key in merged}
    hosted_only: set[str] = set()
    for model_key in sorted(scope.offered_keys | scope.hosted_keys):
        canonical = normalize_pricing_key(config, model_key)
        if canonical in listed or canonical in alias_targets:
            continue
        owner = owner_from_key(model_key)
        if provider is not None and owner != provider:
            continue
        if model_key not in scope.offered_keys:
            hosted_only.add(model_key)
        merged[model_key] = ModelObject(
            id=model_key,
            created=0,
            owned_by=owner,
            pricing=None,
            pricing_source="none",
        )

    # Defaults fill only unpriced models and run before aliases, whose display-name ids must never
    # be priced.
    for obj in merged.values():
        apply_default_pricing(obj)
        apply_model_metadata(config, models_dev, obj, organization_id=scope.organization_id)

    # With require_pricing on, the default just filled is all that makes a hosted model from phase
    # 2b callable.
    if config.require_pricing:
        for model_key in hosted_only:
            if merged[model_key].pricing is None:
                del merged[model_key]

    # Aliases are listed only unfiltered, so a ?provider= filter does not leak the alias mapping.
    if provider is None:
        for alias, target in aliases.items():
            merged[alias] = alias_model(
                config, alias, target, pricing_lookup, models_dev=models_dev, organization_id=scope.organization_id
            )
        for policy_name in dynamic_policies:
            merged[policy_name] = dynamic_policy_model(policy_name)

    # Matched on the canonical instance:model key; an alias is matched on its resolved target.
    key_allowlist = scope.allowlist
    if key_allowlist is not None:
        # A dynamic policy is listed when the key may use any candidate, since the compiler drops
        # the ones it cannot.
        dynamic_reachable = {
            name: [normalize_pricing_key(config, selector) for selector in spec.static_selectors()]
            for name, spec in dynamic_policies.items()
        }

        def _permitted(model_id: str) -> bool:
            candidates = dynamic_reachable.get(model_id)
            if candidates is not None:
                return any(is_model_allowed(key_allowlist, candidate) for candidate in candidates)
            target = aliases[model_id] if model_id in aliases else model_id
            return is_model_allowed(key_allowlist, normalize_pricing_key(config, target))

        merged = {mid: obj for mid, obj in merged.items() if _permitted(mid)}

    # Workspace narrowing reaches an alias or policy only through its target, so each is judged by
    # the gate dispatch applies. An organization's own filter applies without a workspace selected.
    narrowing_workspace = caller_workspace_id if session_identity is None else workspace_id
    organization_id = scope.organization_id
    org_filter = org_provider_filter(organization_id)
    slug_providers: dict[str, str] = {}
    if org_filter is not None and narrowing_workspace is None and organization_id is not None:
        slug_providers = await OrgProviderKeyService(db).slug_providers(organization_id)

    def org_filter_admits(target: str) -> bool:
        split = split_selector(target)
        if split is None:
            return True
        instance, model = split
        slug_provider = slug_providers.get(instance)
        return (
            org_provider_filter_refusal(
                organization_id,
                names=filter_names_of(instance, slug_provider),
                implementation=slug_provider
                or hosted_implementation(instance)
                or config.provider_instance_type(instance),
                model=model,
            )
            is None
        )

    if provider is None and (narrowing_workspace is not None or org_filter is not None):
        named = {alias: [aliases[alias]] for alias in aliases if alias in merged}
        named.update({name: list(spec.static_selectors()) for name, spec in dynamic_policies.items() if name in merged})

        def target_admitted(target: str) -> bool:
            normalized = normalize_pricing_key(config, target)
            if key_allowlist is not None and not is_model_allowed(key_allowlist, normalized):
                return False
            if narrowing_workspace is not None:
                return workspace_serves_target(config, narrowing_workspace, normalized)
            return org_filter_admits(normalized)

        merged = {
            mid: obj
            for mid, obj in merged.items()
            if mid not in named or any(target_admitted(target) for target in named[mid])
        }
    # A zero-data-retention workspace is refused every undeclared-provider model, so none is listed;
    # nor is a model on a provider, or by a maker, the organization's or workspace's filters exclude.
    if narrowing_workspace is not None and (
        workspace_requires_zero_data_retention(narrowing_workspace) or workspace_provider_filters(narrowing_workspace)
    ):
        merged = {
            mid: obj
            for mid, obj in merged.items()
            if mid in aliases
            or mid in dynamic_policies
            or workspace_serves_target(config, narrowing_workspace, normalize_pricing_key(config, mid))
        }
    elif narrowing_workspace is None and org_filter is not None:
        merged = {
            mid: obj
            for mid, obj in merged.items()
            if mid in aliases or mid in dynamic_policies or org_filter_admits(normalize_pricing_key(config, mid))
        }

    await mark_deployment_managed_models(
        db,
        config,
        list(merged.values()),
        scope=scope,
        model_provider=model_provider,
        unflagged_ids=frozenset(aliases) | frozenset(dynamic_policies),
    )

    return MergedCatalog(
        models=merged,
        aliases=aliases,
        dynamic_policies=dynamic_policies,
        discovered_keys=discovered_keys,
        deployment_key_models=scope.deployment_key_models,
        models_dev=models_dev,
        alias_targets=targets,
    )


async def build_real_model_catalog(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    anonymous: bool = False,
    model_provider: ModelProviderPort | None,
    workspace_id: uuid.UUID | None = None,
) -> MergedCatalog:
    """Keeps an alias's target, since hiding it would list the model nowhere once something aliases
    it.
    """
    return await build_merged_catalog(
        db,
        config,
        auth=auth,
        session_identity=session_identity,
        anonymous=anonymous,
        model_provider=model_provider,
        withhold_alias_targets=False,
        workspace_id=workspace_id,
    )


class ViewerPrice(NamedTuple):
    pricing: ModelPricingInfo | None
    source: PriceSource | None
    reference: str | None
    """What the rate can be traced to: the selector, or the dataset entry behind a default."""


def viewer_price(
    obj: ModelObject,
    overrides: dict[str, list[OverridePeriod]],
    *,
    instance: str,
    model_id: str,
    as_of: datetime,
) -> ViewerPrice:
    """Order matches settlement (find_model_pricing): organization override, deployment row,
    models.dev default; the last two are already in obj.
    """
    override = resolve_organization_override(overrides, pricing_key_forms(obj.id), as_of)
    if override is not None:
        return ViewerPrice(pricing_info(override), "organization", obj.id)
    if obj.pricing is not None and obj.pricing_source == "configured":
        return ViewerPrice(obj.pricing, "deployment", obj.id)
    if obj.pricing is not None and obj.pricing_source == "default":
        return ViewerPrice(obj.pricing, "defaults", default_pricing_reference(instance, model_id, as_of))
    return ViewerPrice(None, None, None)


async def viewer_organization(
    db: AsyncSession, caller: tuple[APIKey | None, bool] | None, session_identity: TenancyUser | None
) -> uuid.UUID | None:
    """Resolved as settlement does, never from the request: session's active organization, key's
    workspace, master key's default workspace.
    """
    if session_identity is not None:
        return session_identity.active_organization_id
    if caller is None:
        return None
    api_key, _ = caller
    return await organization_for_key_id(db, api_key.id if api_key is not None else None)


def viewer_reads_usage(caller: tuple[APIKey | None, bool] | None) -> bool:
    """An API key needs usage:read, so a key that only calls models learns nothing about what its
    organization spends.
    """
    if caller is None:
        return False
    api_key, _ = caller
    return api_key is None or KeyScope.USAGE_READ in api_key.scopes


@dataclass(frozen=True)
class ZeroDataRetention:
    hosted: frozenset[str]
    organization: frozenset[str]

    def declared(self, instance: str, served_on: Literal["deployment", "hosted", "organization"]) -> bool:
        """A config.yml instance carries no declaration."""
        if served_on == "hosted":
            return instance in self.hosted
        if served_on == "organization":
            return instance in self.organization
        return False


async def viewer_zero_data_retention(
    hosted_providers: "HostedProviderService",
    org_provider_keys: OrgProviderKeyService,
    organization_id: uuid.UUID | None,
) -> ZeroDataRetention:
    return ZeroDataRetention(
        hosted=await hosted_providers.zero_data_retention_names(organization_id=organization_id),
        organization=(
            await org_provider_keys.get_zero_data_retention_providers(organization_id=organization_id)
            if organization_id is not None
            else frozenset()
        ),
    )


@dataclass(frozen=True)
class DataLocations:
    hosted: dict[str, tuple[str, ...]]
    """By a hosted provider's name."""
    regions: dict[str, tuple[str, ...]]
    """By a region's name (``tokenhub@sg``), for an offering pinned to it."""

    def of(self, instance: str, served_on: Literal["deployment", "hosted", "organization"]) -> list[str]:
        """A pinned hosted region is not itself listed as a hosted provider; a config.yml instance
        or organization key never takes a location.
        """
        if served_on == "deployment":
            return []
        if served_on == "hosted" and instance in self.hosted:
            return sorted(set(self.hosted[instance]))
        return sorted(set(self.regions.get(instance, ())))


async def viewer_data_locations(
    hosted_providers: "HostedProviderService", organization_id: uuid.UUID | None, workspace_id: uuid.UUID | None = None
) -> DataLocations:
    declared = await hosted_providers.data_locations(organization_id=organization_id, workspace_id=workspace_id)

    def declared_only(found: dict[str, tuple[str | None, ...]]) -> dict[str, tuple[str, ...]]:
        return {name: tuple(each for each in locations if each is not None) for name, locations in found.items()}

    return DataLocations(hosted=declared_only(declared.providers), regions=declared_only(declared.regions))


async def apply_organization_pricing(
    db: AsyncSession,
    config: GatewayConfig,
    models: Sequence[ModelObject],
    aliases: dict[str, str],
    organization_id: uuid.UUID | None,
) -> None:
    """Settlement charges an organization's override first, so a listing stopping at the stored row
    or default would state a rate not billed.
    """
    if organization_id is None:
        return
    # Normalized because a model priced only under its legacy spelling is listed under that spelling.
    keys = {
        obj.id: normalize_pricing_key(config, aliases.get(obj.id, obj.id))
        for obj in models
        if obj.pricing_source != "dynamic"
    }
    overrides = await load_organization_override_index(
        db, organization_id, (form for key in keys.values() for form in pricing_key_forms(key))
    )
    if not overrides:
        return
    now = normalize_effective_at(None)
    for obj in models:
        key = keys.get(obj.id)
        override = resolve_organization_override(overrides, pricing_key_forms(key), now) if key else None
        if override is not None:
            obj.pricing = pricing_info(override)
            obj.pricing_source = "organization"
