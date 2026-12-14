"""The merged catalog: every selector one caller may be shown, before presentation.

Discovery, stored prices, the models.dev defaults, aliases and routing
policies folded into one view, scoped to the caller who asked. Two surfaces
read it and must not disagree about which selectors exist or which of them a
caller may see: the flat, OpenAI-shaped listing, and the catalog grouped by
model.

The wire shapes live here with the build because both surfaces serve them.
"""

import calendar
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

from any_llm.exceptions import AnyLLMError
from pydantic import BaseModel, Field
from sqlalchemy import func, select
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
    resolve_catalog_selector,
)
from gateway.services.identity import DeploymentAdministrationAccess
from gateway.services.model_access import is_model_allowed, resolve_request_allowlist, workspace_serves_target
from gateway.services.model_discovery_service import background_discovery_enabled, discover_all_models
from gateway.services.organizations import BootstrapOperatorMarker
from gateway.services.policy_store import effective_policies, is_workspace_policy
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
    resolve_provider_selector,
    split_selector,
)
from gateway.services.providers import HostedRegionIndex, narrow_hosted_models, workspace_requires_zero_data_retention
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
    session_manages_workspace,
    visible_model_access_workspace,
)
from gateway.services.workspace_scope import (
    lookup_default_workspace_id,
    organization_for_key_id,
    organization_for_workspace_id,
)
from gateway.types.key_scope import KeyScope
from gateway.types.models_dev import ModelsDevCatalog
from gateway.types.price_rates import RatesDocument, stored_rates
from gateway.types.price_unit import PriceUnit

if TYPE_CHECKING:
    from any_llm.types.model import Model

    from gateway.services.providers import HostedProviderService


# ``owned_by`` reported for alias entries. Aliases intentionally hide the
# underlying provider, so the gateway itself is named as the owner rather than
# the real upstream.
ALIAS_OWNED_BY = "otari"


class ModelPricingInfo(BaseModel):
    """Pricing information for a model."""

    input_price_per_million: float
    output_price_per_million: float
    cache_read_price_per_million: float | None = None
    cache_write_price_per_million: float | None = None
    # The same tiers SetPricingRequest accepts, so the response says what the
    # request already promised. The permissive arm stays for the same reason as
    # the billing shapes on a usage row, with one addition specific to here:
    # dropping it would make Pydantic validate every stored tier against
    # PricingTier's rules on read, which is validation this field never used to
    # do, so a rule tightened later would turn old rows into a 500 on the listing.
    #
    # Deliberately left on pydantic's smart union, unlike the charge lines in
    # schemas/usage_and_telemetry.py, which pin `union_mode="left_to_right"`. Smart mode takes
    # the dict arm for a stored tier, which is what keeps the wire format clean.
    # Do not "make it consistent" by adding left_to_right here: PricingTier is
    # not one of the defaulted shapes, so it would write four null price keys per
    # tier, and it would start rejecting the catalog-derived tiers that
    # pricing_service._pricing_tiers emits (a `min_input_tokens` of 0 fails
    # `gt=0`, and a tier with no rate override fails validate_has_rate_override).
    pricing_tiers: Sequence[PricingTier | dict[str, float | int]] = Field(default_factory=list)
    # What the rates are per. A gateway-run tool's row is per million requests,
    # and a reader that assumed tokens would be wrong by the whole unit; the
    # catalog never lists one, but the field travels with the price so a caller
    # reading one model is told too.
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
    """Build the reader that says whether a caller operates the deployment."""
    return DeploymentAdministrationAccess(
        UserRepository(db),
        OrganizationMemberRepository(db),
        BootstrapOperatorMarker(BootstrapMarkerRepository(db)),
    )


def pricing_info(pricing: PriceRow) -> ModelPricingInfo:
    """The wire shape of one stored, default, or override price row."""
    try:
        rates: RatesDocument | None = stored_rates(rates_of(pricing))
    except ValueError:
        # One unreadable block costs its own detail, not the listing it is on.
        logger.warning("The rates of %s cannot be read for the catalog", pricing.model_key)
        rates = None
    return ModelPricingInfo(
        input_price_per_million=float(pricing.input_price_per_million),
        output_price_per_million=float(pricing.output_price_per_million),
        cache_read_price_per_million=as_float(pricing.cache_read_price_per_million),
        cache_write_price_per_million=as_float(pricing.cache_write_price_per_million),
        pricing_tiers=pricing.pricing_tiers or [],
        # A transient row (a default, an override) is built without the column
        # default that an insert would apply, so it reads back None here.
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
    # Where ``pricing`` came from: "organization" (the caller's organization's
    # own rate), "configured" (DB), "default" (models.dev fallback, only when
    # default_pricing is enabled), "dynamic" (a policy priced per request), or "none".
    pricing_source: str = "none"
    # Token limits (see ``model_limits``): the context window from the live models.dev
    # catalog, then the pricing snapshot; the output limit from the live catalog alone.
    # Metadata only, independent of the default_pricing toggle; ``None`` where neither knows one.
    context_window: int | None = None
    max_output_tokens: int | None = None
    # Capabilities from the live models.dev catalog (see ``model_capabilities``), in the
    # fields OpenRouter's listing uses, so an OpenAI-compatible client can tell which models
    # take tools or images. ``None`` where models.dev has no entry: unknown, not unsupported.
    name: str | None = None
    supported_parameters: list[str] | None = None
    architecture: ModelArchitecture | None = None
    # How reasoning can be set, from the same models.dev entry: the efforts it takes, and its default where
    # models.dev records one. ``None`` where models.dev records no reasoning controls.
    reasoning: ModelReasoning | None = None
    # What kind of model this is (``chat``, ``embedding``, ...; see ``services/catalog/_model_type``), so a
    # client can offer chat models alone. ``None`` where neither the provider's listing nor models.dev says.
    type: ModelType | None = None
    # models.dev's description, release date and training cutoff (``YYYY-MM-DD``, or ``YYYY-MM``), as the catalog's
    # model page shows them. ``None`` where models.dev has no entry, and for an alias, whose target they would name.
    description: str | None = None
    release_date: str | None = None
    knowledge_cutoff: str | None = None
    # True when the deployment pays the upstream bill for this model, so the organization may not set its own rate.
    # An alias or policy is a name, not a model, so it is always False.
    deployment_managed: bool = False
    # The model's private offerings, which a client calls through their relay with the request encrypted for an
    # attested enclave (see ``core/private_inference.py``). ``None`` where it has none.
    private_inference: "list[PrivateOffering] | None" = None
    # True where every offering is private, so a request the client does not encrypt cannot be served.
    private_only: bool | None = None


class PrivateOffering(PrivateInference):
    """One private offering of a listed model."""

    selector: str = Field(description="The offering's `instance:model` selector.")
    pricing: ModelPricingInfo | None = None


ModelObject.model_rebuild()


def mark_deployment_managed(
    config: GatewayConfig, model: ModelObject, *, deployment_supplied_providers: frozenset[str]
) -> ModelObject:
    """Sets ``deployment_managed`` on ``model`` and returns it."""
    split = split_selector(model.id)
    model.deployment_managed = is_deployment_instance_key(config, model.id) or (
        split is not None and split[0] in deployment_supplied_providers
    )
    return model


def owner_from_key(model_key: str) -> str:
    """The provider a ``provider:model`` key names, or "unknown" for a bare name."""
    provider, separator, _ = model_key.partition(":")
    return provider if separator else "unknown"


def created_timestamp(model: "Model") -> int:
    """A discovered model's creation timestamp, or 0 when the provider omits one.

    ``Model.created`` is typed ``int`` but the OpenAI SDK builds response models
    without validation, so an OpenAI-compatible provider that reports ``null``
    (or a non-numeric value) reaches us as-is. Falling back to 0 matches what the
    other catalog phases publish for models with no known creation time; raising
    here would fail the whole listing over one provider's payload.
    """
    try:
        return int(model.created)
    except (TypeError, ValueError):
        return 0


def model_from_pricing(pricing: ModelPricing) -> ModelObject:
    """Convert a ModelPricing row to an OpenAI-compatible ModelObject."""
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
    """Build a ModelObject for an alias, from config.yml or from storage.

    The alias id is what the caller sees; pricing is looked up from the resolved
    target's canonical key so an alias shows the real model's price without
    revealing the provider/model behind it. ``pricing_source`` describes where
    that price came from, just as for a real model; the alias itself is
    identified by ``owned_by``.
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
    # Priced from the target, never from the alias's display name: the fallback
    # keys on a real provider/model, and the display name is neither. Without
    # this an alias to an unpriced model would report no price while the gateway
    # billed it at the default rate.
    apply_default_pricing(obj, pricing_selector=canonical_target)
    # Limits and capabilities from the target too, for the same reason. Exposing them does not
    # reveal the target; its display name would, so the alias gets none.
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
    """Canonical pricing keys of every alias target."""
    return {normalize_pricing_key(config, target) for target in aliases.values()}


def dynamic_policy_model(policy_name: str) -> ModelObject:
    """Build a ModelObject for a policy whose candidate depends on the request.

    A router-driven or condition-driven policy has no single target, so it has no
    single price either. Reporting the default candidate's price would be a guess
    that happens to be wrong whenever the policy does its job. ``pricing_source``
    already exists for exactly this kind of statement, so it carries ``"dynamic"``
    rather than inventing a second field; ``pricing`` stays null, and a client that
    does not know the new value sees "unpriced" instead of a fabricated rate.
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
    """The aliases to list, with or without the workspace-scoped rows.

    ``workspace_layer`` is false only for a session that may not see the
    workspace ``effective_aliases`` would read (see
    ``services/tenancy/organization_model_access``), where the configured aliases
    are the whole answer: an alias name is not filtered by the model allow-list,
    because the target it resolves to can be one every tenant may reach.
    """
    if not workspace_layer:
        return dict(config.aliases)
    return effective_aliases(config, caller_user_id, workspace_id=caller_workspace_id)


def policy_specs_in_force(
    config: GatewayConfig,
    caller_user_id: str | None,
    caller_workspace_id: uuid.UUID | None,
    *,
    workspace_layer: bool = True,
) -> dict[str, PolicySpec]:
    """Every policy the catalog lists for this caller.

    Reads through :func:`effective_policies`, so stored policies are listed
    alongside the ones from ``config.yml`` and a caller's user-scoped policy wins,
    exactly as it does at request time. Listing only the configured ones would mean
    a policy created in the dashboard worked but was invisible in the catalog. The
    exception is ``workspace_layer=False``, which is :func:`catalog_aliases`'s
    and for the same reason: a stored policy is a workspace's row too.
    """
    if not workspace_layer:
        return dict(config.routing.policies) if config.routing.enabled else {}
    return effective_policies(config, caller_user_id, workspace_id=caller_workspace_id)


def split_policies(policies: dict[str, PolicySpec]) -> tuple[dict[str, str], dict[str, PolicySpec]]:
    """Split the policies in force into ``{name: target}`` and dynamic ones.

    A static policy is an alias in every way the catalog cares about (one name, one
    target, priced from the target), so it is folded into the alias map and listed
    that way. Its target stays in the listing though, unlike an alias's: see the
    note on the listing. A dynamic one is listed separately by
    :func:`dynamic_policy_model`.
    """
    static: dict[str, str] = {}
    dynamic: dict[str, PolicySpec] = {}
    for name, spec in policies.items():
        if spec.is_dynamic:
            dynamic[name] = spec
        else:
            static[name] = spec.default_target
    return static, dynamic


def pricing_key_candidates(config: GatewayConfig, target: str) -> list[str]:
    """Stored key forms that could hold pricing for ``target``.

    Keys are canonicalized on write, but rows predating that may still use the
    legacy ``provider/model`` separator, so both forms are offered.
    """
    canonical = normalize_pricing_key(config, target)
    return sorted({target, canonical, canonical.replace(":", "/", 1)})


def normalized_pricing_lookup(config: GatewayConfig, pricing_map: dict[str, ModelPricing]) -> dict[str, ModelPricing]:
    """Re-key a pricing map by canonical model key, matching how targets resolve."""
    return {normalize_pricing_key(config, key): row for key, row in pricing_map.items()}


def apply_default_pricing(obj: ModelObject, pricing_selector: str | None = None) -> None:
    """Fill the models.dev default rate for a model that has no DB price.

    No-op when the fallback is disabled or the model already carries a price, so
    database pricing always takes precedence. Marks the source as "default".

    ``pricing_selector`` names the model to price when that differs from
    ``obj.id`` (an alias is priced from its target); it defaults to ``obj.id``.
    """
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
    """Load latest model pricing per model_key, optionally filtered by provider prefix or key set.

    Model-kind rows only: a search or fetch tool's own price is not a model.
    """
    latest_effective = (
        select(
            ModelPricing.model_key.label("model_key"),
            func.max(ModelPricing.effective_at).label("effective_at"),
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
        # Both spellings a stored key may use: the canonical ``provider:model``
        # and the legacy ``provider/model``.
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


@dataclass(frozen=True)
class CatalogScope:
    """What one caller may be shown of the catalog."""

    allowlist: list[str] | None
    """``None`` is unrestricted."""

    reads_workspace_layer: bool
    """Whether the workspace-scoped alias and policy rows may be read at all.

    False only for a dashboard session that may not see the workspace those rows
    would come from. Every other caller keeps the layer it always read: an API
    key names its own workspace, and a master key reads the deployment's default,
    which is where its own writes land.
    """

    deployment_supplied_providers: frozenset[str]
    """Hosted providers the deployment pays for in at least one of the organization's workspaces."""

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
    ``deployment_supplied_providers`` for an operator, who may price a hosted
    model and so sees it unflagged, but still does not hold its key.
    """

    organization_id: uuid.UUID | None = None
    """The organization whose ``offered_keys`` these are, whose own keys say how their servers serve each model."""


def served_on_deployment_key(hosted_models: HostedModels, model_key: str) -> bool:
    """Whether ``model_key`` names a model the caller reaches on a deployment-owned key.

    Decided per model, not per provider: a model the port does not advertise
    is reached on the organization's own key or not at all.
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
    """The selectors ``hosted_models`` switches on, for phase 2b to list.

    A provider that advertises no particular models names none: it permits
    whatever is priced on it, which the price list lists already.
    """
    entries = hosted_allowlist_entries(hosted_models, frozenset(hosted_models))
    return frozenset(entry for entry in entries if not entry.endswith(":*"))


def _without(hosted_models: HostedModels, providers: frozenset[str]) -> HostedModels:
    return {provider: roster for provider, roster in hosted_models.items() if provider not in providers}


def withheld_as_unadvertised(config: GatewayConfig, scope: CatalogScope, model_key: str) -> bool:
    """Whether a priced key names a hosted model the deployment does not advertise.

    A stored price is what lists a model discovery never heard of, and a hosted
    deployment keeps a model's rates when it switches the model off, so the
    price list alone would keep listing a model no request can be served on.
    The port says which of a hosted provider's priced models are still
    advertised. It says nothing about a provider that advertises no particular
    models, about a configured instance (dialed on the deployment's own
    credential, never the port's), or about a provider the caller reaches on a
    key of its own.
    """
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
    """The hosted providers restricted to another organization than this caller's.

    For a read that names models or rates outside the catalog, such as the
    deployment price list, which would otherwise publish a restricted
    provider's model names and rates to every reader. Empty for the deployment
    itself, the master key and an operator session. A provider the caller's
    organization holds a key of its own for, or a configured instance of the
    same name, is the caller's to read and is not withheld.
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
    """The offered models of the organization a deployment operator is acting in.

    ``active_organization_id`` is the pointer the rest of the tenancy surface
    reads, and an operator who points at nothing has no organization's models to
    be shown.
    """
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
    """Returns what this caller may be shown, by how they authenticated.

    An API key gets its stored allow-list.
    A master key, and a session that operates the deployment, are unrestricted.
    Any other session gets what its organization can reach,
    and the workspace-scoped rows only for workspaces it may see.
    A session that names ``workspace_id`` gets what that workspace may call,
    an operator's included, the way a key in it would.
    A visitor to the public catalog gets the configured instances and what the
    hosted port advertises to every organization.
    ``include_offered=False`` leaves out the organization's offered models, for
    the deployment-wide view the selector index is built from, which reads every
    organization's offerings separately.
    """
    # A visitor, while the catalog is public: what the deployment itself
    # serves, its configured instances and the hosted providers every
    # organization reaches, and nothing that belongs to a tenant. Not a member
    # of anything, so no BYO key, no workspace's aliases or policies, and no
    # provider restricted to one organization.
    if anonymous:
        hosted_models = await resolve_hosted_models(model_provider, NO_ORGANIZATION)
        hosted = frozenset(hosted_models)
        allowlist = {f"{instance}:*" for instance in config.providers}
        allowlist |= hosted_allowlist_entries(hosted_models, hosted)
        return CatalogScope(
            allowlist=sorted(allowlist),
            reads_workspace_layer=False,
            deployment_supplied_providers=hosted,
            offered_keys=frozenset(),
            hosted_keys=_listed_hosted_keys(hosted_models),
            deployment_key_models=hosted_models,
        )
    if session_identity is not None:
        if workspace_id is None and await _deployment_access(db).has_administration_access(session_identity):
            # Unrestricted, and still carrying its *own* organization's offered
            # models. Not every organization's, which would cross the tenant line
            # the rest of this function draws, and not none: on a deployment with
            # one organization the operator is also its owner, so
            # an empty set would hide the model they just adopted on Providers
            # from the catalog they were told it joined.
            organization_id: uuid.UUID | None = session_identity.active_organization_id
            hosted_models = await resolve_hosted_models(model_provider, organization_id)
            # Read only once something is advertised: neither reader consults
            # them otherwise, and the keys cost a decryption each.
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
                deployment_supplied_providers=frozenset(),
                offered_keys=await _operator_offered_keys(db, session_identity) if include_offered else frozenset(),
                organization_id=organization_id,
                hosted_models=hosted_models,
                byo_providers=operator_byo_providers,
                # The label's line is the member flag's, not the withhold's: a
                # key one workspace calls on leaves the deployment paying for
                # the others, so only a key every workspace calls on takes a
                # provider out.
                deployment_key_models=deployment_key_models,
                hosted_keys=_listed_hosted_keys(deployment_key_models),
            )
        scope = await resolve_session_catalog_scope(
            db, config, user=session_identity, model_provider=model_provider, workspace_id=workspace_id
        )
        return CatalogScope(
            allowlist=scope.allowlist,
            reads_workspace_layer=scope.reads_default_workspace,
            deployment_supplied_providers=scope.deployment_supplied_providers,
            offered_keys=scope.offered_keys if include_offered else frozenset(),
            hosted_keys=scope.hosted_keys,
            organization_id=session_identity.active_organization_id,
        )
    api_key, is_master_key = auth
    # An API key's hosted models stay unflagged, because its organization is
    # resolved to ask the port and not to say who pays the bill.
    workspace_id = api_key.workspace_id if api_key is not None else None
    organization_id = None if workspace_id is None else await organization_for_workspace_id(db, workspace_id)
    hosted_models = await resolve_hosted_models(model_provider, None if is_master_key else organization_id)
    if not is_master_key:
        hosted_models = narrow_hosted_models(hosted_models, workspace_id)
    withheld_providers: frozenset[str] = frozenset()
    deployment_hosts = frozenset[str]()
    if not is_master_key:
        deployment_hosts = frozenset(await resolve_hosted_models(model_provider, None))
    if organization_id is not None:
        withheld_providers = deployment_hosts - frozenset(hosted_models)
    # The key active where this caller dispatches from, which for the master key
    # is the deployment's default workspace, exactly as pricing resolves it. Read
    # only once something is advertised, and never for the selector index's
    # deployment-wide view, which must not depend on any organization's keys.
    byo_providers: frozenset[str] = frozenset()
    # Only on a deployment that hosts something: one that hosts nothing keeps
    # listing its whole price list, as it always has.
    withhold_unserved = include_offered and bool(deployment_hosts)
    default_workspace_id = await lookup_default_workspace_id(db) if is_master_key and include_offered else None
    if (hosted_models or withhold_unserved) and include_offered:
        dispatch_workspace_id = default_workspace_id if is_master_key else workspace_id
        byo_providers = await resolve_workspace_byo_providers(db, dispatch_workspace_id)
    deployment_key_models = _without(hosted_models, byo_providers)
    if default_workspace_id is not None:
        # The master key's offered keys are the default workspace's organization's.
        organization_id = await organization_for_workspace_id(db, default_workspace_id)
    return CatalogScope(
        organization_id=organization_id if include_offered else None,
        allowlist=None if is_master_key else await resolve_request_allowlist(db, api_key),
        reads_workspace_layer=True,
        deployment_supplied_providers=frozenset(),
        # A master key is the deployment acting on its own behalf, which lands in
        # the default workspace exactly as pricing resolution does for it; a real
        # key names its own workspace, and what that workspace's organization
        # offers is what it may be shown.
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
    )


def _resolved_policy_selectors(config: GatewayConfig, spec: PolicySpec, workspace_id: uuid.UUID | None) -> list[str]:
    resolved_selectors: list[str] = []
    for selector in spec.static_selectors():
        try:
            resolved = resolve_provider_selector(config, selector, workspace_id=workspace_id)
        except (ValueError, AnyLLMError):
            continue
        resolved_selectors.append(f"{resolved.instance}:{resolved.model}")
    return resolved_selectors


class ModelAccessGrants(Protocol):
    """What a workspace's stored model restrictions allow, as ``PolicyModelAccessService`` loads them."""

    def allows(self, selector: str, *, policy_name: str | None = None, policy_spec: PolicySpec | None = None) -> bool:
        """Whether a request may reach the canonical ``instance:model`` selector, directly or through a policy."""
        ...


@dataclass(frozen=True)
class CatalogModelAccess:
    """One workspace's model restrictions, applied to what a caller is shown.

    Held by the readers that answer a caller of that workspace, never by the
    selector index's rebuild or a management lookup, which must keep seeing every
    offering.
    """

    grants: ModelAccessGrants
    workspace_id: uuid.UUID

    def _allows(self, selector: str, *, policy_name: str | None = None, policy_spec: PolicySpec | None = None) -> bool:
        """Dispatch's decision for one offering: a hosted region answers to its own selector and to its parent's."""
        instance, _, model = selector.partition(":")
        parent = HostedRegionIndex.parent_of(instance)
        return self.grants.allows(selector, policy_name=policy_name, policy_spec=policy_spec) and (
            parent is None or self.grants.allows(f"{parent}:{model}", policy_name=policy_name, policy_spec=policy_spec)
        )

    def offering(self, config: GatewayConfig, selector: str) -> bool:
        """Whether a request naming this listed offering's selector may be called directly."""
        return self._allows(normalize_pricing_key(config, selector))

    def direct(self, config: GatewayConfig, name: str) -> bool:
        """Whether a request naming ``name`` outright, in any spelling an offering answers to, may be called."""
        try:
            resolved = resolve_provider_selector(config, name, workspace_id=self.workspace_id, tinfoil_relay=True)
        except (ValueError, AnyLLMError):
            rewritten = resolve_catalog_selector(name, workspace_id=self.workspace_id) or name
            return self.offering(config, rewritten)
        return self._allows(f"{resolved.instance}:{resolved.model}")

    def through_alias(self, config: GatewayConfig, target: str) -> bool:
        """An alias substitutes one concrete target, which must allow direct calls."""
        return self.offering(config, target)

    def through_policy(
        self,
        config: GatewayConfig,
        name: str,
        spec: PolicySpec,
        *,
        caller_user_id: str | None,
        allowlist: list[str] | None,
    ) -> bool:
        """Whether the policy has a candidate the caller may reach through it.

        Only the workspace's stored, workspace-wide policy carries a grant: one
        from ``config.yml`` or from the caller's own user-scoped layer under the
        same name has none, and is judged by the direct rule. Candidates resolve
        as the compiler resolves them, and one the caller's allow-list drops does
        not count, so a policy whose only granted candidate is allow-listed out is
        not advertised.
        """
        granted = is_workspace_policy(config, name, caller_user_id, workspace_id=self.workspace_id)
        for canonical in _resolved_policy_selectors(config, spec, self.workspace_id):
            if is_model_allowed(allowlist, canonical) and self._allows(
                canonical, policy_name=name if granted else None, policy_spec=spec if granted else None
            ):
                return True
        return False


async def catalog_access_workspace(
    db: AsyncSession,
    *,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    workspace_id: uuid.UUID | None = None,
    anonymous: bool = False,
) -> uuid.UUID | None:
    """The workspace whose model restrictions bind this caller, or ``None`` where none do.

    The workspace a request of the caller is dispatched from: an API key's own,
    the default workspace for the master key, and the one a session names, an
    operator's included. A session that names none is answered from the default
    workspace, which is where the layer its aliases and policies come from lives,
    unless it operates the deployment: that is the management view, which lists
    every offering. A visitor to the public catalog makes no request, so none binds it.
    """
    if anonymous:
        return None
    if session_identity is not None:
        if workspace_id is None and await _deployment_access(db).has_administration_access(session_identity):
            return None
        return await visible_model_access_workspace(db, user=session_identity, workspace_id=workspace_id)
    api_key, _is_master_key = auth
    if api_key is not None and api_key.workspace_id is not None:
        return api_key.workspace_id
    return await lookup_default_workspace_id(db)


async def may_inspect_policy_only_offerings(
    db: AsyncSession,
    *,
    auth: tuple[APIKey | None, bool],
    session_identity: TenancyUser | None,
    workspace_id: uuid.UUID | None,
) -> bool:
    """Whether the caller may list the offerings a workspace reserves for a policy.

    The management view that lets an administrator pick a reserved candidate for a
    policy. The master key and a deployment operator may; any other session must
    manage the workspace it names (an owner or admin of the organization or of the
    workspace). An API key never may: it calls, it does not administer.
    """
    if session_identity is None:
        api_key, is_master_key = auth
        return is_master_key and api_key is None
    if await _deployment_access(db).has_administration_access(session_identity):
        return True
    if workspace_id is None:
        return False
    return await session_manages_workspace(db, user=session_identity, workspace_id=workspace_id)


def _without_unreachable(
    config: GatewayConfig,
    merged: dict[str, ModelObject],
    access: CatalogModelAccess,
    *,
    aliases: dict[str, str],
    policies: dict[str, PolicySpec],
    caller_user_id: str | None,
    allowlist: list[str] | None,
) -> dict[str, ModelObject]:
    """The entries the workspace's caller can call: offerings directly, aliases and policies through their targets."""
    kept: dict[str, ModelObject] = {}
    for model_id, obj in merged.items():
        if model_id in policies:
            reachable = access.through_policy(
                config, model_id, policies[model_id], caller_user_id=caller_user_id, allowlist=allowlist
            )
        elif model_id in aliases:
            reachable = access.through_alias(config, aliases[model_id])
        else:
            reachable = access.offering(config, model_id)
        if reachable:
            kept[model_id] = obj
    return kept


@dataclass
class MergedCatalog:
    """Every selector one caller may be shown, before any presentation.

    Shared by the flat listing and the catalog grouped by model, so the two
    cannot disagree about which selectors exist or which of them the caller may
    see.
    """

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
    restricted: bool = False
    """Whether a workspace's model restrictions left offerings out, which the selector index still knows."""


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
    model_access: CatalogModelAccess | None = None,
) -> MergedCatalog:
    """Merge discovery, stored prices, defaults, aliases and policies for one caller.

    ``anonymous`` is the public catalog's visitor, who is answered from what
    the deployment itself serves; see :func:`catalog_scope`.

    ``cached_only`` builds the view without dialing any provider or fetching
    models.dev, for a caller that runs off the request path; see
    :func:`discover_all_models`.

    Passing ``None`` as ``model_provider`` lists no hosted providers, and
    ``include_offered=False`` leaves out the caller's organization's offered
    models; both are what the selector index's deployment-wide build wants.

    ``withhold_alias_targets=False`` keeps an alias's target in the listing
    beside the alias. The flat listing hides the target behind its alias, but a
    reader that lists real models only (the grouped catalog, the selector index)
    would otherwise list the model nowhere once something aliases it.

    ``model_access`` leaves out what the caller's workspace reserves for a policy:
    an offering it may not call directly, and an alias or policy that reaches
    nothing it may call. Only a reader that answers a caller of that workspace
    passes it; the selector index's rebuild and the management views do not.
    """
    # Aliases are scoped, so the catalog is too: a caller sees their workspace's
    # aliases and the configured ones, plus their own user-scoped layer, never
    # another user's and never another workspace's. A master-key caller has no key
    # to read either off, so it sees the configured layer plus the default
    # workspace's, which is where its own writes land.
    named_workspace = workspace_id if session_identity is not None else None
    caller_user_id = (
        auth[0].user_id
        if auth[0] is not None
        else str(session_identity.id)
        if session_identity is not None and named_workspace is not None
        else None
    )
    caller_workspace_id = auth[0].workspace_id if auth[0] is not None else named_workspace
    # Resolved before the alias and policy layers are read, not only before they
    # are filtered: it decides whether the workspace-scoped rows may be read at
    # all, which no filter over targets can decide afterwards.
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
    pricing_map = await get_pricing_map(db, provider_filter=provider)
    # Snapshot before phase 1 mutates ``pricing_map`` (it pops matched keys), so
    # alias pricing can still be looked up by the target's canonical key. Keys are
    # canonicalized because an alias target is always canonical while a stored row
    # may use the legacy "provider/model" form; without this a legacy-form row
    # would be withheld from the listing by phase 2 yet never match its alias, so
    # its price would show nowhere.
    pricing_lookup = normalized_pricing_lookup(config, pricing_map)
    # Read once: phase 2 withholds these targets and phase 3 lists the names, and
    # the two must agree even if a write lands between them.
    # A static policy is an alias for catalog purposes (one name, one target,
    # priced from the target), so it joins the alias map and is listed the same
    # way. Startup validation refuses a policy that collides with an alias name,
    # so this merge cannot silently shadow one.
    configured_aliases = catalog_aliases(
        config,
        caller_user_id=caller_user_id,
        caller_workspace_id=caller_workspace_id,
        workspace_layer=scope.reads_workspace_layer or named_workspace is not None,
    )
    policies_in_force = policy_specs_in_force(
        config,
        caller_user_id,
        caller_workspace_id,
        workspace_layer=scope.reads_workspace_layer or named_workspace is not None,
    )
    static_policies, dynamic_policies = split_policies(policies_in_force)
    aliases = {**configured_aliases, **static_policies}
    # Alias targets are withheld from every phase that could surface the real
    # model, discovery (phase 1) as well as pricing-only (phase 2): publishing the
    # target under either would expose the provider:model name the alias exists to
    # hide. Computed before phase 1 so discovery honors it too.
    #
    # A *policy's* candidates are not withheld, which is why only the alias map
    # feeds this. The two indirections look alike but exist for different reasons:
    # an alias is a naming device whose whole purpose is to stand in for a target,
    # while a policy decides where traffic goes among models the caller may name
    # directly anyway. Hiding its candidates cost more than it bought: one policy
    # naming a fallback chain could empty most of the catalog, a model priced by
    # the models.dev default then vanished from the dashboard along with its
    # rate, and the single-model read served the same model with its price all
    # along, so nothing was actually kept off the wire.
    targets = alias_target_keys(config, configured_aliases)
    alias_targets = targets if withhold_alias_targets else set()
    models_dev = await load_catalog_metadata(config, cached_only=cached_only)

    merged: dict[str, ModelObject] = {}
    discovered_keys: set[str] = set()

    # Phase 1: auto-discovered models from upstream providers.
    if config.model_discovery:
        try:
            # Cache-only when a refresher owns the dialing. The listing is
            # reachable with any API key, so it deliberately has no ``refresh``
            # escape hatch: forcing a fanout across every configured provider is
            # an operator action, and lives on the operator-gated discovery and
            # provider-health reads instead.
            discovered = await discover_all_models(
                config,
                provider_filter=provider,
                serve_stale=background_discovery_enabled(config),
                cached_only=cached_only,
            )
        except Exception:
            logger.exception("Model discovery failed unexpectedly")
            discovered = []

        for provider_name, model in discovered:
            model_key = f"{provider_name}:{model.id}"
            if normalize_pricing_key(config, model_key) in alias_targets:
                continue
            discovered_keys.add(model_key)
            pricing = pricing_map.pop(model_key, None)
            merged[model_key] = ModelObject(
                id=model_key,
                created=created_timestamp(model),
                owned_by=provider_name,
                pricing=pricing_info(pricing) if pricing else None,
                pricing_source="configured" if pricing else "none",
            )

    # Phase 2: pricing-only models (not discovered but have pricing entries).
    # An alias target is skipped: billing keys on the real model, so aliasing one
    # forces a pricing entry for it, and publishing that entry here would expose
    # the very name the alias exists to hide. Whether real models are listed is
    # governed by ``model_discovery`` (phase 1), never by pricing config.
    legacy_tool_keys = legacy_tool_price_keys(config)
    for model_key, pricing in pricing_map.items():
        if model_key in merged or normalize_pricing_key(config, model_key) in alias_targets:
            continue
        if withheld_as_unadvertised(config, scope, model_key):
            continue
        # A gateway-run tool is priced under the reserved ``otari:`` provider (see
        # ``gateway_tool_pricing_key``). It is not a model: publishing it would put a
        # selectable entry in the OpenAI-compatible catalog whose per-request rate
        # reads as a per-million-token price, and calling it would fail.
        if model_key.startswith(f"{GATEWAY_TOOL_PRICING_PROVIDER}:"):
            continue
        # Nor is a tool's rate still under its old ``<provider>:<instance>`` key.
        if model_key in legacy_tool_keys:
            continue
        merged[model_key] = model_from_pricing(pricing)

    # Phase 2b: models the caller's organization offers on its own provider keys,
    # and the ones a hosted provider switched on for it.
    #
    # Neither phase above can list these. Neither is a discovery source
    # (phase 1 dials ``config.providers`` instances only), and an organization's
    # own rate lives in ``organization_model_pricing`` rather than in the
    # deployment price list phase 2 reads, which a hosted model switched on
    # unpriced is not in either. Without this phase a model can be served while
    # the catalog says it does not exist.
    #
    # Priced by phase 3 and then by the per-viewer pass, which reads the
    # organization's own rate, so nothing here carries a price of its own: doing
    # so would state a rate from the wrong rung.
    #
    # ``?provider=`` filters these like any real model, and the allow-list filter
    # at the end still applies: an offered model the caller's key may not use is
    # withheld exactly as a discovered one would be.
    # Compared canonically: phase 2 lists a price stored under the legacy
    # ``provider/model`` spelling, and listing the selector again would show the
    # model twice, once without its rate.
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

    # Phase 3: fill the models.dev default for unpriced models, so the catalog
    # shows the effective rate when the fallback is active, and every model's
    # token limits. Database pricing (phases 1-2) always wins; this only touches
    # models still without a price. Runs before aliases are added: this fills
    # from ``id``, and an alias's id is a display name the fallback must never be
    # asked to price. Aliases fill both from the resolved target in phase 4.
    for obj in merged.values():
        apply_default_pricing(obj)
        apply_model_metadata(config, models_dev, obj, organization_id=scope.organization_id)

    # A hosted model phase 2b listed has no stored rate, and an organization's
    # override does not admit it past ``require_pricing`` either, so with the
    # gate on, the default just filled is all that makes it callable.
    if config.require_pricing:
        for model_key in hosted_only:
            if merged[model_key].pricing is None:
                del merged[model_key]

    # Phase 4: aliases, from config.yml and from storage alike. An alias is a
    # display name, not a provider, so it is only listed for the unfiltered
    # listing; a ``?provider=`` filter asks for one provider's real models and
    # must not leak the alias mapping.
    if provider is None:
        for alias, target in aliases.items():
            merged[alias] = alias_model(
                config, alias, target, pricing_lookup, models_dev=models_dev, organization_id=scope.organization_id
            )
        # Phase 5: policies whose candidate is decided per request. Listed last so
        # nothing else can price them, and excluded from a ``?provider=`` filter
        # for the same reason aliases are.
        for policy_name in dynamic_policies:
            merged[policy_name] = dynamic_policy_model(policy_name)

    # Model access control: hide models the calling key may not use, so the
    # catalog never advertises a model that would 403 at inference. Both surfaces
    # feed the SAME matcher the SAME canonical instance:model key; an alias id is a
    # display name, so it is matched on its resolved target. Master key sees all.
    key_allowlist = scope.allowlist
    if key_allowlist is not None:
        # A policy is listed when the key may use *any* of its candidates,
        # which is what the compiler will do at request time: it drops the ones the
        # key cannot use and serves from the rest. Hiding it unless every candidate
        # were permitted would withhold a policy the caller can in fact call.
        policy_reachable = {
            name: _resolved_policy_selectors(config, spec, caller_workspace_id)
            for name, spec in policies_in_force.items()
        }

        def _permitted(model_id: str) -> bool:
            candidates = policy_reachable.get(model_id)
            if candidates is not None:
                return any(is_model_allowed(key_allowlist, candidate) for candidate in candidates)
            target = aliases[model_id] if model_id in aliases else model_id
            return is_model_allowed(key_allowlist, normalize_pricing_key(config, target))

        merged = {mid: obj for mid, obj in merged.items() if _permitted(mid)}

    # The workspace's own narrowing reaches an alias or a policy only through its
    # target, which the scope above never sees, so each is judged by the gate
    # dispatch applies to that target.
    narrowing_workspace = caller_workspace_id if session_identity is None else workspace_id
    if narrowing_workspace is not None and provider is None:
        named = {alias: [aliases[alias]] for alias in aliases if alias in merged}
        named.update(
            {name: list(spec.static_selectors()) for name, spec in policies_in_force.items() if name in merged}
        )
        merged = {
            mid: obj
            for mid, obj in merged.items()
            if mid not in named
            or any(
                workspace_serves_target(config, narrowing_workspace, normalize_pricing_key(config, target))
                for target in named[mid]
            )
        }
    # A workspace requiring zero data retention is refused every model on an
    # undeclared provider, so none is listed, whichever reader built this.
    if narrowing_workspace is not None and workspace_requires_zero_data_retention(narrowing_workspace):
        merged = {
            mid: obj
            for mid, obj in merged.items()
            if mid in aliases
            or mid in dynamic_policies
            or workspace_serves_target(config, narrowing_workspace, normalize_pricing_key(config, mid))
        }

    if model_access is not None:
        merged = _without_unreachable(
            config,
            merged,
            model_access,
            aliases=aliases,
            policies=policies_in_force,
            caller_user_id=caller_user_id,
            allowlist=key_allowlist,
        )

    for obj in merged.values():
        mark_deployment_managed(config, obj, deployment_supplied_providers=scope.deployment_supplied_providers)

    return MergedCatalog(
        models=merged,
        aliases=aliases,
        dynamic_policies=dynamic_policies,
        discovered_keys=discovered_keys,
        deployment_key_models=scope.deployment_key_models,
        models_dev=models_dev,
        alias_targets=targets,
        restricted=model_access is not None,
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
    model_access: CatalogModelAccess | None = None,
) -> MergedCatalog:
    """The merged catalog for a view that lists real models and never an alias.

    Such a view keeps an alias's target: hiding it behind the alias, as the flat
    listing does, would list the model nowhere once something aliases it.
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
        model_access=model_access,
    )


class ViewerPrice(NamedTuple):
    """The rate one viewer is charged for an offering, and which rung it came from."""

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
    """Price one offering for the organization whose overrides are loaded.

    The order is settlement's, and is stated once in
    :func:`pricing_service.find_model_pricing`: the organization's own override,
    then the deployment's stored row, then the models.dev default. The merged
    catalog has already folded the last two into ``obj`` (phases 2 and 3), so
    what is left here is the override, resolved against the same key forms
    settlement offers, and naming which rung answered.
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
    """The organization whose overrides price this viewer's requests.

    Resolved the way settlement resolves it: a session acts in its active
    organization, an API key in its workspace's, and a master key in the default
    workspace's. Never from the request. A visitor has none.
    """
    if session_identity is not None:
        return session_identity.active_organization_id
    if caller is None:
        return None
    api_key, _ = caller
    return await organization_for_key_id(db, api_key.id if api_key is not None else None)


def viewer_reads_usage(caller: tuple[APIKey | None, bool] | None) -> bool:
    """Whether this viewer reads usage at all, before the organization it would read is known.

    A visitor the public catalog admits reads none. An API key needs
    ``usage:read``, the scope the usage routes require, so a key that only calls
    models learns nothing about what its organization spends. The master key and
    a dashboard session read. Which organization is the caller's own question.
    """
    if caller is None:
        return False
    api_key, _ = caller
    return api_key is None or KeyScope.USAGE_READ in api_key.scopes


@dataclass(frozen=True)
class ZeroDataRetention:
    """The provider instances declared to keep no prompt or completion data, by whose key serves them."""

    hosted: frozenset[str]
    organization: frozenset[str]

    def declared(self, instance: str, served_on: Literal["deployment", "hosted", "organization"]) -> bool:
        """Whether an offering on ``instance`` is declared, by whoever holds the key it is ``served_on``.

        A ``config.yml`` instance carries no declaration.
        """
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
    """What the hosted providers and the viewer's organization have declared zero data retention."""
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
    """Where the viewer's hosted providers and their regions keep request data; an undeclared location is left out."""

    hosted: dict[str, tuple[str, ...]]
    """By a hosted provider's name."""
    regions: dict[str, tuple[str, ...]]
    """By a region's name (``tokenhub@sg``), for an offering pinned to it."""

    def of(self, instance: str, served_on: Literal["deployment", "hosted", "organization"]) -> list[str]:
        """The declared locations of an offering on ``instance``, distinct and sorted.

        A ``hosted`` offering is its provider's. An offering on a name that is
        a hosted region's is that region's, whether the catalog labels it
        hosted or organization, because a pinned region is not itself listed as
        a hosted provider. Nothing else declares one: a ``config.yml`` instance
        and an organization's own key never take a location, not even from a
        hosted provider or region of the same name.
        """
        if served_on == "deployment":
            return []
        if served_on == "hosted" and instance in self.hosted:
            return sorted(set(self.hosted[instance]))
        return sorted(set(self.regions.get(instance, ())))


async def viewer_data_locations(
    hosted_providers: "HostedProviderService", organization_id: uuid.UUID | None, workspace_id: uuid.UUID | None = None
) -> DataLocations:
    """What the hosted providers serveable to the viewer's organization declare as their data locations.

    ``workspace_id`` is the workspace the catalog is narrowed to, if any: only the locations it accepts are kept.
    """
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
    """Price each of ``models`` at the organization's own rate where it holds one.

    Settlement charges an organization's override ahead of the deployment's
    stored row and the models.dev default, so a listing that stopped at those
    two would state a rate, and a ``pricing_source``, the request is not billed
    at. An alias is priced from its target, as everywhere else in the catalog;
    a dynamic policy has no single target and keeps no price.
    """
    if organization_id is None:
        return
    keys = {
        obj.id: normalize_pricing_key(config, aliases[obj.id]) if obj.id in aliases else obj.id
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
