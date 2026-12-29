import time
import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import NamedTuple

from sqlalchemy import ColumnElement, case, distinct, func, inspect, not_, or_, select, true, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.metered_pricing import RATE_FIELDS, priced_per_request, to_decimal
from gateway.log_config import logger
from gateway.models.pricing import (
    MODEL_KIND,
    OPERATOR_ORIGIN,
    SEED_ORIGIN,
    ModelPricing,
    OrganizationModelPricing,
    PriceSource,
    PricingKind,
)
from gateway.models.usage import PRICING_REFERENCE_MAX_LENGTH
from gateway.repositories.pricing import (
    OrganizationModelPricingRepository,
    pending_price_writes,
    price_write_generation,
)
from gateway.services.pricing import (
    PROVIDER_TOOL_LIST_PRICES,
    ModelsDevPrice,
    ModelSearchRate,
    ToolCharges,
    ToolRate,
    ToolRateLookup,
    active_timeline,
    billed_search_units,
    block_is_free,
    charge_tool_calls,
    has_completion_meter,
    paid_by_the_deployment,
    request_rate,
    resolve_as_of,
    tool_rate_lookup,
)
from gateway.types.models_dev import pricing_document
from gateway.types.offering_rates import OfferingRates
from gateway.types.tool_charges import (
    GATEWAY_TOOL_PRICING_PROVIDER as GATEWAY_TOOL_PRICING_PROVIDER,
)
from gateway.types.tool_charges import (
    InstanceRateKey,
    LabelCalls,
    RateKey,
    is_provider_web_search_key,
)
from gateway.types.tool_charges import (
    gateway_tool_pricing_key as gateway_tool_pricing_key,
)

# Keeps a batched IN() list under SQLite's default limit of 999 bind parameters.
_KEY_CHUNK = 500


# Process-wide because pricing lookups run deep in code that does not carry the config object; set
# at startup, off by default.
_default_pricing_enabled = False


def configure_default_pricing(enabled: bool) -> None:

    global _default_pricing_enabled
    _default_pricing_enabled = enabled


def default_pricing_enabled() -> bool:

    return _default_pricing_enabled


# A callable, not a snapshot, because a dashboard-added provider rewrites config.providers while the
# worker runs.
_provider_type_resolver: Callable[[str], str | None] | None = None


# The hosted provider an instance is a region of (tokenhub@sg is a region of tokenhub), whose price
# a region without its own settles at.
_region_parent: Callable[[str], str | None] | None = None


def configure_region_parents(resolver: Callable[[str], str | None] | None) -> None:

    global _region_parent
    _region_parent = resolver


def configure_provider_types(resolver: Callable[[str], str | None] | None) -> None:

    global _provider_type_resolver
    _provider_type_resolver = resolver


def _provider_implementation(instance: str | None) -> str | None:

    if instance is None or _provider_type_resolver is None:
        return None
    implementation = _provider_type_resolver(instance)
    if not implementation or implementation == instance:
        return None
    return implementation


def normalize_effective_at(value: datetime | None) -> datetime:

    normalized = value or datetime.now(UTC)
    if normalized.tzinfo is None:
        return normalized.replace(tzinfo=UTC)
    return normalized.astimezone(UTC)


def _resolve_default(
    provider: str | None, model: str, as_of: datetime, implementation: str | None = None
) -> ModelsDevPrice | None:
    """The implementation behind an instance is looked up per call because it is registered state:
    re-typing an instance takes effect at once.
    """
    if implementation == provider:
        implementation = None
    return resolve_as_of(
        active_timeline(), as_of, provider, model, implementation or _provider_implementation(provider)
    )


def model_context_window(provider: str | None, model: str, as_of: datetime | None = None) -> int | None:
    """Resolved regardless of the default_pricing toggle, since a context window is not a cost."""

    entry = _resolve_default(provider, model, normalize_effective_at(as_of))
    return None if entry is None else entry.context_window


def default_pricing_reference(provider: str | None, model: str, as_of: datetime | None = None) -> str | None:
    """The match walks several fallbacks, so the answering entry is often not the one the selector
    named; naming it lets a reader judge the default.
    """
    entry = _resolve_default(provider, model, normalize_effective_at(as_of))
    return None if entry is None else entry.reference


def default_model_pricing(
    provider: str | None, model: str, as_of: datetime, *, implementation: str | None = None
) -> ModelPricing | None:
    """Returns a transient ModelPricing, never added to a session; a missing input or output rate is
    never read as free.
    """
    resolved = default_pricing_match(provider, model, as_of, implementation=implementation)
    return None if resolved is None else resolved[0]


def default_pricing_match(
    provider: str | None, model: str, as_of: datetime, *, implementation: str | None = None
) -> tuple[ModelPricing, str] | None:
    entry = _resolve_default(provider, model, as_of, implementation)
    if entry is None:
        return None
    model_key = f"{provider}:{model}" if provider else model
    rates = None if entry.pricing is None else pricing_document(entry.pricing)
    if entry.input is not None and entry.output is not None:
        pricing = ModelPricing(
            model_key=model_key,
            effective_at=as_of,
            input_price_per_million=entry.input,
            output_price_per_million=entry.output,
            cache_read_price_per_million=entry.cache_read,
            cache_write_price_per_million=entry.cache_write,
            pricing_tiers=entry.pricing_tiers(),
            rates=rates,
        )
    elif (columns := entry.slot_columns) is not None:
        # A model with no text price is priced in the one slot its block gives: per minute of audio
        # or per character.
        pricing = ModelPricing(
            model_key=model_key,
            effective_at=as_of,
            input_price_per_million=columns.input_price_per_million,
            output_price_per_million=columns.output_price_per_million,
            cache_read_price_per_million=columns.cache_read_price_per_million,
            cache_write_price_per_million=columns.cache_write_price_per_million,
            pricing_tiers=[dict(tier) for tier in columns.pricing_tiers],
            unit=columns.unit,
            rates=rates,
        )
    else:
        return None
    logger.debug(
        "Using models.dev default pricing for '%s' (matched %s)",
        # codeql[py/clear-text-logging-sensitive-data]
        model_key,
        entry.reference,
    )
    return pricing, entry.reference


def override_as_model_pricing(override: OrganizationModelPricing) -> ModelPricing:
    """DateTime(timezone=True) is a no-op on SQLite, so a read-back value is naive and comparing it
    to an aware timestamp would raise.
    """
    effective_at = normalize_effective_at(override.effective_from)
    return ModelPricing(
        model_key=override.model_key,
        effective_at=effective_at,
        input_price_per_million=override.input_price_per_million,
        output_price_per_million=override.output_price_per_million,
        cache_read_price_per_million=override.cache_read_price_per_million,
        cache_write_price_per_million=override.cache_write_price_per_million,
        pricing_tiers=override.pricing_tiers or [],
        unit=override.unit or "token",
        rates=override.rates,
        origin=override.origin,
    )


def _applicable_organization_override(as_of: datetime) -> list[ColumnElement[bool]]:
    return [
        OrganizationModelPricing.kind == MODEL_KIND,
        OrganizationModelPricing.effective_from <= as_of,
        or_(
            OrganizationModelPricing.effective_to.is_(None),
            OrganizationModelPricing.effective_to > as_of,
        ),
    ]


async def _find_organization_override(
    db: AsyncSession,
    organization_id: uuid.UUID,
    model_keys: list[str],
    as_of: datetime,
    *,
    operator_set_only: bool = False,
) -> OrganizationModelPricing | None:
    """One statement over every candidate key because this runs on every request; the CASE carries
    canonical-before-legacy key preference into SQL.
    """
    key_preference = case(
        {model_key: rank for rank, model_key in enumerate(model_keys)},
        value=OrganizationModelPricing.model_key,
        else_=len(model_keys),
    )
    stmt = (
        select(OrganizationModelPricing)
        .where(
            OrganizationModelPricing.organization_id == organization_id,
            OrganizationModelPricing.model_key.in_(model_keys),
            *_applicable_organization_override(as_of),
            OrganizationModelPricing.origin == OPERATOR_ORIGIN if operator_set_only else true(),
        )
        # The second ordering term picks the newest period between a pre-rule row and one that
        # slipped through the write race.
        .order_by(key_preference, OrganizationModelPricing.effective_from.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalar_one_or_none()


class OverridePeriod(NamedTuple):
    effective_from: datetime
    effective_to: datetime | None
    pricing: ModelPricing
    origin: str | None = None


async def load_organization_override_index(
    db: AsyncSession,
    organization_id: uuid.UUID,
    model_keys: Iterable[str],
) -> dict[str, list[OverridePeriod]]:
    """Chunked over the key list to stay under SQLite's default bind-parameter limit; returns
    periods because which applies is decided per event.
    """
    keys = sorted(set(model_keys))
    index: dict[str, list[OverridePeriod]] = {}
    for start in range(0, len(keys), _KEY_CHUNK):
        chunk = keys[start : start + _KEY_CHUNK]
        stmt = select(OrganizationModelPricing).where(
            OrganizationModelPricing.organization_id == organization_id,
            OrganizationModelPricing.kind == MODEL_KIND,
            OrganizationModelPricing.model_key.in_(chunk),
        )
        for row in (await db.execute(stmt)).scalars():
            index.setdefault(row.model_key, []).append(_override_period(row))
    for periods in index.values():
        periods.sort(key=lambda period: period.effective_from)
    return index


async def load_organization_input_rates(
    db: AsyncSession, organization_ids: Collection[uuid.UUID], as_of: datetime
) -> dict[uuid.UUID, dict[str, float]]:
    """Every input rate the organizations override at ``as_of``, by the key it is stored under. The newest
    applicable period wins, as in resolve_organization_override.
    """
    ids = sorted(organization_ids)
    rates: dict[uuid.UUID, dict[str, float]] = {}
    for start in range(0, len(ids), _KEY_CHUNK):
        stmt = (
            select(
                OrganizationModelPricing.organization_id,
                OrganizationModelPricing.model_key,
                OrganizationModelPricing.input_price_per_million,
            )
            .where(
                OrganizationModelPricing.organization_id.in_(ids[start : start + _KEY_CHUNK]),
                *_applicable_organization_override(as_of),
            )
            .order_by(OrganizationModelPricing.effective_from)
        )
        for organization_id, model_key, rate in (await db.execute(stmt)).all():
            rates.setdefault(organization_id, {})[model_key] = float(rate)
    return rates


def _override_period(row: OrganizationModelPricing) -> OverridePeriod:
    # effective_to keeps its None: open-ended means no end, where normalize_effective_at would read
    # it as ends now.
    effective_to = normalize_effective_at(row.effective_to) if row.effective_to is not None else None
    return OverridePeriod(
        normalize_effective_at(row.effective_from), effective_to, override_as_model_pricing(row), row.origin
    )


def resolve_organization_override(
    index: dict[str, list[OverridePeriod]],
    model_keys: Sequence[str],
    as_of: datetime,
    *,
    deployment_paid: bool = False,
) -> ModelPricing | None:
    """Must stay the same rule as _find_organization_override in SQL: the first key with any
    applicable period wins, then the newest period.
    """
    for model_key in model_keys:
        match: ModelPricing | None = None
        for period in index.get(model_key, ()):
            if period.effective_from > as_of:
                break
            if deployment_paid and period.origin != OPERATOR_ORIGIN:
                continue
            if period.effective_to is None or period.effective_to > as_of:
                match = period.pricing
        if match is not None:
            return match
    return None


def pricing_key_forms(model_key: str) -> list[str]:
    """Settlement, an organization override and the catalog offer the same forms in the same order,
    so a rate one finds another cannot miss.
    """
    instance, separator, model = model_key.partition(":")
    if not separator:
        return [model_key]
    forms = [model_key, f"{instance}/{model}"]
    parent = _region_parent(instance) if _region_parent is not None else None
    if parent is not None:
        forms += [f"{parent}:{model}", f"{parent}/{model}"]
    return forms


def legacy_tool_price_keys(config: GatewayConfig) -> set[str]:
    """Such a row is a tool's, never a model's, wherever the price list is read."""
    return {
        form
        for key in config.legacy_search_tool_keys() | config.legacy_fetch_tool_keys()
        for form in pricing_key_forms(key)
    }


async def _find_by_model_key(db: AsyncSession, model_key: str, as_of: datetime) -> ModelPricing | None:
    stmt = (
        select(ModelPricing)
        .where(
            ModelPricing.kind == MODEL_KIND,
            ModelPricing.model_key == model_key,
            ModelPricing.effective_at <= as_of,
        )
        .order_by(ModelPricing.effective_at.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


def _canonical_key_form(model_key: str) -> str:
    instance, separator, model = model_key.partition("/")
    # A colon in the model id is still a legacy slash key. A colon before the first slash is already
    # canonical (``openrouter:meta/llama-3``).
    if separator and ":" not in instance:
        return f"{instance}:{model}"
    return model_key


async def rates_in_force(
    db: AsyncSession,
    *,
    as_of: datetime | None = None,
    limit: int,
    exclude_key_prefix: str | None = None,
) -> list[ModelPricing]:
    """Must agree with find_model_pricing: a model stored under both key spellings is reported once,
    under the key a lookup would return.
    """
    lookup_time = normalize_effective_at(as_of)
    latest_effective = (
        select(ModelPricing.model_key.label("model_key"), func.max(ModelPricing.effective_at).label("effective_at"))
        .where(ModelPricing.kind == MODEL_KIND, ModelPricing.effective_at <= lookup_time)
        .group_by(ModelPricing.model_key)
        .subquery()
    )
    stmt = select(ModelPricing).join(
        latest_effective,
        (ModelPricing.kind == MODEL_KIND)
        & (ModelPricing.model_key == latest_effective.c.model_key)
        & (ModelPricing.effective_at == latest_effective.c.effective_at),
    )
    if exclude_key_prefix is not None:
        stmt = stmt.where(ModelPricing.model_key.notlike(f"{exclude_key_prefix}%"))
    # Ordered by key so the page is stable between reads.
    rows = list((await db.execute(stmt.order_by(ModelPricing.model_key))).scalars())
    stored = {row.model_key for row in rows}
    in_force = [row for row in rows if _canonical_key_form(row.model_key) not in stored - {row.model_key}]
    return in_force[:limit]


async def _keys_shadowed_by_their_canonical_form(db: AsyncSession, as_of: datetime) -> set[str]:
    """Shadowed keys are excluded in SQL, since dropping rows after the window would make a short page
    and a wrong count. A model stored under both spellings is listed under its canonical key, unless
    only the legacy key has a rate in force.
    """

    candidates = set(
        (
            await db.scalars(
                select(distinct(ModelPricing.model_key)).where(
                    ModelPricing.kind == MODEL_KIND, ModelPricing.model_key.like("%/%")
                )
            )
        ).all()
    )
    legacy = {key: form for key in candidates if (form := _canonical_key_form(key)) != key}
    if not legacy:
        return set()
    keys = sorted({*legacy, *legacy.values()})
    stored: set[str] = set()
    in_force: set[str] = set()
    for start in range(0, len(keys), _KEY_CHUNK):
        chunk = keys[start : start + _KEY_CHUNK]
        result = await db.execute(
            select(ModelPricing.model_key, func.max(case((ModelPricing.effective_at <= as_of, 1), else_=0)))
            .where(ModelPricing.kind == MODEL_KIND, ModelPricing.model_key.in_(chunk))
            .group_by(ModelPricing.model_key)
        )
        for model_key, live in result.all():
            stored.add(model_key)
            if live:
                in_force.add(model_key)
    shadowed: set[str] = set()
    for key, form in legacy.items():
        if form not in stored:
            continue
        shadowed.add(form if key in in_force and form not in in_force else key)
    return shadowed


def _outside_providers(providers: Collection[str]) -> ColumnElement[bool]:
    if not providers:
        return true()
    return not_(
        or_(
            *(
                ModelPricing.model_key.startswith(f"{provider}{separator}", autoescape=True)
                for provider in sorted(providers)
                for separator in (":", "/")
            )
        )
    )


async def pricing_versions_page(
    db: AsyncSession, *, skip: int, limit: int, hidden_providers: Collection[str] = ()
) -> list[ModelPricing]:
    stmt = (
        select(ModelPricing)
        .where(_outside_providers(hidden_providers))
        .order_by(ModelPricing.model_key, ModelPricing.kind, ModelPricing.effective_at.desc())
        .offset(skip)
        .limit(limit)
    )
    return list((await db.execute(stmt)).scalars())


async def priced_model_count(db: AsyncSession) -> int:
    stmt = select(func.count(distinct(ModelPricing.model_key))).where(ModelPricing.kind == MODEL_KIND)
    return (await db.execute(stmt)).scalar_one()


async def price_in_effect(
    db: AsyncSession, keys: Sequence[str], as_of: datetime, kind: PricingKind = MODEL_KIND
) -> ModelPricing | None:
    for key in keys:
        stmt = (
            select(ModelPricing)
            .where(ModelPricing.kind == kind, ModelPricing.model_key == key, ModelPricing.effective_at <= as_of)
            .order_by(ModelPricing.effective_at.desc())
            .limit(1)
        )
        if pricing := (await db.execute(stmt)).scalar_one_or_none():
            return pricing
    return None


async def price_history(db: AsyncSession, keys: Sequence[str], kind: PricingKind = MODEL_KIND) -> list[ModelPricing]:
    for key in keys:
        stmt = (
            select(ModelPricing)
            .where(ModelPricing.kind == kind, ModelPricing.model_key == key)
            .order_by(ModelPricing.effective_at.desc())
        )
        if pricings := list((await db.execute(stmt)).scalars()):
            return pricings
    return []


async def price_rows_under_every_key(
    db: AsyncSession, keys: Sequence[str], kind: PricingKind = MODEL_KIND
) -> list[ModelPricing]:
    """A lookup falls through from one key spelling to the next, so a delete takes them all."""
    stmt = select(ModelPricing).where(ModelPricing.kind == kind, ModelPricing.model_key.in_(keys))
    return list((await db.execute(stmt)).scalars())


async def latest_price_version(db: AsyncSession, key: str, kind: PricingKind = MODEL_KIND) -> ModelPricing | None:
    stmt = (
        select(ModelPricing)
        .where(ModelPricing.kind == kind, ModelPricing.model_key == key)
        .order_by(ModelPricing.effective_at.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def price_version_at(
    db: AsyncSession, keys: Sequence[str], effective_at: datetime, kind: PricingKind = MODEL_KIND
) -> ModelPricing | None:
    for key in keys:
        stmt = select(ModelPricing).where(
            ModelPricing.kind == kind, ModelPricing.model_key == key, ModelPricing.effective_at == effective_at
        )
        if pricing := (await db.execute(stmt)).scalar_one_or_none():
            return pricing
    return None


async def current_rates_page(
    db: AsyncSession,
    *,
    skip: int,
    limit: int,
    as_of: datetime | None = None,
    hidden_providers: Collection[str] = (),
) -> tuple[list[ModelPricing], int]:
    """Falls back to the earliest scheduled row where nothing is in effect, so a queued rate shows;
    it agrees with rates_in_force wherever a rate is live.
    """

    lookup_time = normalize_effective_at(as_of)
    shadowed = await _keys_shadowed_by_their_canonical_form(db, lookup_time)
    # One grouped pass: MIN is the earliest row and COALESCE reaches it only when none has taken
    # effect; FULL OUTER JOIN is not portable to SQLite.
    chosen = (
        select(
            ModelPricing.kind.label("kind"),
            ModelPricing.model_key.label("model_key"),
            func.coalesce(
                func.max(case((ModelPricing.effective_at <= lookup_time, ModelPricing.effective_at))),
                func.min(ModelPricing.effective_at),
            ).label("effective_at"),
        )
        .where(or_(ModelPricing.kind != MODEL_KIND, ModelPricing.model_key.notin_(shadowed)) if shadowed else true())
        .where(_outside_providers(hidden_providers))
        .group_by(ModelPricing.kind, ModelPricing.model_key)
        .subquery()
    )
    # (kind, model_key, effective_at) is the primary key, so the join keeps one row per priced key.
    stmt = (
        select(ModelPricing)
        .join(
            chosen,
            (ModelPricing.kind == chosen.c.kind)
            & (ModelPricing.model_key == chosen.c.model_key)
            & (ModelPricing.effective_at == chosen.c.effective_at),
        )
        .order_by(ModelPricing.model_key, ModelPricing.kind)
        .offset(skip)
        .limit(limit)
    )
    rows = list((await db.execute(stmt)).scalars())
    count = await db.scalar(select(func.count()).select_from(chosen))
    return rows, count or 0


def is_free_pricing(pricing: ModelPricing | None) -> bool:
    """A rate is free only when nothing it bills has a price: cache, tier and ``rates`` block
    prices bill on their own even when the text rates are zero.
    """
    if pricing is None or any(to_decimal(getattr(pricing, field)) for field in RATE_FIELDS):
        return False
    tiers = [tier for tier in pricing.pricing_tiers or () if isinstance(tier, dict)]
    return all(not to_decimal(tier.get(field)) for tier in tiers for field in RATE_FIELDS) and block_is_free(
        pricing.rates
    )


async def find_model_pricing(
    db: AsyncSession,
    provider: str | None,
    model: str,
    *,
    as_of: datetime | None = None,
    use_defaults: bool = True,
    organization_id: uuid.UUID | None = None,
    deployment_paid: bool = False,
) -> ModelPricing | None:
    """use_defaults=False skips the fallback for keys that are not models, since the bare-name match
    would give a tool named like a model that model's rate.
    """

    resolved = await resolve_model_pricing(
        db,
        provider,
        model,
        as_of=as_of,
        use_defaults=use_defaults,
        organization_id=organization_id,
        deployment_paid=deployment_paid,
    )
    return resolved.pricing if resolved is not None else None


class ResolvedPricing(NamedTuple):
    """effective_at is None for a default, whose dataset carries no date for the rate."""

    pricing: ModelPricing
    source: PriceSource
    reference: str | None = None
    effective_at: datetime | None = None


def is_estimated_rate(resolved: ResolvedPricing) -> bool:
    """Such a rate is one headline price, so a charge the provider states for the call is the better
    figure.
    """
    return resolved.source == "defaults" or resolved.pricing.origin == SEED_ORIGIN


class PricingProvenance(NamedTuple):
    source: PriceSource
    reference: str | None
    effective_at: datetime | None


def pricing_provenance(resolved: ResolvedPricing) -> PricingProvenance:
    """A reference past the column limit is recorded as unknown, since an oversized value would fail
    the insert on PostgreSQL.
    """
    reference = resolved.reference
    if reference is not None and len(reference) > PRICING_REFERENCE_MAX_LENGTH:
        reference = None
    return PricingProvenance(resolved.source, reference, resolved.effective_at)


# A write takes effect at once in its own process; other workers pick it up within the TTL, as do
# rates scheduled to start or end.
PRICING_CACHE_TTL_SECONDS = 30.0
_PRICING_CACHE_MAX_ENTRIES = 10_000

_stored_prices: dict[tuple[uuid.UUID | None, str, bool], tuple[float, ResolvedPricing | None]] = {}
_stored_prices_generation = price_write_generation()


def reset_pricing_cache() -> None:
    _stored_prices.clear()


def _cached_stored_pricing(key: tuple[uuid.UUID | None, str, bool]) -> tuple[bool, ResolvedPricing | None]:
    global _stored_prices_generation
    generation = price_write_generation()
    if generation != _stored_prices_generation:
        _stored_prices.clear()
        _stored_prices_generation = generation
    cached = _stored_prices.get(key)
    if cached is None or cached[0] <= time.monotonic():
        return False, None
    return True, cached[1]


def _cache_stored_pricing(
    key: tuple[uuid.UUID | None, str, bool], resolved: ResolvedPricing | None, *, read_at_generation: int
) -> ResolvedPricing | None:
    if resolved is not None and resolved.source == "deployment":
        resolved = resolved._replace(pricing=_transient_copy(resolved.pricing))
    if read_at_generation == price_write_generation():
        if len(_stored_prices) >= _PRICING_CACHE_MAX_ENTRIES:
            _stored_prices.clear()
        _stored_prices[key] = (time.monotonic() + PRICING_CACHE_TTL_SECONDS, resolved)
    return resolved


def _transient_copy(row: ModelPricing) -> ModelPricing:
    return ModelPricing(
        **{attribute.key: getattr(row, attribute.key) for attribute in inspect(ModelPricing).column_attrs}
    )


async def resolve_model_pricing(
    db: AsyncSession,
    provider: str | None,
    model: str,
    *,
    as_of: datetime | None = None,
    use_defaults: bool = True,
    organization_id: uuid.UUID | None = None,
    deployment_paid: bool = False,
) -> ResolvedPricing | None:
    """deployment_paid requests use only operator-set overrides, or a tenant could name the
    deployment's cost basis down to zero.
    """
    lookup_time = normalize_effective_at(as_of)
    model_key = f"{provider}:{model}" if provider else model
    cache_key = (organization_id, model_key, deployment_paid)
    use_cache = as_of is None and not pending_price_writes(db)

    hit, stored = _cached_stored_pricing(cache_key) if use_cache else (False, None)
    if not hit:
        generation = price_write_generation()
        key_forms = pricing_key_forms(model_key)
        if organization_id is not None:
            override = await _find_organization_override(
                db, organization_id, key_forms, lookup_time, operator_set_only=deployment_paid
            )
            if override is not None:
                pricing = override_as_model_pricing(override)
                stored = ResolvedPricing(pricing, "organization", str(override.id), pricing.effective_at)
        for key in key_forms:
            if stored is not None:
                break
            row = await _find_by_model_key(db, key, lookup_time)
            if row is not None:
                stored = ResolvedPricing(row, "deployment", row.model_key, normalize_effective_at(row.effective_at))
        if use_cache:
            stored = _cache_stored_pricing(cache_key, stored, read_at_generation=generation)
    if stored is not None:
        return stored

    if use_defaults and default_pricing_enabled():
        matched = default_pricing_match(provider, model, lookup_time)
        if matched is not None:
            return ResolvedPricing(matched[0], "defaults", matched[1])

    return None


# ModelPricing has only per-million-token columns, so a rate in another unit overloads
# input_price_per_million; the pricing domain owns that rule.


def flat_request_cost(pricing: ModelPricing | None) -> Decimal:
    """USD for one request at a per-request rate, which is stored as USD per million requests."""
    return request_rate(pricing)


def search_unit_cost(units: int, pricing: ModelPricing | None) -> Decimal:
    return max(units, 0) * request_rate(pricing)


def metered_search_units(pricing: ModelPricing | None, billed_units: Mapping[str, float] | None) -> int | None:
    """Only a model priced per request bills search units, at the count billed_search_units derives
    from the provider's report.
    """
    if not priced_per_request(pricing):
        return None
    return billed_search_units(billed_units)


def _detach(row: object) -> None:
    state = inspect(row, raiseerr=False)
    if state is not None and state.session is not None:
        state.session.expunge(row)


class RequestPrices:
    """A rate that takes effect while a request is in flight applies from the next request on."""

    def __init__(self, organization_id: uuid.UUID | None, repository: OrganizationModelPricingRepository) -> None:
        self.organization_id = organization_id
        self._repository = repository
        self._resolved: dict[tuple[str | None, str, bool], ResolvedPricing | None] = {}

    async def estimate_candidates(
        self,
        candidates: Sequence[tuple[str, str]],
        estimate: Callable[[ModelPricing], Decimal],
    ) -> dict[str, Decimal | None]:
        """A rate in a unit no completion meter reads is an unknown price: estimating it at nothing
        would rank it cheapest, which the pricing gate then refuses.
        """
        await self.prime(candidates)
        costs: dict[str, Decimal | None] = {}
        for provider, model in candidates:
            resolved = self._resolved[provider, model, False]
            priced = resolved is not None and has_completion_meter(resolved.pricing)
            costs[f"{provider}:{model}"] = estimate(resolved.pricing) if priced and resolved is not None else None
        return costs

    def known_rates(self, candidates: Sequence[tuple[str, str, bool]]) -> dict[str, OfferingRates | None]:
        """The token rates each candidate is listed at, by ``instance:model``, from what this request already
        looked up, so it costs no query; ``None`` where none was, or no completion meter is priced.
        """
        rates: dict[str, OfferingRates | None] = {}
        for provider, model, deployment_paid in candidates:
            resolved = self._resolved.get((provider, model, deployment_paid))
            pricing = resolved.pricing if resolved is not None else None
            if pricing is None or (pricing.unit or "token") != "token" or pricing.pricing_tiers:
                rates[f"{provider}:{model}"] = None
                continue
            input_rate = to_decimal(getattr(pricing, "input_price_per_million", None))
            output_rate = to_decimal(getattr(pricing, "output_price_per_million", None))
            rates[f"{provider}:{model}"] = (
                OfferingRates(
                    input_per_million=input_rate,
                    output_per_million=output_rate,
                    cache_read_per_million=to_decimal(getattr(pricing, "cache_read_price_per_million", None)),
                    cache_write_per_million=to_decimal(getattr(pricing, "cache_write_price_per_million", None)),
                )
                if input_rate is not None and output_rate is not None
                else None
            )
        return rates

    async def prime(self, candidates: Sequence[tuple[str, str]]) -> None:
        """Same precedence and provenance as resolve_model_pricing; these entries never populate the
        separate deployment-paid cache.
        """
        pending = [
            (provider, model) for provider, model in candidates if (provider, model, False) not in self._resolved
        ]
        if not pending:
            return
        now = normalize_effective_at(None)
        forms = {(provider, model): pricing_key_forms(f"{provider}:{model}") for provider, model in pending}
        keys = {key for values in forms.values() for key in values}
        overrides = (
            await self._repository.applicable_rows(self.organization_id, keys, now) if self.organization_id else {}
        )
        stored = await self._repository.deployment_rows(keys, now)
        for provider, model in pending:
            candidates_keys = forms[provider, model]
            override = next((overrides[key] for key in candidates_keys if key in overrides), None)
            row = next((stored[key] for key in candidates_keys if key in stored), None)
            resolved: ResolvedPricing | None = None
            if override is not None:
                price = override_as_model_pricing(override)
                resolved = ResolvedPricing(price, "organization", str(override.id), price.effective_at)
            elif row is not None:
                resolved = ResolvedPricing(row, "deployment", row.model_key, normalize_effective_at(row.effective_at))
            elif default_pricing_enabled():
                matched = default_pricing_match(provider, model, now)
                if matched is not None:
                    resolved = ResolvedPricing(matched[0], "defaults", matched[1])
            if resolved is not None:
                _detach(resolved.pricing)
            self._resolved[provider, model, False] = resolved

    async def resolve(
        self, db: AsyncSession, provider: str | None, model: str, *, deployment_paid: bool = False
    ) -> ResolvedPricing | None:
        key = (provider, model, deployment_paid)
        if key not in self._resolved:
            resolved = await resolve_model_pricing(
                db, provider, model, organization_id=self.organization_id, deployment_paid=deployment_paid
            )
            # Detached so a rollback between admission and settlement, which expires every session
            # instance, cannot expire the rate.
            if resolved is not None:
                _detach(resolved.pricing)
            self._resolved[key] = resolved
        return self._resolved[key]


async def price_tool_calls(
    db: AsyncSession,
    calls: Sequence[LabelCalls],
    *,
    as_of: datetime | None = None,
    organization_id: uuid.UUID | None = None,
    model_search_rate: ModelSearchRate | None = None,
) -> ToolCharges:
    """model_search_rate is read after the operator's rows and before the provider's list price."""
    lookups = {lookup for entry in calls if (lookup := tool_rate_lookup(entry)) is not None}
    rates = await _tool_rates(
        db, lookups, as_of=as_of, organization_id=organization_id, model_search_rate=model_search_rate
    )
    return charge_tool_calls(calls, rates)


async def resolve_tool_rate(
    db: AsyncSession,
    rate_keys: Sequence[RateKey],
    *,
    label: str | None = None,
    deployment_paid: bool | None = None,
    as_of: datetime | None = None,
    organization_id: uuid.UUID | None = None,
) -> ToolRate | None:
    """deployment_paid decides whose overrides count, as at settlement; None reads it off label."""
    paid = deployment_paid if deployment_paid is not None else paid_by_the_deployment(label)
    lookup = ToolRateLookup(tuple(rate_keys), paid)
    return (await _tool_rates(db, {lookup}, as_of=as_of, organization_id=organization_id))[lookup]


async def _tool_rates(
    db: AsyncSession,
    lookups: Collection[ToolRateLookup],
    *,
    as_of: datetime | None,
    organization_id: uuid.UUID | None,
    model_search_rate: ModelSearchRate | None = None,
) -> dict[ToolRateLookup, ToolRate | None]:
    """The models.dev fallback is not consulted: MCP tool names are caller-supplied, so a tool named
    like a model would bill at that model's rate.
    """
    if not lookups:
        return {}
    lookup_time = normalize_effective_at(as_of)
    forms = {form for lookup in lookups for rate_key in lookup.rate_keys for form in _rate_key_forms(rate_key)}
    overrides = await _tool_override_indexes(db, organization_id, forms) if organization_id is not None else {}
    deployment = await _deployment_rates(db, forms, lookup_time)
    return {
        lookup: _first_tool_rate(lookup, overrides, deployment, lookup_time, model_search_rate) for lookup in lookups
    }


def _rate_key_forms(rate_key: RateKey) -> list[tuple[PricingKind, str]]:
    if isinstance(rate_key, InstanceRateKey):
        legacy = pricing_key_forms(rate_key.legacy_key) if rate_key.legacy_key is not None else []
        return [(rate_key.kind, rate_key.name), *((MODEL_KIND, form) for form in legacy)]
    return [(MODEL_KIND, form) for form in pricing_key_forms(rate_key)]


async def _tool_override_indexes(
    db: AsyncSession, organization_id: uuid.UUID, forms: Collection[tuple[PricingKind, str]]
) -> dict[str, dict[str, list[OverridePeriod]]]:
    pairs = sorted(set(forms))
    indexes: dict[str, dict[str, list[OverridePeriod]]] = {}
    for start in range(0, len(pairs), _KEY_CHUNK):
        stmt = select(OrganizationModelPricing).where(
            OrganizationModelPricing.organization_id == organization_id,
            tuple_(OrganizationModelPricing.kind, OrganizationModelPricing.model_key).in_(
                pairs[start : start + _KEY_CHUNK]
            ),
        )
        for row in (await db.execute(stmt)).scalars():
            indexes.setdefault(row.kind, {}).setdefault(row.model_key, []).append(_override_period(row))
    for index in indexes.values():
        for periods in index.values():
            periods.sort(key=lambda period: period.effective_from)
    return indexes


async def _deployment_rates(
    db: AsyncSession, forms: Collection[tuple[PricingKind, str]], as_of: datetime
) -> dict[tuple[str, str], ModelPricing]:
    pairs = sorted(set(forms))
    found: dict[tuple[str, str], ModelPricing] = {}
    for start in range(0, len(pairs), _KEY_CHUNK):
        stmt = (
            select(ModelPricing)
            .where(
                tuple_(ModelPricing.kind, ModelPricing.model_key).in_(pairs[start : start + _KEY_CHUNK]),
                ModelPricing.effective_at <= as_of,
            )
            # Oldest first, so the last row kept for a key is its newest version.
            .order_by(ModelPricing.effective_at)
        )
        for row in (await db.execute(stmt)).scalars():
            found[(row.kind, row.model_key)] = row
    return found


def _is_old_key(rate_key: RateKey, kind: str) -> bool:
    return isinstance(rate_key, InstanceRateKey) and kind == MODEL_KIND


def _first_tool_rate(
    lookup: ToolRateLookup,
    overrides: Mapping[str, dict[str, list[OverridePeriod]]],
    deployment: Mapping[tuple[str, str], ModelPricing],
    as_of: datetime,
    model_search_rate: ModelSearchRate | None = None,
) -> ToolRate | None:
    """A provider-run search falls back to the model's own search rate when no key has a row, then
    the provider's list price.
    """
    for rate_key in lookup.rate_keys:
        forms = _rate_key_forms(rate_key)
        for kind, key in forms:
            override = resolve_organization_override(
                overrides.get(kind, {}), [key], as_of, deployment_paid=lookup.operator_set_only
            )
            if override is not None:
                return ToolRate(
                    rate_key, flat_request_cost(override), "organization", old_key=_is_old_key(rate_key, kind)
                )
        form = next((form for form in forms if form in deployment), None)
        if form is not None:
            return ToolRate(
                rate_key, flat_request_cost(deployment[form]), "deployment", old_key=_is_old_key(rate_key, form[0])
            )
    if model_search_rate is not None and any(is_provider_web_search_key(key) for key in lookup.rate_keys):
        return ToolRate(
            lookup.rate_keys[0], model_search_rate.unit_rate, model_search_rate.source, rules=model_search_rate.rules
        )
    if default_pricing_enabled():
        for rate_key in lookup.rate_keys:
            list_price = PROVIDER_TOOL_LIST_PRICES.get(rate_key) if isinstance(rate_key, str) else None
            if list_price is not None:
                return ToolRate(rate_key, list_price, "defaults")
    return None


def pricing_required_but_missing(pricing: ModelPricing | None, *, require_pricing: bool) -> bool:
    """Callers evaluate this after reserving budget so 404/403 take precedence over 402; a rate in a
    unit no meter reads counts as missing.
    """
    return require_pricing and not has_completion_meter(pricing)


def unbillable_rate_detail(model: str, *, unit: str, bills: str) -> str:
    return (
        f"Model '{model}' is priced per {unit}, which this request cannot be billed on, and require_pricing is on, "
        f"so it cannot be served. This endpoint bills {bills} (POST {API_ROOT}/pricing, or the pricing section "
        "of config.yml)."
    )


def no_pricing_error_detail(model: str, *, unit: str | None = None) -> str:
    """A new operator hits this on the first request and the fixes live only in a startup log, so
    the response spells them out.
    """
    if unit is not None:
        return (
            f"Model '{model}' is priced per {unit}, which no completion meter reads yet, and require_pricing is on, "
            f"so it cannot be billed. Price it in tokens or per request (POST {API_ROOT}/pricing, or the pricing "
            "section of config.yml)."
        )
    cause = f"No pricing is configured for model '{model}', and require_pricing is on, so it cannot be billed. "
    if default_pricing_enabled():
        return (
            f"{cause}Default pricing is on, and its bundled price list has no entry for this model. "
            f"Check the model name for a typo (GET {API_ROOT}/models lists the models this gateway serves), "
            f"or add pricing for a model the list does not cover (POST {API_ROOT}/pricing, "
            "or the pricing section of config.yml)."
        )
    return (
        f"{cause}Fix it either way: add pricing (POST {API_ROOT}/pricing, or the pricing section of config.yml), "
        f'or enable the default-pricing fallback (PATCH {API_ROOT}/settings {{"default_pricing": true}}) '
        "to meter with public list prices."
    )
