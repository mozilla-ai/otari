from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any

from any_llm import AnyLLM
from any_llm.exceptions import AnyLLMError
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    ModelProviderPortDep,
    get_config,
    get_db,
    get_session_identity,
    require_deployment_operator,
    verify_catalog_reader,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import database_error
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.settings.pricing import (
    PRICE_PER_REQUEST_DESCRIPTION,
    PRICE_UNIT_DESCRIPTION,
    price_per_request_shorthand,
    rates_shorthand,
    token_prices_not_required,
)
from gateway.core.surface import Surface
from gateway.models.api_keys import APIKey
from gateway.models.money import USDRate, as_float, to_usd
from gateway.models.pricing import (
    API_ORIGIN,
    CACHE_RATE_FIELDS,
    MODEL_KIND,
    SET_PRICE_KEEPS,
    ModelPricing,
    PricingKind,
    apply_columns,
    price_write,
    rates_of,
)
from gateway.models.pricing_schemas import PRICING_KIND_DESCRIPTION, PricedKind, PricingTier, StoredPricingTier
from gateway.models.tenancy import User as TenancyUser
from gateway.services.alias_service import all_alias_names, resolve_effective_alias
from gateway.services.merged_catalog_service import hosted_providers_withheld_from
from gateway.services.policy_store import all_policy_names, resolve_effective_policy
from gateway.services.pricing_refresh_service import (
    PendingSnapshotChanged,
    PricingRefreshError,
    PricingRefreshPreview,
    list_accepted_snapshots,
    preview_pending_refresh,
    reject_price_refresh,
)
from gateway.services.pricing_service import (
    GATEWAY_TOOL_PRICING_PROVIDER,
    current_rates_page,
    default_model_pricing,
    default_pricing_enabled,
    default_pricing_reference,
    normalize_effective_at,
    price_history,
    price_in_effect,
    price_rows_under_every_key,
    price_version_at,
    priced_model_count,
    pricing_versions_page,
    rates_in_force,
)
from gateway.services.provider_kwargs import normalize_pricing_key, provider_key, split_selector
from gateway.types.price_rates import RATES_DESCRIPTION, RatesDocument, stored_rates
from gateway.types.price_unit import AcceptedPriceUnit

operator_router = APIRouter(
    prefix="/pricing",
    tags=["pricing"],
    dependencies=[Depends(require_deployment_operator)],
)
catalog_router = APIRouter(
    prefix="/pricing",
    tags=["pricing"],
    dependencies=[Depends(verify_catalog_reader)],
)

SURFACE = Surface("pricing")


async def _withheld_providers(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    model_provider: ModelProviderPortDep,
) -> frozenset[str]:
    return await hosted_providers_withheld_from(
        db, config, auth=auth, session_identity=session_identity, model_provider=model_provider
    )


WithheldProviders = Annotated[frozenset[str], Depends(_withheld_providers)]


def _pricing_not_found(model_key: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pricing for model '{model_key}' not found")


def _refuse_if_withheld(model_key: str, candidates: list[str], withheld: frozenset[str]) -> None:
    for candidate in candidates:
        split = split_selector(candidate)
        if split is not None and provider_key(split[0]) in withheld:
            raise _pricing_not_found(model_key)


_PENDING_CHANGED_DETAIL = "The pending models.dev refresh changed since it was previewed"


class SetPricingRequest(PricedKind):
    """Create a versioned per-model price, with optional cache and context tiers."""

    model_config = ConfigDict(json_schema_extra=token_prices_not_required)

    model_key: str = Field(
        description="Model identifier in format 'provider:model', or a search or fetch instance's name for those kinds"
    )
    input_price_per_million: USDRate = Field(
        description="Price per 1M of the rate's unit: input tokens, requests, images or characters"
    )
    output_price_per_million: USDRate = Field(
        description="Price per 1M output tokens; unused by a rate per request or per image"
    )
    cache_read_price_per_million: USDRate | None = Field(default=None, description="Price per 1M cached-input tokens")
    cache_write_price_per_million: USDRate | None = Field(
        default=None, description="Price per 1M cache-write (creation) tokens"
    )
    pricing_tiers: list[PricingTier] | None = Field(
        default=None,
        description="Whole-request context thresholds. Fields omitted by a tier inherit the base rate.",
    )
    effective_at: datetime | None = Field(
        default=None,
        description="ISO 8601 datetime from which this price applies. Defaults to now if omitted.",
    )
    unit: AcceptedPriceUnit = Field(default="token", description=PRICE_UNIT_DESCRIPTION)
    price_per_request: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, description=PRICE_PER_REQUEST_DESCRIPTION
    )
    rates: RatesDocument | None = Field(default=None, description=RATES_DESCRIPTION)

    @model_validator(mode="before")
    @classmethod
    def _expand_shorthands(cls, data: Any) -> Any:
        return price_per_request_shorthand(rates_shorthand(data))

    @model_validator(mode="after")
    def validate_unique_tier_thresholds(self) -> "SetPricingRequest":
        if self.pricing_tiers is not None:
            thresholds = [tier.min_input_tokens for tier in self.pricing_tiers]
            if len(thresholds) != len(set(thresholds)):
                raise ValueError("pricing_tiers must not repeat min_input_tokens")
        return self


class PricingResponse(BaseModel):
    """Response model for model pricing."""

    kind: str = Field(description=PRICING_KIND_DESCRIPTION)
    model_key: str
    effective_at: str
    input_price_per_million: float
    output_price_per_million: float
    cache_read_price_per_million: float | None
    cache_write_price_per_million: float | None
    pricing_tiers: list[StoredPricingTier]
    unit: str = Field(
        description="What the rates are per: token for a model, request, image or character for a non-token endpoint."
    )
    price_per_request: float | None = Field(
        default=None, description="USD for each request, for a rate per request; null for any other unit."
    )
    rates: RatesDocument = Field(description=RATES_DESCRIPTION)
    origin: str | None = Field(
        description="Which writer set this row: config, api, seed or migration. Null before origins were recorded.",
    )
    created_at: str
    updated_at: str

    @classmethod
    def from_model(cls, pricing: "ModelPricing") -> "PricingResponse":
        return cls(
            kind=pricing.kind or MODEL_KIND,
            model_key=pricing.model_key,
            effective_at=pricing.effective_at.isoformat(),
            input_price_per_million=float(pricing.input_price_per_million),
            output_price_per_million=float(pricing.output_price_per_million),
            cache_read_price_per_million=as_float(pricing.cache_read_price_per_million),
            cache_write_price_per_million=as_float(pricing.cache_write_price_per_million),
            pricing_tiers=[StoredPricingTier.model_validate(tier) for tier in pricing.pricing_tiers or []],
            unit=pricing.unit or "token",
            price_per_request=(
                float(Decimal(str(pricing.input_price_per_million)) / 1_000_000) if pricing.unit == "request" else None
            ),
            rates=stored_rates(rates_of(pricing)),
            origin=pricing.origin,
            created_at=pricing.created_at.isoformat(),
            updated_at=pricing.updated_at.isoformat(),
        )


class PricingRefreshChangeResponse(BaseModel):
    """One default model price changed by a pending refresh."""

    model_key: str
    change: str


class PricingRefreshPreviewResponse(BaseModel):
    """Reviewable summary of a pending models.dev refresh."""

    fetched_at: datetime
    added_count: int
    changed_count: int
    removed_count: int
    protected_model_count: int
    changes: list[PricingRefreshChangeResponse]
    changes_truncated: bool
    digest: str = Field(
        default="",
        description=(
            "Identity of the pending snapshot, to act on exactly this one: send it as `digest` to "
            "`POST /hosted-providers/catalog-update` to apply it, or to `POST /pricing/refresh/reject` to discard it."
        ),
    )
    needs_review: bool = Field(
        default=False,
        description="True when the update is implausibly large; the scheduled `auto` policy leaves it pending.",
    )
    review_reason: str | None = Field(default=None, description="Why the update needs review.")


class AcceptedSnapshotResponse(BaseModel):
    """One accepted models.dev snapshot in the history."""

    id: str
    accepted_at: datetime
    accepted_by: str = Field(
        description="`operator` for a catalog update an operator ran, `schedule` for the auto policy."
    )
    model_count: int


class PricingDriftRow(BaseModel):
    """A stored deployment rate beside the default it shadows."""

    model_key: str
    unit: str
    origin: str | None
    effective_at: str
    input_price_per_million: float
    output_price_per_million: float
    default_input_price_per_million: float | None = Field(
        description="What models.dev would meter this key at today. Null when the dataset does not know it."
    )
    default_output_price_per_million: float | None
    default_reference: str | None = Field(description="The models.dev entry the default came from.")
    input_delta_percent: float | None = Field(description="(stored - default) / default, as a percentage.")
    output_delta_percent: float | None


def _delta_percent(stored: float, default: float | None) -> float | None:
    if default is None:
        return None
    if default == 0:
        return None if stored == 0 else 100.0
    return round((stored - default) / default * 100, 1)


def _preview_response(preview: PricingRefreshPreview, protected_model_count: int) -> PricingRefreshPreviewResponse:
    return PricingRefreshPreviewResponse(
        fetched_at=preview.fetched_at,
        added_count=preview.added_count,
        changed_count=preview.changed_count,
        removed_count=preview.removed_count,
        protected_model_count=protected_model_count,
        changes=[
            PricingRefreshChangeResponse(model_key=change.model_key, change=change.change) for change in preview.changes
        ],
        changes_truncated=preview.changes_truncated,
        digest=preview.digest,
        needs_review=preview.needs_review,
        review_reason=preview.review_reason,
    )


def _candidate_model_keys(raw_key: str) -> list[str]:
    """Instance names are not any-llm providers, so AnyLLMError from the split is caught like
    ValueError to avoid a 500 on an instance key.
    """

    candidates = [raw_key]
    split = split_selector(raw_key)
    if split is not None:
        colon_form = f"{split[0]}:{split[1]}"
        if colon_form not in candidates:
            candidates.append(colon_form)

    try:
        provider, model_name = AnyLLM.split_model_provider(raw_key)
    except (ValueError, AnyLLMError):
        return candidates

    provider_value = provider_key(provider)
    if not provider_value:
        return candidates

    for key in (f"{provider_value}:{model_name}", f"{provider_value}/{model_name}"):
        if key not in candidates:
            candidates.append(key)
    return candidates


_KindQuery = Annotated[PricingKind, Query(description=PRICING_KIND_DESCRIPTION)]


def _candidates(model_key: str, kind: PricingKind, withheld: frozenset[str] = frozenset()) -> list[str]:
    if kind != MODEL_KIND:
        return [model_key]
    candidates = _candidate_model_keys(model_key)
    _refuse_if_withheld(model_key, candidates, withheld)
    return candidates


def _keys_that_price(model_key: str, kind: PricingKind) -> list[str]:
    """Every key whose row would still price this model, a named instance's included.

    A region instance's parent keys are another instance's, so they are left alone.
    """
    keys = _candidates(model_key, kind)
    if kind != MODEL_KIND:
        return keys
    for key in list(keys):
        if (split := split_selector(key)) is not None and (slash_form := f"{split[0]}/{split[1]}") not in keys:
            keys.append(slash_form)
    return keys


def _old_spelling(model_key: str, kind: PricingKind) -> str | None:
    """``model_key`` where it is a model's older ``provider/model`` spelling, which a row may sit under."""
    if kind != MODEL_KIND:
        return None
    split = split_selector(model_key)
    if split is None or model_key != f"{split[0]}/{split[1]}":
        return None
    return model_key


@operator_router.get("/refresh/pending", response_model=PricingRefreshPreviewResponse)
async def get_pending_pricing_refresh(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> PricingRefreshPreviewResponse:
    """The update the scheduled refresh has left waiting for review, if any.

    What the dashboard's notice reads. 404 when nothing is pending, so a page can
    ask on load without treating the common case as an error banner.
    """
    try:
        preview = await preview_pending_refresh(db)
    except PricingRefreshError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The pending models.dev data is invalid",
        ) from None
    if preview is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No pending models.dev refresh")
    return _preview_response(preview, await priced_model_count(db))


@operator_router.get("/snapshots", response_model=list[AcceptedSnapshotResponse])
async def list_pricing_snapshots(
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[AcceptedSnapshotResponse]:
    """The accepted default-price snapshots, newest first."""
    return [
        AcceptedSnapshotResponse(
            id=str(row.id), accepted_at=row.accepted_at, accepted_by=row.accepted_by, model_count=row.model_count
        )
        for row in await list_accepted_snapshots(db, limit=limit)
    ]


@operator_router.get("/drift", response_model=list[PricingDriftRow])
async def list_pricing_drift(
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> list[PricingDriftRow]:
    """Every stored deployment rate in force today, beside today's default for it.

    A stored row shadows the models.dev default silently and forever, whether
    it was a deliberate override or a copy of a then-current default. This is
    what makes the difference visible: a row that matches the default is a row
    that could be deleted, and a row far from it is one worth a second look.
    Tool rows (``otari:``) are per request and have no default to drift from,
    so they are left out.
    """
    now = normalize_effective_at(None)
    rows: list[PricingDriftRow] = []
    defaults_on = default_pricing_enabled()
    in_force = await rates_in_force(db, as_of=now, limit=limit, exclude_key_prefix=f"{GATEWAY_TOOL_PRICING_PROVIDER}:")
    for pricing in in_force:
        provider_part, separator, model_part = pricing.model_key.partition(":")
        provider = provider_part if separator else None
        model_name = model_part if separator else pricing.model_key
        default = default_model_pricing(provider, model_name, now) if defaults_on else None
        default_input = float(default.input_price_per_million) if default is not None else None
        default_output = float(default.output_price_per_million) if default is not None else None
        rows.append(
            PricingDriftRow(
                model_key=pricing.model_key,
                unit=pricing.unit or "token",
                origin=pricing.origin,
                effective_at=pricing.effective_at.isoformat(),
                input_price_per_million=float(pricing.input_price_per_million),
                output_price_per_million=float(pricing.output_price_per_million),
                default_input_price_per_million=default_input,
                default_output_price_per_million=default_output,
                default_reference=default_pricing_reference(provider, model_name, now) if default is not None else None,
                input_delta_percent=_delta_percent(float(pricing.input_price_per_million), default_input),
                output_delta_percent=_delta_percent(float(pricing.output_price_per_million), default_output),
            )
        )
    return rows


@operator_router.post("/refresh/reject", status_code=status.HTTP_204_NO_CONTENT)
async def reject_pricing_refresh(
    db: Annotated[AsyncSession, Depends(get_db)],
    digest: Annotated[
        str | None,
        Query(description="The `digest` of the previewed snapshot; 409 when the pending one differs."),
    ] = None,
) -> None:
    """Discard a reviewed default-price snapshot without applying it."""

    try:
        rejected = await reject_price_refresh(db, digest=digest)
    except PendingSnapshotChanged:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_PENDING_CHANGED_DETAIL) from None
    except PricingRefreshError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to discard the pending models.dev data",
        ) from None
    if not rejected:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No pending models.dev refresh to reject")


def _policy_pricing_detail(config: GatewayConfig, request: SetPricingRequest) -> str:
    """The name check is scope-blind but candidates resolve only in the default workspace; other
    workspaces get the generic wording.
    """
    spec = resolve_effective_policy(config, request.model_key)
    if spec is None:
        return (
            f"'{request.model_key}' is a routing policy, not a model. Pricing keys on the model a request "
            "resolves to, so set the price for the policy's candidates instead."
        )
    if not spec.is_dynamic:
        return (
            f"'{request.model_key}' is a routing policy for '{spec.default_target}', not a model. Pricing keys "
            f"on the model a request resolves to, so set the price for '{spec.default_target}' instead."
        )
    candidates = ", ".join(f"'{selector}'" for selector in spec.static_selectors())
    return (
        f"'{request.model_key}' is a routing policy, not a model, and it selects a candidate per request. "
        f"Pricing keys on the model a request resolves to, so set a price for each candidate instead: {candidates}."
    )


@operator_router.post("")
async def set_pricing(
    request: SetPricingRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> PricingResponse:
    """Set or update pricing for a model.

    An omitted cache rate or ``pricing_tiers`` keeps the value of the version in
    force at ``effective_at`` while ``unit`` is unchanged, whoever set it; an
    explicit null clears it. Without ``rates``, every other price of the block
    is kept only where an operator set that version, in the same unit; a web
    search price is per search and stays through a change of unit.

    Rejects an alias or a routing policy: pricing, budgets, and usage all key on
    the model a request resolves to, so a row stored under either name would
    never be read.
    """
    # Checked against the raw key: alias and policy names cannot contain a selector delimiter, and
    # an indirection for any scope is not a model key.
    if request.row_kind == MODEL_KIND and request.model_key in all_policy_names(config):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_policy_pricing_detail(config, request))
    if request.row_kind == MODEL_KIND and request.model_key in all_alias_names(config):
        alias_target = resolve_effective_alias(config, request.model_key)
        detail = (
            f"'{request.model_key}' is an alias, not a model. Pricing keys on the resolved target, "
            "so set the price for that instead."
        )
        if alias_target is not None:
            detail = (
                f"'{request.model_key}' is an alias for '{alias_target}', not a model. "
                f"Pricing keys on the resolved target, so set the price for '{alias_target}' instead."
            )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)

    normalized_key = (
        normalize_pricing_key(config, request.model_key) if request.row_kind == MODEL_KIND else request.model_key
    )
    effective_at = normalize_effective_at(request.effective_at)

    pricing = await price_version_at(db, [normalized_key], effective_at, request.row_kind)
    previous = pricing or await price_in_effect(
        db, _keys_that_price(normalized_key, request.row_kind), effective_at, request.row_kind
    )
    stated: dict[str, Any] = {
        name: getattr(request, name) for name in CACHE_RATE_FIELDS if name in request.model_fields_set
    }
    if "pricing_tiers" in request.model_fields_set:
        stated["pricing_tiers"] = [tier.model_dump(exclude_none=True) for tier in request.pricing_tiers or []]
    # The request carries JSON floats and the columns are exact, so the to_usd conversion is
    # explicit.
    columns, rates = price_write(
        previous,
        unit=request.unit,
        input_price_per_million=to_usd(request.input_price_per_million),
        output_price_per_million=to_usd(request.output_price_per_million),
        stated=stated,
        from_any_origin=SET_PRICE_KEEPS,
    )
    if request.rates is not None:
        rates = request.rates.document()

    if pricing is None:
        pricing = ModelPricing(kind=request.row_kind, model_key=normalized_key, effective_at=effective_at)
        db.add(pricing)
    apply_columns(pricing, columns)
    pricing.origin = API_ORIGIN
    pricing.rates = rates

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("set pricing", exc) from None
    await db.refresh(pricing)

    return PricingResponse.from_model(pricing)


@catalog_router.get("", openapi_extra=key_scope(None))
async def list_pricing(
    db: Annotated[AsyncSession, Depends(get_db)],
    withheld: WithheldProviders,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[PricingResponse]:
    """List every stored price version, of every kind.

    A row's ``kind`` says whether it prices a model or a search or fetch
    instance. A hosted provider restricted to another organization than the
    caller's is left out, as it is from the catalog.
    """
    pricings = await pricing_versions_page(db, skip=skip, limit=limit, hidden_providers=withheld)
    return [PricingResponse.from_model(pricing) for pricing in pricings]


class CurrentPricingPage(BaseModel):
    """One page of current prices, with the total number of priced keys of any kind."""

    data: list[PricingResponse]
    count: int


# Declared above the {model_key:path} routes, which would match current as a model key.
@catalog_router.get("/current", openapi_extra=key_scope(None))
async def list_current_pricing(
    db: Annotated[AsyncSession, Depends(get_db)],
    withheld: WithheldProviders,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> CurrentPricingPage:
    """List the rate each priced key is metered at, one row per kind and key.

    Listing prices answers the stored history, one row per ``effective_at``, so a
    page of that is a page of revisions rather than a page of keys. This
    answers one row per key: the newest rate that has taken effect, or the
    earliest scheduled rate for a key that has none yet. Every kind is returned,
    a row's ``kind`` telling a model's price from a search or fetch instance's,
    and ``count`` is the number of priced keys of any kind, so a caller can page
    without reading the collection to learn how long it is. A hosted provider
    restricted to another organization than the caller's is left out of both.
    """

    rows, count = await current_rates_page(db, skip=skip, limit=limit, hidden_providers=withheld)
    return CurrentPricingPage(data=[PricingResponse.from_model(row) for row in rows], count=count)


@catalog_router.get(
    "/{model_key:path}/history",
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "Nothing prices the model, or its hosted provider is restricted to another organization."
        }
    },
    openapi_extra=key_scope(None),
)
async def get_pricing_history(
    model_key: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    withheld: WithheldProviders,
    kind: _KindQuery = MODEL_KIND,
) -> list[PricingResponse]:
    """Return the full pricing history for a model, or for a search or fetch instance.

    A 404 for a model of a hosted provider restricted to another organization
    than the caller's.
    """

    candidates = _candidates(model_key, kind, withheld)
    pricings = await price_history(db, candidates, kind)
    if not pricings:
        raise _pricing_not_found(model_key)

    return [PricingResponse.from_model(pricing) for pricing in pricings]


@catalog_router.get(
    "/{model_key:path}",
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "Nothing prices the model, or its hosted provider is restricted to another organization."
        }
    },
    openapi_extra=key_scope(None),
)
async def get_pricing(
    model_key: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    withheld: WithheldProviders,
    as_of: Annotated[datetime | None, Query(description="ISO datetime for effective lookup", title="as_of")] = None,
    kind: _KindQuery = MODEL_KIND,
) -> PricingResponse:
    """Get pricing for a specific model, or a search or fetch instance, as of a timestamp.

    A 404 for a model of a hosted provider restricted to another organization
    than the caller's.
    """

    candidates = _candidates(model_key, kind, withheld)
    pricing = await price_in_effect(db, candidates, normalize_effective_at(as_of), kind)

    if not pricing:
        raise _pricing_not_found(model_key)

    return PricingResponse.from_model(pricing)


@operator_router.delete("/{model_key:path}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_pricing(
    model_key: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    effective_at: Annotated[
        datetime | None,
        Query(
            description="ISO datetime identifying a specific pricing row to delete",
        ),
    ] = None,
    kind: _KindQuery = MODEL_KIND,
) -> None:
    """Delete pricing entries for a model, or for a search or fetch instance.

    A model can be priced under ``provider:model`` and under the older
    ``provider/model``. The older spelling deletes the rows stored under exactly
    that spelling where there are any, and otherwise both, as a lookup falls
    through from one to the other. The current spelling deletes both.
    """

    keys = _keys_that_price(model_key, kind)
    old = _old_spelling(model_key, kind)
    if old is not None:
        alone = await price_rows_under_every_key(db, [model_key], kind, effective_at=effective_at)
        if alone:
            keys = [model_key]

    if effective_at is not None:
        normalized_effective_at = normalize_effective_at(effective_at)
        targets = await price_rows_under_every_key(db, keys, kind, effective_at=normalized_effective_at)
        if not targets:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Pricing for model '{model_key}' with effective_at {normalized_effective_at.isoformat()} not found"
                ),
            )
    else:
        targets = await price_rows_under_every_key(db, keys, kind)
        if not targets:
            raise _pricing_not_found(model_key)

    for pricing in targets:
        await db.delete(pricing)

    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error("delete pricing", exc) from None
