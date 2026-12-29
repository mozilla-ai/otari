import re
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import CurrentIdentity, ModelProviderPortDep, get_config, get_db, verify_master_key
from gateway.api.routes._helpers import database_error
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.settings.pricing import rates_shorthand, token_prices_not_required
from gateway.models.money import USDRate, as_float
from gateway.models.pricing import MODEL_KIND, OrganizationModelPricing, PricingKind, rates_of

# The tier shape is shared with the deployment pricing route because an override feeds the same cost
# core; a divergent tier would silently misprice.
from gateway.models.pricing_schemas import PRICING_KIND_DESCRIPTION, PricedKind, PricingTier, StoredPricingTier
from gateway.services.organization_pricing_service import (
    OrganizationPricingService,
    PricingOverrideInput,
)
from gateway.services.provider_kwargs import normalize_pricing_key
from gateway.types.price_rates import RATES_DESCRIPTION, RatesDocument, stored_rates
from gateway.types.price_unit import AcceptedPriceUnit

router = APIRouter(
    prefix="/organizations/me/pricing",
    tags=["organization-pricing"],
    dependencies=[Depends(verify_master_key)],
)

_MODEL_KEY_DESCRIPTION = (
    "For a model, 'provider:model', matching the key the deployment price list uses; a provider "
    "instance name is valid here ('home_lab:llama-3'), because pricing keys on the instance a "
    "request resolves to. For a search or fetch kind, the instance's name."
)
# Pricing is read back only under a prefixed selector, so a bare name would store a rate nothing
# bills; the legacy slash form still resolves.
_MODEL_KEY_PATTERN = r"^[^\s:/]+[:/][^\s]+$"
_EFFECTIVE_FROM_DESCRIPTION = "ISO 8601 datetime from which this rate applies, inclusive. Defaults to now."
_EFFECTIVE_FROM_REQUIRED_DESCRIPTION = (
    "ISO 8601 datetime from which this rate applies, inclusive. Required on a replacement, "
    "so an omitted value cannot silently move a stored period to the present."
)
_EFFECTIVE_TO_DESCRIPTION = (
    "ISO 8601 datetime at which this rate stops applying, exclusive. Null leaves it open ended. "
    "Because the end is exclusive, the next period may begin at exactly this instant without overlapping."
)


class OrganizationModelPricingRates(BaseModel):
    """The rates and period shared by the create and update bodies."""

    model_config = ConfigDict(json_schema_extra=token_prices_not_required)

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
    effective_from: datetime | None = Field(default=None, description=_EFFECTIVE_FROM_DESCRIPTION)
    effective_to: datetime | None = Field(default=None, description=_EFFECTIVE_TO_DESCRIPTION)
    unit: AcceptedPriceUnit = Field(
        default="token",
        description=(
            "What the rates are per: token for a model, request, image or character for a non-token endpoint. "
            "A completion model priced per request is charged one request per successful call."
            " Every rate is USD per million of its unit. A rate in a unit that has no meter yet is stored "
            "and prices nothing. The plural names tokens, requests and images are still read for one release."
        ),
    )
    rates: RatesDocument | None = Field(default=None, description=RATES_DESCRIPTION)

    @model_validator(mode="before")
    @classmethod
    def _expand_rates(cls, data: Any) -> Any:
        return rates_shorthand(data)

    @model_validator(mode="after")
    def validate_unique_tier_thresholds(self) -> "OrganizationModelPricingRates":
        """A tie is resolved by taking the first applicable entry, so the winning rate would depend
        on JSON array order; duplicate thresholds are refused.
        """
        if self.pricing_tiers is not None:
            thresholds = [tier.min_input_tokens for tier in self.pricing_tiers]
            if len(thresholds) != len(set(thresholds)):
                raise ValueError("pricing_tiers must not repeat min_input_tokens")
        return self


class OrganizationModelPricingCreate(PricedKind, OrganizationModelPricingRates):
    """Create one rate override for a model, or a search or fetch instance, for a period."""

    model_key: str = Field(min_length=1, max_length=255, description=_MODEL_KEY_DESCRIPTION)

    @model_validator(mode="after")
    def validate_model_key(self) -> "OrganizationModelPricingCreate":
        if self.row_kind == MODEL_KIND and re.fullmatch(_MODEL_KEY_PATTERN, self.model_key) is None:
            raise ValueError("model_key must be 'provider:model'")
        return self


class OrganizationModelPricingUpdate(OrganizationModelPricingRates):
    """Replace an override's rates and period.

    ``effective_from`` is required here, where a create defaults it to now. A
    replacement states the whole row, so defaulting an omitted start would move a
    stored period to the present: an operator editing next quarter's rate through
    a client that does not send the field would silently bring it into effect
    today, or collide with the period that currently applies. Stating it is the
    only reading that cannot surprise.

    A full replacement rather than a patch: every rate field is present in the
    body and an omitted optional rate is cleared. That is the opposite of
    ``POST /api/v1/pricing``, which keeps an omitted cache rate from the version
    in force in the same unit, and deliberately so: that surface versions a
    catalog where each write adds a row, while this one edits a single row in
    place and an inheriting patch would make the result depend on what happened
    to be stored before.

    The exception is a price in ``rates`` that no rate field holds (web search,
    another modality, reasoning, a multiplier): omitting ``rates`` keeps it
    while ``unit`` is unchanged (a web search price, being per search, through a
    change of unit too), and sending ``rates`` replaces the whole block. A row
    nobody has edited since the catalog seeded it drops them once an edit moves
    a rate field.

    ``model_key`` is absent because it is immutable. Repointing an override at
    another model is retiring one and creating another, which is two requests.
    """

    effective_from: datetime = Field(description=_EFFECTIVE_FROM_REQUIRED_DESCRIPTION)


class OrganizationModelPricingPublic(BaseModel):
    """One stored rate override."""

    id: uuid.UUID
    organization_id: uuid.UUID
    kind: str = Field(description=PRICING_KIND_DESCRIPTION)
    model_key: str
    input_price_per_million: float
    output_price_per_million: float
    cache_read_price_per_million: float | None
    cache_write_price_per_million: float | None
    pricing_tiers: list[StoredPricingTier]
    unit: str
    rates: RatesDocument = Field(description=RATES_DESCRIPTION)
    effective_from: datetime
    effective_to: datetime | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_model(cls, override: OrganizationModelPricing) -> "OrganizationModelPricingPublic":
        return cls(
            id=override.id,
            organization_id=override.organization_id,
            kind=override.kind or MODEL_KIND,
            model_key=override.model_key,
            # Narrowed to float for the wire only; stored rates stay exact.
            input_price_per_million=float(override.input_price_per_million),
            output_price_per_million=float(override.output_price_per_million),
            cache_read_price_per_million=as_float(override.cache_read_price_per_million),
            cache_write_price_per_million=as_float(override.cache_write_price_per_million),
            pricing_tiers=[StoredPricingTier.model_validate(tier) for tier in override.pricing_tiers or []],
            unit=override.unit or "token",
            rates=stored_rates(rates_of(override)),
            effective_from=override.effective_from,
            effective_to=override.effective_to,
            created_at=override.created_at,
            updated_at=override.updated_at,
        )


class OrganizationModelPricingsPublic(BaseModel):
    """One page of the organization's overrides, and how many there are in total.

    The envelope shape the platform's equivalent endpoint returns, kept so the
    generated dashboard client stays recognizable across both trees. ``count`` is
    the total rather than the length of ``data``, which is what lets a client tell
    whether another page is owed.
    """

    data: list[OrganizationModelPricingPublic]
    count: int


def get_organization_pricing_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    model_provider: ModelProviderPortDep,
) -> OrganizationPricingService:
    return OrganizationPricingService(db, config, model_provider=model_provider)


ServiceDep = Annotated[OrganizationPricingService, Depends(get_organization_pricing_service)]


def _to_input(body: OrganizationModelPricingRates) -> PricingOverrideInput:
    return PricingOverrideInput(
        input_price_per_million=body.input_price_per_million,
        output_price_per_million=body.output_price_per_million,
        cache_read_price_per_million=body.cache_read_price_per_million,
        cache_write_price_per_million=body.cache_write_price_per_million,
        pricing_tiers=[tier.model_dump(exclude_none=True) for tier in body.pricing_tiers or []],
        effective_from=body.effective_from or datetime.now(tz=UTC),
        effective_to=body.effective_to,
        unit=body.unit,
        rates=None if body.rates is None else body.rates.document(),
    )


async def _commit(db: AsyncSession, operation: str) -> None:
    """Services flush, not commit; a racing duplicate is refused at flush and mapped by
    _flush_or_conflict, so only unseen integrity failures reach here.
    """
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Another override for this model and period was stored while this request was in flight. "
                "Re-read the overrides and try again."
            ),
        ) from None
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error(operation, exc) from None


@router.get("")
async def list_organization_pricing(
    identity: CurrentIdentity,
    service: ServiceDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    model_key: Annotated[
        str | None,
        Query(description="Return only this model's periods, in the canonical 'provider:model' form."),
    ] = None,
    kind: Annotated[PricingKind | None, Query(description="Return only overrides of this kind.")] = None,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
) -> OrganizationModelPricingsPublic:
    """List the organization's rate overrides.

    Readable by any member: these rates decide what the caller's own requests
    cost, so they are not withheld from the people billed at them. Writing needs
    an owner or admin.

    Paged on the same bounds the rest of the tenancy surface uses, because the
    table grows a row per model per period. ``count`` is the total, so a client
    knows whether another page is owed.

    ``model_key`` narrows to one model, which is what an editor for that model
    needs: every period stored for it, so it can open on the one in force and
    refuse a new one that would overlap. Normalized the same way a write is, so
    a legacy ``provider/model`` spelling finds the rows a canonical one stored.
    """
    normalized = normalize_pricing_key(config, model_key) if model_key and kind in (None, MODEL_KIND) else model_key
    overrides, total = await service.list_for_caller(identity, model_key=normalized, kind=kind, skip=skip, limit=limit)
    return OrganizationModelPricingsPublic(
        data=[OrganizationModelPricingPublic.from_model(override) for override in overrides],
        count=total,
    )


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_403_FORBIDDEN: {
            "description": (
                "The deployment holds the credential that serves the model, or runs the tool on its own account."
            )
        },
        status.HTTP_409_CONFLICT: {"description": "The period overlaps one already stored for the model."},
    },
)
async def create_organization_pricing(
    body: OrganizationModelPricingCreate,
    identity: CurrentIdentity,
    service: ServiceDep,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> OrganizationModelPricingPublic:
    """Set the organization's rate for a model over a period.

    Refused with a 409 when the period overlaps one already stored for that model,
    naming the period it collides with, rather than shadowing it. Refused with a
    403 when the deployment, not the caller's organization, holds the credential
    that serves the model, whether through one of its own provider instances or a
    hosted credential the bound port supplies because no usable BYO credential of
    the organization's own covers every one of its workspaces: either way the
    deployment settles the upstream bill, so its rate is the deployment price
    list's rather than a tenant's.

    A rate on a tool the deployment's own account runs, a search or fetch tool's
    or ``otari:code_execution``, is refused with a 403 for the same reason.

    The key is normalized to its canonical ``instance:model`` form first, the same
    call ``POST /api/v1/pricing`` makes, and that is what makes one model one row
    rather than one per spelling. Stored verbatim, ``openai:gpt-4o`` and
    ``openai/gpt-4o`` are two keys: the overlap rule would not see them as
    colliding, and both would resolve, with the canonical one preferred, leaving
    the other dormant until the first is deleted. Normalizing on the way in is
    what stops that pair existing at all.
    """
    model_key = normalize_pricing_key(config, body.model_key) if body.row_kind == MODEL_KIND else body.model_key
    override = await service.create_for_caller(identity, model_key, _to_input(body), kind=body.row_kind)
    response = OrganizationModelPricingPublic.from_model(override)
    await _commit(db, "create organization pricing")
    return response


@router.put(
    "/{pricing_id}",
    responses={
        status.HTTP_403_FORBIDDEN: {
            "description": "The deployment serves the model or runs the tool, or the deployment operator set the rate."
        }
    },
)
async def replace_organization_pricing(
    pricing_id: uuid.UUID,
    body: OrganizationModelPricingUpdate,
    identity: CurrentIdentity,
    service: ServiceDep,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> OrganizationModelPricingPublic:
    """Replace an override's rates and period.

    Future requests in the period price at the new rate; usage already settled
    keeps the cost it was billed, because a settled cost is stored on the usage
    row rather than recomputed.

    Refused with a 403 on the same deployment-supplied rules the create path
    carries, so an edit cannot store a rate a create would refuse, and with a
    403 for a rate the deployment operator
    set, which only the operator may change.
    """
    override = await service.replace_for_caller(identity, pricing_id, _to_input(body))
    response = OrganizationModelPricingPublic.from_model(override)
    await _commit(db, "replace organization pricing")
    return response


@router.delete(
    "/{pricing_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={status.HTTP_403_FORBIDDEN: {"description": "The deployment operator set the rate."}},
)
async def delete_organization_pricing(
    pricing_id: uuid.UUID,
    identity: CurrentIdentity,
    service: ServiceDep,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    """Remove an override, returning the model to the deployment price list.

    Refused with a 403 for a rate the deployment operator set, which only the
    operator may remove.
    """
    await service.delete_for_caller(identity, pricing_id)
    await _commit(db, "delete organization pricing")
