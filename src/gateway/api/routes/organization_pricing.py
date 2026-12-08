"""The caller's organization's model rate overrides.

Thin composition over `gateway.services.organization_pricing_service`: resolve
the caller's identity, call the service, return its typed result. The overlap
rule, the role gate, and the refusal to re-price a model the deployment supplies
the credential for all live there, and the domain errors it raises carry their
own statuses (see `gateway.exceptions.pricing_exceptions`), so nothing here
catches them.

Scoped to ``/me`` for the same reason `routes/organizations.py` is: a request
cannot name an organization at all, because a deployment with no overlay has exactly
one and the caller's identity already points at it. Multi-organization
administration is the overlay's to contribute.

These rates sit *above* ``/api/v1/pricing``, which stays the deployment price list.
A model with no override here prices exactly as it did before, and the resolution
order (override, deployment row, models.dev catalog) is
`services.pricing_service.find_model_pricing`.
"""

import re
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import CurrentIdentity, RequestSessionModelProviderPortDep, get_config, get_db, verify_master_key
from gateway.api.routes._helpers import database_error
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.settings.pricing import rates_shorthand, token_prices_not_required
from gateway.models.money import MAX_USD_RATE, as_float
from gateway.models.pricing import MODEL_KIND, OrganizationModelPricing, PricingKind, rates_of

# The tier shape comes from the deployment pricing route rather than a second
# copy here. An override resolves into a transient ``ModelPricing`` and is read by
# the same cost-math core, so a tier that meant something different on this
# surface would be a silent mispricing.
from gateway.models.pricing_schemas import PRICING_KIND_DESCRIPTION, PricedKind, PricingTier
from gateway.services.organization_pricing_service import (
    OrganizationPricingService,
    PricingOverrideInput,
)
from gateway.services.provider_kwargs import normalize_pricing_key
from gateway.types.price_rates import RATES_DESCRIPTION, RatesDocument, stored_rates
from gateway.types.price_unit import AcceptedPriceUnit

# Master key on the router, as every management router declares it.
# The role gate is a separate question answered in the service: the credential
# says a request is the operator's, the membership says whether that identity may
# change what the organization is billed.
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
# A model's pricing row is only ever read back under a prefixed selector, so a
# bare model name would store a rate nothing bills against: resolution builds
# ``provider:model`` from the request and would never match it. Enforced on the
# server, per kind, so the rule holds for every client. The legacy slash form is
# accepted because the resolution chain still looks for it.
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

    input_price_per_million: float = Field(
        ge=0,
        le=MAX_USD_RATE,
        description="Price per 1M of the rate's unit: input tokens, requests, images or characters",
    )
    output_price_per_million: float = Field(
        ge=0, le=MAX_USD_RATE, description="Price per 1M output tokens; unused by a rate per request or per image"
    )
    cache_read_price_per_million: float | None = Field(
        default=None, ge=0, le=MAX_USD_RATE, description="Price per 1M cached-input tokens"
    )
    cache_write_price_per_million: float | None = Field(
        default=None, ge=0, le=MAX_USD_RATE, description="Price per 1M cache-write (creation) tokens"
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
        """Refuse two tiers that share a threshold.

        The same rule ``SetPricingRequest`` and ``GatewayConfig`` already carry,
        and it has to be here too because the cost core resolves a tie by taking
        the first applicable entry (``max(applicable, key=...)`` in
        ``metered_pricing``), which makes the winning rate depend on JSON array
        order. Two rates for one threshold is a question with no answer, so it is
        refused rather than resolved arbitrarily.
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
        """A model key carries its provider (``PricedKind`` checks an instance's)."""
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
    body and an omitted optional rate is cleared, so the stored row is exactly
    what was sent. That is the opposite of ``POST /api/v1/pricing``, which inherits an
    omitted cache rate from the model's previous version, and deliberately so:
    that surface versions a catalog where each write adds a row, while this one
    edits a single row in place and an inheriting patch would make the result
    depend on what happened to be stored before.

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
    pricing_tiers: list[PricingTier]
    unit: str
    rates: RatesDocument = Field(description=RATES_DESCRIPTION)
    effective_from: datetime
    effective_to: datetime | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_model(cls, override: OrganizationModelPricing) -> "OrganizationModelPricingPublic":
        """Build the response from a stored row."""
        return cls(
            id=override.id,
            organization_id=override.organization_id,
            kind=override.kind or MODEL_KIND,
            model_key=override.model_key,
            # Narrowed for the wire only: the response contract is float and the
            # stored rates stay exact. See ``models/money.as_float``.
            input_price_per_million=float(override.input_price_per_million),
            output_price_per_million=float(override.output_price_per_million),
            cache_read_price_per_million=as_float(override.cache_read_price_per_million),
            cache_write_price_per_million=as_float(override.cache_write_price_per_million),
            pricing_tiers=[PricingTier.model_validate(tier) for tier in override.pricing_tiers or []],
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
    model_provider: RequestSessionModelProviderPortDep,
) -> OrganizationPricingService:
    """Build the pricing service on the request's session, provider map, and hosted-credential port."""
    return OrganizationPricingService(db, config, model_provider=model_provider)


ServiceDep = Annotated[OrganizationPricingService, Depends(get_organization_pricing_service)]


def _to_input(body: OrganizationModelPricingRates) -> PricingOverrideInput:
    """Translate a validated request body into the service's input.

    ``effective_from`` defaults to now here rather than in the service, so the
    instant a period starts is the one the request arrived at and is echoed back
    in the response.
    """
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
    """Commit the request's work, mapping a database failure to a status.

    The services flush rather than commit (the house contract), so the route owns
    the transaction boundary.

    The write race is *not* handled here, and that is the point worth knowing: the
    services flush before this runs, so the unique index refuses a racing duplicate
    there and ``OrganizationPricingService._flush_or_conflict`` maps it, having read
    back the row to prove which ``IntegrityError`` it was. What is left for this
    handler is an integrity failure the flush did not already see, which is why it
    answers with a generic conflict rather than naming a period it has not read.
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
