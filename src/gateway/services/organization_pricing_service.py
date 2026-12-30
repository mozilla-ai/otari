"""SQLite has no EXCLUDE or range types, so overlap is checked here and the schema holds a unique
index on period start; periods are half-open.
"""

import asyncio
import math
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.exceptions import TenancyValidationError
from gateway.exceptions.pricing_exceptions import (
    OrganizationPricingManagedModelError,
    OrganizationPricingNotFoundError,
    OrganizationPricingOperatorRateError,
    OrganizationPricingOverlapError,
    OrganizationPricingToolRateError,
)
from gateway.models.money import MAX_USD_RATE, to_usd, to_usd_or_none
from gateway.models.pricing import (
    API_ORIGIN,
    MODEL_KIND,
    OPERATOR_ORIGIN,
    ModelPricing,
    OrganizationModelPricing,
    PriceSource,
    PricingKind,
)
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.model_provider_port import HostedAccessDeniedError, ModelProviderPort
from gateway.repositories.organizations import BootstrapMarkerRepository
from gateway.repositories.pricing import OrganizationModelPricingRepository
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.organizations import BootstrapOperatorMarker
from gateway.services.pricing_service import (
    default_model_pricing,
    normalize_effective_at,
    override_as_model_pricing,
    pricing_key_forms,
)
from gateway.services.provider_kwargs import is_deployment_instance_key, split_selector
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME
from gateway.services.tenancy.org_provider_key_service import OrgProviderKeyService
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.types.price_unit import PriceUnit
from gateway.types.tool_charges import gateway_tool_pricing_key

# Each run is on the deployment's sandbox, so only the operator's rate prices it.
_CODE_EXECUTION_KEYS = frozenset(pricing_key_forms(gateway_tool_pricing_key(CODE_EXECUTION_TOOL_NAME)))
# An environment's own row, ``otari:code_execution:<image>``, in either spelling.
_CODE_EXECUTION_ENVIRONMENT_PREFIXES = tuple(f"{key}:" for key in sorted(_CODE_EXECUTION_KEYS))


@dataclass(frozen=True)
class PricingOverrideInput:
    """A dataclass so the service does not depend on the API layer; it carries no model_key since an
    update cannot change it.
    """

    input_price_per_million: float
    output_price_per_million: float
    cache_read_price_per_million: float | None
    cache_write_price_per_million: float | None
    pricing_tiers: list[dict[str, object]]
    effective_from: datetime
    effective_to: datetime | None
    unit: PriceUnit = "token"
    rates: dict[str, Any] | None = None


def _describe_period(effective_from: datetime, effective_to: datetime | None) -> str:
    start = effective_from.isoformat()
    if effective_to is None:
        return f"from {start} onwards"
    return f"{start} to {effective_to.isoformat()}"


@dataclass(frozen=True)
class EffectiveRate:
    source: PriceSource
    rates: ModelPricing
    row: OrganizationModelPricing | None
    """The organization's own row, when that rung answered, so a caller can edit it."""


def _rates_of(row: OrganizationModelPricing | ModelPricing) -> ModelPricing:
    if isinstance(row, ModelPricing):
        return row
    return override_as_model_pricing(row)


def _resolve_defaults(model_keys: Sequence[str], as_of: datetime) -> dict[str, ModelPricing]:
    resolved: dict[str, ModelPricing] = {}
    for model_key in model_keys:
        provider, _, model = model_key.partition(":")
        default = default_model_pricing(provider or None, model or model_key, as_of)
        if default is not None:
            resolved[model_key] = default
    return resolved


class OrganizationPricingService:
    def __init__(
        self,
        db: AsyncSession,
        config: GatewayConfig,
        *,
        model_provider: ModelProviderPort | None,
    ):
        """model_provider has no default, so a caller cannot drop the hosted-credential check by
        accident.
        """
        self.db = db
        self.config = config
        self.organizations = OrganizationService(db, membership_listener=None)
        self.provider_keys = OrgProviderKeyService(db)
        self.model_provider = model_provider
        self.rows = OrganizationModelPricingRepository(db)

    async def rates_in_effect(
        self, organization_id: uuid.UUID, model_keys: Collection[str], as_of: datetime, *, lock: bool = False
    ) -> dict[str, EffectiveRate]:
        """A key nothing prices is absent from the result, not present with an empty rate; the order
        matches find_model_pricing. lock is for the organization's own rows, the only ones written here.
        """
        stored = await self.rows.applicable_rows(organization_id, model_keys, as_of, lock=lock)
        deployment = await self.rows.deployment_rows(model_keys, as_of)
        effective: dict[str, EffectiveRate] = {}
        unpriced: list[str] = []
        for model_key in model_keys:
            if (row := stored.get(model_key)) is not None:
                effective[model_key] = EffectiveRate("organization", _rates_of(row), row)
            elif (deployment_row := deployment.get(model_key)) is not None:
                effective[model_key] = EffectiveRate("deployment", _rates_of(deployment_row), None)
            else:
                unpriced.append(model_key)
        for model_key, default in (await self.community_defaults(unpriced, as_of)).items():
            effective[model_key] = EffectiveRate("defaults", _rates_of(default), None)
        return effective

    async def community_defaults(self, model_keys: Collection[str], as_of: datetime) -> dict[str, ModelPricing]:
        """Deliberately not gated on default_pricing_enabled, which governs the billing-time
        fallback, not what would this cost.
        """
        wanted = sorted(set(model_keys))
        if not wanted:
            return {}
        return await asyncio.to_thread(_resolve_defaults, wanted, as_of)

    async def stage_seeded_rates(self, rows: Sequence[OrganizationModelPricing]) -> None:
        """Staged, not committed; no overlap check since a seeded row is only written for a key
        rates_in_effect just reported unpriced.
        """
        if not rows:
            return
        self.rows.add_all(list(rows))
        await self.rows.flush()

    async def _writable_organization_id(self, user: TenancyUser) -> uuid.UUID:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(
            user=user,
            organization=organization,
        )
        return organization.id

    async def _readable_organization_id(self, user: TenancyUser) -> uuid.UUID:
        """No management gate: a member may see what their own requests are priced at."""
        organization = await self.organizations.get_active_organization_for_user(user)
        return organization.id

    async def raise_if_deployment_supplied(
        self,
        user: TenancyUser,
        model_key: str,
        organization_id: uuid.UUID,
        *,
        kind: PricingKind = MODEL_KIND,
    ) -> None:
        """Otherwise a tenant could name its own cost basis, even zero; settlement also prices
        deployment-paid requests only from operator overrides.
        """
        if await self._operates_deployment(user):
            return
        if kind != MODEL_KIND:
            raise OrganizationPricingToolRateError(kind, model_key)
        if model_key in _CODE_EXECUTION_KEYS or model_key.startswith(_CODE_EXECUTION_ENVIRONMENT_PREFIXES):
            raise OrganizationPricingToolRateError("code execution", model_key)
        if model_key in await self.deployment_supplied_keys(organization_id, [model_key]):
            raise OrganizationPricingManagedModelError(model_key)

    async def _operates_deployment(self, user: TenancyUser) -> bool:
        # Function-local import: the identity domain reaches this module through the providers
        # graph, so a module-scope import is a cycle.
        from gateway.services.identity import DeploymentAdministrationAccess  # noqa: PLC0415

        access = DeploymentAdministrationAccess(
            UserRepository(self.db),
            OrganizationMemberRepository(self.db),
            BootstrapOperatorMarker(BootstrapMarkerRepository(self.db)),
        )
        return await access.has_administration_access(user)

    async def _origin_for(self, user: TenancyUser) -> str:
        return OPERATOR_ORIGIN if await self._operates_deployment(user) else API_ORIGIN

    async def _raise_if_operator_rate(self, user: TenancyUser, row: OrganizationModelPricing) -> None:
        if row.origin == OPERATOR_ORIGIN and not await self._operates_deployment(user):
            raise OrganizationPricingOperatorRateError(row.model_key)

    async def deployment_supplied_keys(self, organization_id: uuid.UUID, model_keys: Collection[str]) -> set[str]:
        """A port refusal counts too, since the model still runs on a deployment-owned upstream; the
        port is asked once per provider before per model.
        """
        if not model_keys:
            return set()
        byo = await self.provider_keys.get_byo_providers(organization_id=organization_id)
        provider_served: dict[str, bool] = {}
        supplied: set[str] = set()
        for model_key in model_keys:
            split = split_selector(model_key)
            if split is not None and split[0] not in byo and not is_deployment_instance_key(self.config, model_key):
                provider = split[0]
                if provider not in provider_served:
                    provider_served[provider] = await self._hosted_serves_provider(organization_id, provider)
                if not provider_served[provider]:
                    continue
            if await self._is_deployment_supplied(organization_id, model_key, byo):
                supplied.add(model_key)
        return supplied

    async def _hosted_serves_provider(self, organization_id: uuid.UUID, provider: str) -> bool:
        if self.model_provider is None:
            return False
        try:
            credential = await self.model_provider.resolve_hosted_credential(
                organization_id=organization_id, workspace_id=None, provider=provider, model=None
            )
        except HostedAccessDeniedError:
            return True
        return credential is not None

    async def _is_deployment_supplied(
        self, organization_id: uuid.UUID, model_key: str, byo_providers: Collection[str]
    ) -> bool:
        if is_deployment_instance_key(self.config, model_key):
            return True
        if self.model_provider is None:
            return False
        split = split_selector(model_key)
        if split is None:
            return False
        provider, model = split
        # Keep this before the port call: the port's contract only covers a candidate no BYO key
        # serves.
        if provider in byo_providers:
            return False
        try:
            credential = await self.model_provider.resolve_hosted_credential(
                organization_id=organization_id,
                workspace_id=None,
                provider=provider,
                model=model,
            )
        except HostedAccessDeniedError:
            return True
        return credential is not None

    async def raise_if_overlapping(
        self,
        *,
        organization_id: uuid.UUID,
        model_key: str,
        effective_from: datetime,
        effective_to: datetime | None,
        exclude_id: uuid.UUID | None = None,
        kind: PricingKind = MODEL_KIND,
    ) -> None:
        """Two half-open periods overlap when each starts before the other ends; an open-ended
        period ends at infinity, so its comparison is dropped.
        """
        stmt = select(OrganizationModelPricing).where(
            OrganizationModelPricing.organization_id == organization_id,
            OrganizationModelPricing.kind == kind,
            OrganizationModelPricing.model_key == model_key,
            # NULL is open ended, which always satisfies this.
            or_(
                OrganizationModelPricing.effective_to.is_(None),
                OrganizationModelPricing.effective_to > effective_from,
            ),
        )
        if effective_to is not None:
            # Omitted when open ended: a Python None check inside or_() would be a literal and
            # quietly collapse the whole clause.
            stmt = stmt.where(OrganizationModelPricing.effective_from < effective_to)
        if exclude_id is not None:
            stmt = stmt.where(OrganizationModelPricing.id != exclude_id)

        clash = (await self.db.execute(stmt.limit(1))).scalar_one_or_none()
        if clash is not None:
            raise OrganizationPricingOverlapError(
                model_key,
                _describe_period(clash.effective_from, clash.effective_to),
            )

    async def list_for_caller(
        self,
        user: TenancyUser,
        *,
        model_key: str | None = None,
        kind: PricingKind | None = None,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[list[OrganizationModelPricing], int]:
        """Paged because the table grows a row per model per period; model_key narrows so an editor
        sees every period stored for that model.
        """
        organization_id = await self._readable_organization_id(user)
        return await self.rows.page_for_organization(
            organization_id, model_key=model_key, kind=kind, skip=skip, limit=limit
        )

    async def create_for_caller(
        self,
        user: TenancyUser,
        model_key: str,
        override: PricingOverrideInput,
        *,
        kind: PricingKind = MODEL_KIND,
    ) -> OrganizationModelPricing:
        organization_id = await self._writable_organization_id(user)
        await self.raise_if_deployment_supplied(user, model_key, organization_id, kind=kind)
        effective_from = normalize_effective_at(override.effective_from)
        effective_to = None if override.effective_to is None else normalize_effective_at(override.effective_to)
        validate_period(effective_from, effective_to)
        validate_rates(override)
        validate_unit(kind, override.unit)

        await self.raise_if_overlapping(
            organization_id=organization_id,
            model_key=model_key,
            effective_from=effective_from,
            effective_to=effective_to,
            kind=kind,
        )

        row = OrganizationModelPricing(
            organization_id=organization_id,
            kind=kind,
            model_key=model_key,
            input_price_per_million=to_usd(override.input_price_per_million),
            output_price_per_million=to_usd(override.output_price_per_million),
            cache_read_price_per_million=to_usd_or_none(override.cache_read_price_per_million),
            cache_write_price_per_million=to_usd_or_none(override.cache_write_price_per_million),
            pricing_tiers=override.pricing_tiers,
            effective_from=effective_from,
            effective_to=effective_to,
            unit=override.unit,
            rates=override.rates,
            origin=await self._origin_for(user),
        )
        self.db.add(row)
        await self._flush_or_conflict(organization_id, model_key, effective_from, kind=kind)
        return row

    async def _flush_or_conflict(
        self,
        organization_id: uuid.UUID,
        model_key: str,
        effective_from: datetime,
        *,
        exclude_id: uuid.UUID | None = None,
        kind: PricingKind = MODEL_KIND,
    ) -> None:
        """A racing writer hits the unique index at flush and is mapped to the overlap conflict; the
        rollback is required to keep the session usable.
        """
        try:
            await self.db.flush()
        except IntegrityError:
            await self.db.rollback()
            occupant = select(OrganizationModelPricing).where(
                OrganizationModelPricing.organization_id == organization_id,
                OrganizationModelPricing.kind == kind,
                OrganizationModelPricing.model_key == model_key,
                OrganizationModelPricing.effective_from == effective_from,
            )
            if exclude_id is not None:
                occupant = occupant.where(OrganizationModelPricing.id != exclude_id)
            clash = (await self.db.execute(occupant)).scalar_one_or_none()
            if clash is None:
                raise
            raise OrganizationPricingOverlapError(
                model_key,
                _describe_period(clash.effective_from, clash.effective_to),
            ) from None

    async def _owned_row(self, organization_id: uuid.UUID, pricing_id: uuid.UUID) -> OrganizationModelPricing:
        row = (
            await self.db.execute(
                select(OrganizationModelPricing).where(
                    OrganizationModelPricing.id == pricing_id,
                    OrganizationModelPricing.organization_id == organization_id,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise OrganizationPricingNotFoundError(pricing_id)
        return row

    async def replace_for_caller(
        self,
        user: TenancyUser,
        pricing_id: uuid.UUID,
        override: PricingOverrideInput,
    ) -> OrganizationModelPricing:
        """Editing re-prices future requests in the period; settled cost is stored on the usage row,
        so history does not move.
        """
        organization_id = await self._writable_organization_id(user)
        row = await self._owned_row(organization_id, pricing_id)
        await self._raise_if_operator_rate(user, row)
        kind = cast(PricingKind, row.kind)
        await self.raise_if_deployment_supplied(user, row.model_key, organization_id, kind=kind)

        effective_from = normalize_effective_at(override.effective_from)
        effective_to = None if override.effective_to is None else normalize_effective_at(override.effective_to)
        validate_period(effective_from, effective_to)
        validate_rates(override)
        validate_unit(kind, override.unit)

        await self.raise_if_overlapping(
            organization_id=organization_id,
            model_key=row.model_key,
            effective_from=effective_from,
            effective_to=effective_to,
            exclude_id=row.id,
            kind=kind,
        )

        row.input_price_per_million = to_usd(override.input_price_per_million)
        row.output_price_per_million = to_usd(override.output_price_per_million)
        row.cache_read_price_per_million = to_usd_or_none(override.cache_read_price_per_million)
        row.cache_write_price_per_million = to_usd_or_none(override.cache_write_price_per_million)
        row.pricing_tiers = override.pricing_tiers
        row.effective_from = effective_from
        row.effective_to = effective_to
        row.unit = override.unit
        if override.rates is not None:
            row.rates = override.rates
        # A seeded row's refresh moves it to each day's community default, so an admin-set rate must
        # drop the seed marking or be overwritten.
        row.origin = await self._origin_for(user)
        await self._flush_or_conflict(organization_id, row.model_key, effective_from, exclude_id=row.id, kind=kind)
        return row

    async def delete_for_caller(self, user: TenancyUser, pricing_id: uuid.UUID) -> None:
        """Usage already settled under the override keeps the cost it was billed."""
        organization_id = await self._writable_organization_id(user)
        row = await self._owned_row(organization_id, pricing_id)
        await self._raise_if_operator_rate(user, row)
        await self.db.delete(row)
        await self.db.flush()


def validate_rates(override: PricingOverrideInput) -> None:
    """The route bounds base rates, so this guards other callers; each refusal otherwise surfaces at
    flush as an internal fault.
    """
    rates = {
        "input_price_per_million": override.input_price_per_million,
        "output_price_per_million": override.output_price_per_million,
        "cache_read_price_per_million": override.cache_read_price_per_million,
        "cache_write_price_per_million": override.cache_write_price_per_million,
    }
    for field, value in rates.items():
        _require_storable_rate(field, value)
    for index, tier in enumerate(override.pricing_tiers):
        for tier_field, tier_rate in tier.items():
            if tier_field in rates:
                _require_storable_rate(f"pricing_tiers[{index}].{tier_field}", tier_rate)


def _require_storable_rate(field: str, value: object) -> None:
    if value is None:
        return
    if not isinstance(value, int | float):
        raise TenancyValidationError(f"{field} must be a number; got {value!r}")
    # Only a float has infinity; isfinite on an int too large for a float would raise where a
    # refusal belongs.
    if isinstance(value, float) and not math.isfinite(value):
        raise TenancyValidationError(f"{field} must be a finite number; got {value}")
    if value < 0:
        raise TenancyValidationError(f"{field} must be non-negative; got {value}")
    if value > MAX_USD_RATE:
        raise TenancyValidationError(f"{field} must be at most {MAX_USD_RATE:g}; got {value}")


def validate_unit(kind: PricingKind, unit: str) -> None:
    """Search and fetch rates are charged per call, so only the request unit is valid."""
    if kind != MODEL_KIND and unit != "request":
        raise TenancyValidationError(f"a {kind} rate is per call, so its unit is 'request'")


def validate_period(effective_from: datetime, effective_to: datetime | None) -> None:
    """Equality is refused too: a zero-width period resolves for nothing."""
    if effective_to is not None and effective_to <= effective_from:
        raise TenancyValidationError("effective_to must be after effective_from")


__all__ = [
    "EffectiveRate",
    "OrganizationPricingService",
    "PricingOverrideInput",
    "validate_period",
    "validate_rates",
    "validate_unit",
]
