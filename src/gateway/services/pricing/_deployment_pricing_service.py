"""A write is a new version at the current instant; a second write in the same instant lands on that
row rather than colliding on the composite key.
"""

import asyncio
import uuid
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from gateway.core.metered_pricing import quantize_rate
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.money import to_usd, to_usd_or_none
from gateway.models.pricing import API_ORIGIN, LISTED_ORIGIN, SEED_ORIGIN, ModelPricing, PriceRow, rates_of
from gateway.repositories.pricing import ModelPricingRepository, OrganizationModelPricingRepository
from gateway.types.price_rates import RateColumns, dump_rates, load_rates, rates_with_columns
from gateway.types.price_unit import PriceUnit

_CACHE_RATE_FIELDS = (
    "cache_read_price_per_million",
    "cache_write_price_per_million",
)
_RATE_FIELDS = ("input_price_per_million", "output_price_per_million", *_CACHE_RATE_FIELDS)


def _resolve_defaults(
    provider: str, models: Sequence[str], as_of: datetime, implementation: str | None
) -> dict[str, ModelPricing]:
    # Deferred: the flat pricing module imports this package, so a top-level import closes a cycle.
    from gateway.services.pricing_service import default_model_pricing

    resolved: dict[str, ModelPricing] = {}
    for model in models:
        default = default_model_pricing(provider, model, as_of, implementation=implementation)
        if default is not None:
            resolved[model] = default
    return resolved


def _listed_rate(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        rate = to_usd(value)
    except (ArithmeticError, ValueError):
        return None
    return rate if rate.is_finite() and rate >= 0 else None


def _quantized(value: Decimal | None) -> Decimal | None:
    return None if value is None else quantize_rate(to_usd(value))


def _same_rates_block(stored: PriceRow, default: ModelPricing) -> bool:
    """The columns cannot tell apart two blocks that differ only where no column reaches, such as a
    rate on another modality.
    """
    stored_block = _canonical_block(load_rates(dump_rates(rates_of(stored))))
    return bool(stored_block == _canonical_block(load_rates(dump_rates(rates_of(default)))))


def _canonical_block(value: Any) -> Any:
    """A listing's default may leave out each price's unit, which also means per token, so comparing
    raw would report a price change where there is none.
    """
    if isinstance(value, dict):
        canonical = {key: _canonical_block(item) for key, item in value.items() if item is not None}
        if "price" in canonical:
            canonical.setdefault("unit", "token")
        return canonical
    if isinstance(value, list):
        return [_canonical_block(item) for item in value]
    return value


class DeploymentPricingService:
    def __init__(
        self, uow: UnitOfWork, *, pricing: ModelPricingRepository, overrides: OrganizationModelPricingRepository
    ) -> None:
        self.uow = uow
        self.pricing = pricing
        self.overrides = overrides

    async def keys_with_a_price(self, model_keys: Collection[str]) -> set[str]:
        async with self.uow:
            return await self.pricing.keys_with_a_price(model_keys)

    async def current_versions(self, model_keys: Collection[str], as_of: datetime) -> dict[str, ModelPricing]:
        async with self.uow:
            return await self.pricing.latest_versions(model_keys, as_of=as_of)

    async def latest_versions(self, model_keys: Collection[str]) -> dict[str, ModelPricing]:
        async with self.uow:
            return await self.pricing.latest_versions(model_keys)

    async def defaults_for(
        self, provider: str, models: Collection[str], *, implementation: str | None = None
    ) -> dict[str, ModelPricing]:
        """The dataset walk is synchronous and runs per model, so it runs off the loop and a caller
        keeps it outside any transaction.
        """
        wanted = sorted(set(models))
        if not wanted:
            return {}
        return await asyncio.to_thread(_resolve_defaults, provider, wanted, datetime.now(UTC), implementation)

    def listed_rates(self, provider: str, listings: Mapping[str, Mapping[str, Any]]) -> dict[str, ModelPricing]:
        """A block without both a readable input and output rate prices nothing."""
        now = datetime.now(UTC)
        rates: dict[str, ModelPricing] = {}
        for model, block in listings.items():
            input_rate = _listed_rate(block.get("input_price_per_million"))
            output_rate = _listed_rate(block.get("output_price_per_million"))
            tiers = block.get("pricing_tiers")
            unit = block.get("unit")
            if input_rate is None or output_rate is None:
                continue
            rates[model] = self.pricing.transient_version(
                f"{provider}:{model}",
                now,
                input_price_per_million=input_rate,
                output_price_per_million=output_rate,
                cache_read_price_per_million=_listed_rate(block.get("cache_read_price_per_million")),
                cache_write_price_per_million=_listed_rate(block.get("cache_write_price_per_million")),
                pricing_tiers=[dict(tier) for tier in tiers if isinstance(tier, Mapping)]
                if isinstance(tiers, list)
                else [],
                unit=unit if isinstance(unit, str) and unit else "token",
                origin=LISTED_ORIGIN,
            )
        return rates

    async def store_defaults(self, defaults: Mapping[str, ModelPricing], effective_at: datetime) -> None:
        """Each keeps its origin, ``SEED_ORIGIN`` by default; that origin is what lets a refresh
        move a version, where one somebody chose is left alone.
        """
        if not defaults:
            return
        async with self.uow:
            for model_key, default in defaults.items():
                self.pricing.add_version(
                    model_key,
                    effective_at,
                    input_price_per_million=default.input_price_per_million,
                    output_price_per_million=default.output_price_per_million,
                    cache_read_price_per_million=default.cache_read_price_per_million,
                    cache_write_price_per_million=default.cache_write_price_per_million,
                    pricing_tiers=default.pricing_tiers or [],
                    unit=default.unit or "token",
                    origin=default.origin or SEED_ORIGIN,
                    rates=rates_of(default),
                )
            await self.pricing.flush()

    @staticmethod
    def rates_match(stored: PriceRow, default: ModelPricing) -> bool:
        """Compared at the column's scale, since the stored value was rounded and an exact
        comparison would reprice every model on every refresh.
        """
        for field in _RATE_FIELDS:
            if _quantized(getattr(stored, field)) != _quantized(getattr(default, field)):
                return False
        if (stored.unit or "token") != (default.unit or "token"):
            return False
        if list(stored.pricing_tiers or []) != list(default.pricing_tiers or []):
            return False
        return _same_rates_block(stored, default)

    async def write_rate(
        self,
        model_key: str,
        *,
        input_price_per_million: float,
        output_price_per_million: float,
        cache_rates: Mapping[str, float | None],
        unit: PriceUnit | None = None,
    ) -> ModelPricing:
        """Tiers carry forward only from an operator's version: tier rates are absolute, so new base
        rates over a seed or a listing drop its tiers. Prices no column holds carry forward while the
        unit is unchanged.
        """
        unknown = set(cache_rates) - set(_CACHE_RATE_FIELDS)
        if unknown:
            msg = f"not a cache rate: {sorted(unknown)}"
            raise ValueError(msg)
        effective_at = datetime.now(UTC)
        async with self.uow:
            latest = (await self.pricing.latest_versions([model_key], as_of=effective_at)).get(model_key)

            def cache_rate(field: str) -> Decimal | None:
                if field in cache_rates:
                    return to_usd_or_none(cache_rates[field])
                inherited: Decimal | None = getattr(latest, field) if latest is not None else None
                return inherited

            chosen = latest is not None and latest.origin not in (SEED_ORIGIN, LISTED_ORIGIN)
            columns = RateColumns(
                unit=unit or (latest.unit if latest is not None else "token"),
                input_price_per_million=to_usd(input_price_per_million),
                output_price_per_million=to_usd(output_price_per_million),
                cache_read_price_per_million=cache_rate("cache_read_price_per_million"),
                cache_write_price_per_million=cache_rate("cache_write_price_per_million"),
                pricing_tiers=tuple(latest.pricing_tiers or ()) if latest is not None and chosen else (),
            )
            block = rates_of(latest) if latest is not None and latest.unit == columns.unit else None
            rates = rates_with_columns(block, columns, keep_details=chosen)
            version = latest if latest is not None and latest.effective_at == effective_at else None
            if version is None:
                version = self.pricing.add_version(
                    model_key,
                    effective_at,
                    input_price_per_million=columns.input_price_per_million,
                    output_price_per_million=columns.output_price_per_million,
                    cache_read_price_per_million=columns.cache_read_price_per_million,
                    cache_write_price_per_million=columns.cache_write_price_per_million,
                    pricing_tiers=[dict(tier) for tier in columns.pricing_tiers],
                    unit=columns.unit,
                    origin=API_ORIGIN,
                    rates=rates,
                )
            else:
                version.input_price_per_million = columns.input_price_per_million
                version.output_price_per_million = columns.output_price_per_million
                version.cache_read_price_per_million = columns.cache_read_price_per_million
                version.cache_write_price_per_million = columns.cache_write_price_per_million
                version.pricing_tiers = [dict(tier) for tier in columns.pricing_tiers]
                version.unit = columns.unit
                version.rates = rates
                version.origin = API_ORIGIN
            await self.pricing.flush()
            return version

    async def all_keys(self) -> list[tuple[str, int]]:
        async with self.uow:
            return await self.pricing.all_keys()

    async def doomed_overrides(self, canonical_keys: Sequence[str]) -> list[tuple[uuid.UUID, uuid.UUID, str]]:
        """Which overrides a sweep spares depends on the organizations' own provider keys, which
        another domain holds.
        """
        if not canonical_keys:
            return []
        async with self.uow:
            return await self.overrides.ids_for_keys(canonical_keys)

    async def delete_keys(self, model_keys: Sequence[str], override_ids: Sequence[uuid.UUID]) -> tuple[int, int]:
        """The overrides go first: a moment where the entry is gone and the override is not would
        price a model the deployment no longer lists.
        """
        if not model_keys and not override_ids:
            return 0, 0
        async with self.uow:
            overrides = await self.overrides.delete_ids(override_ids)
            prices = await self.pricing.delete_keys(model_keys)
            return prices, overrides


__all__ = ["DeploymentPricingService"]
