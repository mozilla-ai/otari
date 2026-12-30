"""Every statement is dialect-neutral because the OSS edition runs on SQLite: a newest-version read
is a MAX subquery, not DISTINCT ON.
"""

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any, Never, cast

from sqlalchemy import ColumnElement, CursorResult, and_, delete, func, inspect, select

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.pricing import MODEL_KIND, ModelPricing
from gateway.repositories.base_repository import BaseRepository

# A key list long enough to exceed SQLite's default bind-parameter limit is a realistic page of one
# provider's models.
_KEY_CHUNK = 500


def transient_pricing(row: ModelPricing, **changed: Any) -> ModelPricing:
    columns = {attribute.key: getattr(row, attribute.key) for attribute in inspect(ModelPricing).column_attrs}
    return ModelPricing(**{**columns, **changed})


class ModelPricingRepository(BaseRepository[ModelPricing, Never, Never]):
    def __init__(self, uow: UnitOfWork):
        super().__init__(uow, ModelPricing)

    async def keys_with_a_price(self, model_keys: Collection[str]) -> set[str]:
        keys = sorted(set(model_keys))
        priced: set[str] = set()
        for start in range(0, len(keys), _KEY_CHUNK):
            chunk = keys[start : start + _KEY_CHUNK]
            result = await self.db.execute(
                select(ModelPricing.model_key)
                .where(ModelPricing.kind == MODEL_KIND, ModelPricing.model_key.in_(chunk))
                .distinct()
            )
            priced |= set(result.scalars().all())
        return priced

    async def latest_versions(
        self, model_keys: Collection[str], *, as_of: datetime | None = None
    ) -> dict[str, ModelPricing]:
        keys = sorted(set(model_keys))
        latest: dict[str, ModelPricing] = {}
        for start in range(0, len(keys), _KEY_CHUNK):
            chunk = keys[start : start + _KEY_CHUNK]
            conditions: list[ColumnElement[bool]] = [ModelPricing.kind == MODEL_KIND, ModelPricing.model_key.in_(chunk)]
            if as_of is not None:
                conditions.append(ModelPricing.effective_at <= as_of)
            newest = (
                select(
                    ModelPricing.model_key.label("model_key"),
                    func.max(ModelPricing.effective_at).label("effective_at"),
                )
                .where(*conditions)
                .group_by(ModelPricing.model_key)
                .subquery()
            )
            result = await self.db.execute(
                select(ModelPricing).join(
                    newest,
                    and_(
                        ModelPricing.kind == MODEL_KIND,
                        ModelPricing.model_key == newest.c.model_key,
                        ModelPricing.effective_at == newest.c.effective_at,
                    ),
                )
            )
            for row in result.scalars():
                latest[row.model_key] = row
        return latest

    async def earliest_scheduled(self, model_key: str, *, as_of: datetime) -> ModelPricing | None:
        """The first version of the key that takes effect after ``as_of``."""
        result = await self.db.execute(
            select(ModelPricing)
            .where(
                ModelPricing.kind == MODEL_KIND,
                ModelPricing.model_key == model_key,
                ModelPricing.effective_at > as_of,
            )
            .order_by(ModelPricing.effective_at)
            .limit(1)
        )
        return result.scalars().first()

    @staticmethod
    def transient_version(
        model_key: str,
        effective_at: datetime,
        *,
        input_price_per_million: Decimal,
        output_price_per_million: Decimal,
        cache_read_price_per_million: Decimal | None,
        cache_write_price_per_million: Decimal | None,
        pricing_tiers: Sequence[dict[str, Any]],
        unit: str,
        origin: str,
    ) -> ModelPricing:
        return ModelPricing(
            model_key=model_key,
            effective_at=effective_at,
            input_price_per_million=input_price_per_million,
            output_price_per_million=output_price_per_million,
            cache_read_price_per_million=cache_read_price_per_million,
            cache_write_price_per_million=cache_write_price_per_million,
            pricing_tiers=list(pricing_tiers),
            unit=unit,
            origin=origin,
        )

    def add_version(
        self,
        model_key: str,
        effective_at: datetime,
        *,
        input_price_per_million: Decimal,
        output_price_per_million: Decimal,
        cache_read_price_per_million: Decimal | None,
        cache_write_price_per_million: Decimal | None,
        pricing_tiers: Sequence[dict[str, Any]],
        unit: str,
        origin: str,
        rates: Mapping[str, Any] | None = None,
    ) -> ModelPricing:
        version = ModelPricing(
            model_key=model_key,
            effective_at=effective_at,
            input_price_per_million=input_price_per_million,
            output_price_per_million=output_price_per_million,
            cache_read_price_per_million=cache_read_price_per_million,
            cache_write_price_per_million=cache_write_price_per_million,
            pricing_tiers=list(pricing_tiers),
            unit=unit,
            origin=origin,
            rates=None if rates is None else dict(rates),
        )
        self.db.add(version)
        return version

    async def flush(self) -> None:
        await self.db.flush()

    async def all_keys(self) -> list[tuple[str, int]]:
        result = await self.db.execute(
            select(ModelPricing.model_key, func.count())
            .where(ModelPricing.kind == MODEL_KIND)
            .group_by(ModelPricing.model_key)
            .order_by(ModelPricing.model_key)
        )
        return [(model_key, versions) for model_key, versions in result.all()]

    async def delete_keys(self, model_keys: Sequence[str]) -> int:
        deleted = 0
        for start in range(0, len(model_keys), _KEY_CHUNK):
            chunk = list(model_keys[start : start + _KEY_CHUNK])
            result = cast(
                CursorResult[Any],
                await self.db.execute(
                    delete(ModelPricing).where(ModelPricing.kind == MODEL_KIND, ModelPricing.model_key.in_(chunk))
                ),
            )
            deleted += result.rowcount
        await self.db.flush()
        return deleted
