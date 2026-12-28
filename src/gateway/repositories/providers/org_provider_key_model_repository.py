import uuid
from collections.abc import Collection, Sequence

from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.provider_keys import (
    OrgProviderKeyModel,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.schemas.providers import (
    OrgProviderKeyModelCreateRequest,
    OrgProviderKeyModelUpdateRequest,
)


class OfferedModelConflict(Exception):
    """Raised in place of IntegrityError because the service that maps it may not import a database
    library.
    """

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.model = model


class OrgProviderKeyModelRepository(
    BaseRepository[OrgProviderKeyModel, OrgProviderKeyModelCreateRequest, OrgProviderKeyModelUpdateRequest]
):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, OrgProviderKeyModel)

    async def get_in_key(self, model_id: uuid.UUID, org_provider_key_id: uuid.UUID) -> OrgProviderKeyModel | None:
        """Scoping the read keeps a row id from another key indistinguishable from one that does not
        exist.
        """
        result = await self.db.execute(
            select(OrgProviderKeyModel).where(
                col(OrgProviderKeyModel.id) == model_id,
                col(OrgProviderKeyModel.org_provider_key_id) == org_provider_key_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_by_model(self, org_provider_key_id: uuid.UUID, model: str) -> OrgProviderKeyModel | None:
        result = await self.db.execute(
            select(OrgProviderKeyModel).where(
                col(OrgProviderKeyModel.org_provider_key_id) == org_provider_key_id,
                col(OrgProviderKeyModel.model) == model,
            )
        )
        return result.scalar_one_or_none()

    async def list_all_for_key(self, org_provider_key_id: uuid.UUID) -> Sequence[OrgProviderKeyModel]:
        result = await self.db.execute(
            select(OrgProviderKeyModel)
            .where(col(OrgProviderKeyModel.org_provider_key_id) == org_provider_key_id)
            .order_by(col(OrgProviderKeyModel.model))
        )
        return result.scalars().all()

    async def names_for_key(self, org_provider_key_id: uuid.UUID) -> set[str]:
        result = await self.db.execute(
            select(col(OrgProviderKeyModel.model)).where(
                col(OrgProviderKeyModel.org_provider_key_id) == org_provider_key_id
            )
        )
        return set(result.scalars().all())

    async def offered_models_for_keys(
        self, org_provider_key_ids: Collection[uuid.UUID]
    ) -> dict[uuid.UUID, dict[str, bool]]:
        """A key absent from the result offers nothing and is therefore unnarrowed; callers must not
        read it as serves nothing.
        """
        wanted = set(org_provider_key_ids)
        if not wanted:
            return {}
        result = await self.db.execute(
            select(
                col(OrgProviderKeyModel.org_provider_key_id),
                col(OrgProviderKeyModel.model),
                col(OrgProviderKeyModel.enabled),
            )
            .where(col(OrgProviderKeyModel.org_provider_key_id).in_(wanted))
            .order_by(col(OrgProviderKeyModel.model))
        )
        offered: dict[uuid.UUID, dict[str, bool]] = {}
        for key_id, model, enabled in result.all():
            offered.setdefault(key_id, {})[model] = bool(enabled)
        return offered

    async def enabled_models_for_keys(self, org_provider_key_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, list[str]]:
        offered = await self.offered_models_for_keys(org_provider_key_ids)
        return {key_id: [model for model, enabled in models.items() if enabled] for key_id, models in offered.items()}

    async def offer_counts_for_keys(
        self, org_provider_key_ids: Collection[uuid.UUID]
    ) -> dict[uuid.UUID, tuple[int, int]]:
        wanted = set(org_provider_key_ids)
        if not wanted:
            return {}
        served = func.sum(case((col(OrgProviderKeyModel.enabled).is_(True), 1), else_=0))
        result = await self.db.execute(
            select(col(OrgProviderKeyModel.org_provider_key_id), func.count(), served)
            .where(col(OrgProviderKeyModel.org_provider_key_id).in_(wanted))
            .group_by(col(OrgProviderKeyModel.org_provider_key_id))
        )
        return {key_id: (int(offered), int(serving or 0)) for key_id, offered, serving in result.all()}

    async def create_many(self, rows: Sequence[OrgProviderKeyModel]) -> Sequence[OrgProviderKeyModel]:
        """Flushed here because a pre-check races the insert; the constraint decides."""
        if not rows:
            return []
        self.db.add_all(rows)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            raise OfferedModelConflict(rows[0].model) from exc
        return rows

    async def save(self, row: OrgProviderKeyModel) -> OrgProviderKeyModel:
        """Refreshed because onupdate expires updated_at, and reading an expired attribute on an
        async session is a lazy load that cannot run.
        """
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def delete_row(self, row: OrgProviderKeyModel) -> None:
        await self.db.delete(row)
        await self.db.flush()
