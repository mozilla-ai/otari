import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Any, cast

from pydantic import BaseModel
from sqlalchemy import CursorResult, and_, delete, event, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import ORMExecuteState, Session
from sqlmodel import col

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.pricing import MODEL_KIND, ModelPricing, OrganizationModelPricing, PricingKind
from gateway.repositories.base_repository import BaseRepository

# A key list long enough to exceed SQLite's default bind-parameter limit is a realistic page of one
# provider's models.
_KEY_CHUNK = 500

# Counts every session's writes to either price table so a process cache of rates can tell its copy
# may be stale.
_PRICE_MODELS = (ModelPricing, OrganizationModelPricing)
_PRICE_TABLES = frozenset({ModelPricing.__table__, OrganizationModelPricing.__table__})
_PRICES_WRITTEN = "gateway.prices_written"
_price_writes = 0


def price_write_generation() -> int:
    return _price_writes


def pending_price_writes(db: AsyncSession) -> bool:
    return bool(db.info.get(_PRICES_WRITTEN, False)) or _holds_price_change(db.sync_session)


def _holds_price_change(session: Session) -> bool:
    return any(isinstance(row, _PRICE_MODELS) for row in (*session.new, *session.dirty, *session.deleted))


def _count_price_write(session: Session) -> None:
    global _price_writes
    session.info[_PRICES_WRITTEN] = True
    _price_writes += 1


@event.listens_for(Session, "after_flush")
def _count_flushed_price_write(session: Session, _flush_context: object) -> None:
    if _holds_price_change(session):
        _count_price_write(session)


@event.listens_for(Session, "do_orm_execute")
def _count_price_statement(state: ORMExecuteState) -> None:
    if not state.is_select and getattr(state.statement, "table", None) in _PRICE_TABLES:
        _count_price_write(state.session)


@event.listens_for(Session, "after_commit")
@event.listens_for(Session, "after_rollback")
def _count_price_transaction_end(session: Session) -> None:
    global _price_writes
    if session.info.pop(_PRICES_WRITTEN, False):
        _price_writes += 1


class OrganizationModelPricingRepository(BaseRepository[OrganizationModelPricing, BaseModel, BaseModel]):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, OrganizationModelPricing)

    async def applicable_rows(
        self,
        organization_id: uuid.UUID,
        model_keys: Collection[str],
        as_of: datetime,
        *,
        lock: bool = False,
    ) -> dict[str, OrganizationModelPricing]:
        """effective_from is inclusive, effective_to exclusive, and the newest applicable period
        wins. lock holds the rows and overwrites what the session already holds, for a caller about
        to change them.
        """
        keys = sorted(set(model_keys))
        applicable: dict[str, OrganizationModelPricing] = {}
        for start in range(0, len(keys), _KEY_CHUNK):
            chunk = keys[start : start + _KEY_CHUNK]
            statement = (
                select(OrganizationModelPricing)
                .where(
                    col(OrganizationModelPricing.organization_id) == organization_id,
                    col(OrganizationModelPricing.kind) == MODEL_KIND,
                    col(OrganizationModelPricing.model_key).in_(chunk),
                    col(OrganizationModelPricing.effective_from) <= as_of,
                    # effective_to is exclusive, so a period ending exactly at as_of no longer
                    # applies.
                    or_(
                        col(OrganizationModelPricing.effective_to).is_(None),
                        col(OrganizationModelPricing.effective_to) > as_of,
                    ),
                )
                .order_by(
                    col(OrganizationModelPricing.model_key),
                    col(OrganizationModelPricing.effective_from),
                )
            )
            if lock:
                statement = statement.with_for_update().execution_options(populate_existing=True)
            result = await self.db.execute(statement)
            for row in result.scalars():
                # Ordered oldest-first, so the last applicable period seen for a key is the newest.
                applicable[row.model_key] = row
        return applicable

    async def deployment_rows(self, model_keys: Collection[str], as_of: datetime) -> dict[str, ModelPricing]:
        keys = sorted(set(model_keys))
        current: dict[str, ModelPricing] = {}
        for start in range(0, len(keys), _KEY_CHUNK):
            chunk = keys[start : start + _KEY_CHUNK]
            # One row per key chosen in SQL, because model_pricing is a version series that grows
            # with history.
            newest = (
                select(
                    col(ModelPricing.model_key).label("model_key"),
                    func.max(col(ModelPricing.effective_at)).label("effective_at"),
                )
                .where(
                    col(ModelPricing.kind) == MODEL_KIND,
                    col(ModelPricing.model_key).in_(chunk),
                    col(ModelPricing.effective_at) <= as_of,
                )
                .group_by(col(ModelPricing.model_key))
                .subquery()
            )
            result = await self.db.execute(
                select(ModelPricing).join(
                    newest,
                    and_(
                        col(ModelPricing.kind) == MODEL_KIND,
                        col(ModelPricing.model_key) == newest.c.model_key,
                        col(ModelPricing.effective_at) == newest.c.effective_at,
                    ),
                )
            )
            for row in result.scalars():
                current[row.model_key] = row
        return current

    def add_all(self, rows: Sequence[OrganizationModelPricing]) -> None:
        if rows:
            self.db.add_all(rows)

    async def page_for_organization(
        self,
        organization_id: uuid.UUID,
        *,
        model_key: str | None = None,
        kind: PricingKind | None = None,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[list[OrganizationModelPricing], int]:
        where = [col(OrganizationModelPricing.organization_id) == organization_id]
        if model_key is not None:
            where.append(col(OrganizationModelPricing.model_key) == model_key)
        if kind is not None:
            where.append(col(OrganizationModelPricing.kind) == kind)
        total = (
            await self.db.execute(select(func.count()).select_from(OrganizationModelPricing).where(*where))
        ).scalar_one()
        rows = (
            (
                await self.db.execute(
                    select(OrganizationModelPricing)
                    .where(*where)
                    .order_by(
                        col(OrganizationModelPricing.model_key),
                        col(OrganizationModelPricing.kind),
                        col(OrganizationModelPricing.effective_from).desc(),
                    )
                    .offset(skip)
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        return list(rows), int(total)

    async def ids_for_keys(self, model_keys: Sequence[str]) -> list[tuple[uuid.UUID, uuid.UUID, str]]:
        found: list[tuple[uuid.UUID, uuid.UUID, str]] = []
        for start in range(0, len(model_keys), _KEY_CHUNK):
            chunk = list(model_keys[start : start + _KEY_CHUNK])
            result = await self.db.execute(
                select(
                    OrganizationModelPricing.id,
                    OrganizationModelPricing.organization_id,
                    OrganizationModelPricing.model_key,
                ).where(OrganizationModelPricing.kind == MODEL_KIND, OrganizationModelPricing.model_key.in_(chunk))
            )
            found.extend((row_id, organization_id, key) for row_id, organization_id, key in result.all())
        return found

    async def delete_ids(self, override_ids: Sequence[uuid.UUID]) -> int:
        deleted = 0
        for start in range(0, len(override_ids), _KEY_CHUNK):
            chunk = list(override_ids[start : start + _KEY_CHUNK])
            result = cast(
                CursorResult[Any],
                await self.db.execute(delete(OrganizationModelPricing).where(OrganizationModelPricing.id.in_(chunk))),
            )
            deleted += result.rowcount
        await self.db.flush()
        return deleted

    async def flush(self) -> None:
        await self.db.flush()
