import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from decimal import Decimal
from functools import partial
from typing import Any, Never

from sqlalchemy import Select, delete, false, func, literal, or_, select, update

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.money import UsdCost
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    LONGEST_CLOSING,
    VectorStoreReindex,
    VectorStoreReindexStatus,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import (
    PageCut,
    naming_the_caller,
    ordering,
    past,
    stores_without_collection,
)

_naming_the_caller = partial(naming_the_caller, "fk_vector_store_reindexes_api_key", "fk_vector_store_reindexes_user")


def open_reindexes() -> Select[str]:
    """The runs whose files are being brought over. A completed one can have some that ended late."""
    return select(VectorStoreReindex.id).where(
        VectorStoreReindex.status.in_((VectorStoreReindexStatus.IN_PROGRESS, VectorStoreReindexStatus.COMPLETED))
    )


def claimable_reindexes(now: datetime) -> Select[str]:
    """The runs whose files a worker may take."""
    return open_reindexes().where(
        or_(VectorStoreReindex.wait_until.is_(None), VectorStoreReindex.wait_until <= now),
    )


def stores_closing(now: datetime) -> Select[str]:
    """The stores whose uploads wait while a run finishes their last files, never past ``LONGEST_CLOSING`` even with no
    worker left to say so.
    """
    return select(VectorStoreReindex.vector_store_id).where(
        VectorStoreReindex.status == VectorStoreReindexStatus.IN_PROGRESS,
        VectorStoreReindex.closing_since > now - LONGEST_CLOSING,
    )


class VectorStoreReindexRepository(BaseRepository[VectorStoreReindex, Never, Never]):
    """A run is locked after its store and before any file or job."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreReindex)

    async def add(self, **values: Any) -> VectorStoreReindex:
        """The caller locks the store."""
        if dialect_name(self.db) == "postgresql":
            # One clock for all instances, read after the lock, so the runs of a store are in the order they began.
            values["created_at"] = func.clock_timestamp()
        row = VectorStoreReindex(**values)
        self.db.add(row)
        async with _naming_the_caller():
            await self.db.flush()
        await self.db.refresh(row)
        return row

    async def by_id(self, reindex_id: str) -> VectorStoreReindex | None:
        result = await self.db.execute(
            select(VectorStoreReindex)
            .where(VectorStoreReindex.id == reindex_id)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def locked(self, reindex_id: str) -> VectorStoreReindex | None:
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreReindex).where(false()))
        result = await self.db.execute(
            select(VectorStoreReindex)
            .where(VectorStoreReindex.id == reindex_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def cursor_of(self, store_id: str, reindex_id: str) -> tuple[datetime, str] | None:
        result = await self.db.execute(
            select(VectorStoreReindex.created_at, VectorStoreReindex.id).where(
                VectorStoreReindex.vector_store_id == store_id, VectorStoreReindex.id == reindex_id
            )
        )
        row = result.one_or_none()
        return None if row is None else (row[0], row[1])

    async def page(self, store_id: str, cut: PageCut) -> Sequence[VectorStoreReindex]:
        created, key = VectorStoreReindex.created_at, VectorStoreReindex.id
        query = select(VectorStoreReindex).where(VectorStoreReindex.vector_store_id == store_id)
        if cut.after is not None:
            query = query.where(past(created, key, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(created, key, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(created, key, ascending=cut.fetch_ascending))
        return (await self.db.execute(query.limit(cut.limit + 1))).scalars().all()

    async def latest_of(self, store_ids: Collection[str]) -> dict[str, tuple[str, str]]:
        """The id and status of each store's last run, by store; no entry for a store that had none."""
        if not store_ids:
            return {}
        latest_first = (
            VectorStoreReindex.status.in_(ACTIVE_REINDEX).desc(),
            VectorStoreReindex.created_at.desc(),
            VectorStoreReindex.id.desc(),
        )
        runs = (
            select(
                VectorStoreReindex.vector_store_id,
                VectorStoreReindex.id,
                VectorStoreReindex.status,
                func.row_number()
                .over(partition_by=VectorStoreReindex.vector_store_id, order_by=latest_first)
                .label("place"),
            )
            .where(VectorStoreReindex.vector_store_id.in_(list(store_ids)))
            .subquery()
        )
        result = await self.db.execute(
            select(runs.c.vector_store_id, runs.c.id, runs.c.status).where(runs.c.place == 1)
        )
        return {store_id: (reindex_id, status) for store_id, reindex_id, status in result.all()}

    async def active(self, store_id: str) -> VectorStoreReindex | None:
        result = await self.db.execute(
            select(VectorStoreReindex).where(
                VectorStoreReindex.vector_store_id == store_id, VectorStoreReindex.status.in_(ACTIVE_REINDEX)
            )
        )
        return result.scalar_one_or_none()

    async def undone_by(self, run: VectorStoreReindex) -> VectorStoreReindex | None:
        """The run that took the store back from this one: at most one does, since the old index is then in use."""
        result = await self.db.execute(
            select(VectorStoreReindex).where(
                VectorStoreReindex.vector_store_id == run.vector_store_id,
                VectorStoreReindex.rolls_back == run.id,
                VectorStoreReindex.status == VectorStoreReindexStatus.COMPLETED,
            )
        )
        return result.scalar_one_or_none()

    async def highest_version(self, store_id: str) -> int:
        """The highest index version a run of the store ever took, 0 for none."""
        result = await self.db.execute(
            select(func.coalesce(func.max(VectorStoreReindex.to_index_version), 0)).where(
                VectorStoreReindex.vector_store_id == store_id
            )
        )
        return int(result.scalar_one())

    async def collections(self, store_id: str) -> dict[int, str]:
        """The collection of every index the store's runs left or built, by version."""
        result = await self.db.execute(
            select(
                VectorStoreReindex.from_index_version,
                VectorStoreReindex.from_collection,
                VectorStoreReindex.to_index_version,
                VectorStoreReindex.to_collection,
            )
            .where(VectorStoreReindex.vector_store_id == store_id)
            .order_by(VectorStoreReindex.to_index_version)
        )
        names: dict[int, str] = {}
        for left, left_name, built, built_name in result.all():
            names[left] = left_name
            names[built] = built_name
        return names

    async def kept_indexes(self, store_id: str) -> list[tuple[int, str]]:
        """The version and collection of each index the store left, did not go back to, and still has."""
        result = await self.db.execute(
            select(VectorStoreReindex.from_index_version, VectorStoreReindex.from_collection)
            .where(
                VectorStoreReindex.vector_store_id == store_id,
                VectorStoreReindex.status == VectorStoreReindexStatus.COMPLETED,
                VectorStoreReindex.old_index_kept_until.is_not(None),
                VectorStoreReindex.old_index_removed_at.is_(None),
            )
            .order_by(VectorStoreReindex.from_index_version)
        )
        return [(version, collection) for version, collection in result.all()]

    async def collections_on_connection(self, connection_id: uuid.UUID) -> list[str]:
        """What active runs made, or may have, for stores that have no collection recorded: all that ties those to the
        account.
        """
        result = await self.db.execute(
            select(VectorStoreReindex.to_collection)
            .where(
                VectorStoreReindex.vector_store_id.in_(stores_without_collection(connection_id)),
                VectorStoreReindex.to_collection_attempted.is_(True),
                VectorStoreReindex.status.in_(ACTIVE_REINDEX),
            )
            .order_by(VectorStoreReindex.created_at.desc(), VectorStoreReindex.id)
        )
        return list(result.scalars())

    async def change(self, row: VectorStoreReindex, values: dict[str, Any]) -> VectorStoreReindex:
        async with _naming_the_caller():
            return await self.update(row, values)

    async def add_cost(self, reindex_id: str, cost: Decimal) -> None:
        """Added in the database, since several workers bill one run at a time."""
        await self.db.execute(
            update(VectorStoreReindex)
            .where(VectorStoreReindex.id == reindex_id)
            .values(cost=func.coalesce(VectorStoreReindex.cost, 0) + literal(cost, UsdCost()))
            .execution_options(synchronize_session=False)
        )

    async def any_moving(self) -> bool:
        """Whether a run is queued or in progress: one paused waits for a person, and a completed one for a date."""
        result = await self.db.execute(
            select(VectorStoreReindex.id)
            .where(
                VectorStoreReindex.status.in_((VectorStoreReindexStatus.QUEUED, VectorStoreReindexStatus.IN_PROGRESS))
            )
            .limit(1)
        )
        return result.scalar_one_or_none() is not None
