import uuid
from datetime import datetime
from typing import Any, Never

from sqlalchemy import Select, delete, false, func, or_, select

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    LONGEST_CLOSING,
    VectorStoreReindex,
    VectorStoreReindexStatus,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import stores_without_collection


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
        row = VectorStoreReindex(**values)
        self.db.add(row)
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

    async def active(self, store_id: str) -> VectorStoreReindex | None:
        result = await self.db.execute(
            select(VectorStoreReindex).where(
                VectorStoreReindex.vector_store_id == store_id, VectorStoreReindex.status.in_(ACTIVE_REINDEX)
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
        """The version and collection of each index the store left and that is not removed yet."""
        result = await self.db.execute(
            select(VectorStoreReindex.from_index_version, VectorStoreReindex.from_collection)
            .where(
                VectorStoreReindex.vector_store_id == store_id,
                VectorStoreReindex.status == VectorStoreReindexStatus.COMPLETED,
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
        return await self.update(row, values)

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
