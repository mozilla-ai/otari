import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, or_, select, update

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import ForgottenVectorStore, VectorStoreVisibility
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import PageCut, ordering, past


class ForgottenVectorStoreRepository(BaseRepository[ForgottenVectorStore, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, ForgottenVectorStore)

    async def add(self, **values: Any) -> ForgottenVectorStore:
        row = ForgottenVectorStore(**values)
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def collections_named(self, store_id: str) -> set[str]:
        """The collections of the store that a removal given up may have left behind."""
        result = await self.db.execute(
            select(ForgottenVectorStore.collection_names).where(
                ForgottenVectorStore.vector_store_id == store_id, ForgottenVectorStore.file_id.is_(None)
            )
        )
        return {name for names in result.scalars() for name in names}

    async def clear_creators(self, user_ids: Collection[str]) -> None:
        """Stage clearing these users as the creators of the stores whose records these are."""
        await self.db.execute(
            update(ForgottenVectorStore)
            .where(ForgottenVectorStore.created_by.in_(list(user_ids)))
            .values(created_by=None)
            .execution_options(synchronize_session=False)
        )

    async def names_creator(self, user_ids: Collection[str]) -> bool:
        """Whether a record names one of these users as the store's creator."""
        named = ForgottenVectorStore.created_by.in_(list(user_ids))
        return (await self.db.execute(select(ForgottenVectorStore.id).where(named).limit(1))).first() is not None

    async def cursor_of(
        self, record_id: uuid.UUID, workspace_id: uuid.UUID | None, *, member: str | None = None
    ) -> tuple[datetime, uuid.UUID] | None:
        query = select(ForgottenVectorStore.forgotten_at, ForgottenVectorStore.id).where(
            ForgottenVectorStore.id == record_id, *_in_scope(workspace_id, member)
        )
        row = (await self.db.execute(query)).one_or_none()
        return None if row is None else (row[0], row[1])

    async def page(
        self, workspace_id: uuid.UUID | None, cut: PageCut, *, member: str | None = None
    ) -> Sequence[ForgottenVectorStore]:
        """``member`` is a workspace member who does not manage it: the records of shared stores and of the
        private stores that member created.
        """
        query = select(ForgottenVectorStore).where(*_in_scope(workspace_id, member))
        columns = (ForgottenVectorStore.forgotten_at, ForgottenVectorStore.id)
        if cut.after is not None:
            query = query.where(past(*columns, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(*columns, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(*columns, ascending=cut.fetch_ascending))
        result = await self.db.execute(query.limit(cut.limit + 1))
        return result.scalars().all()


def _in_scope(workspace_id: uuid.UUID | None, member: str | None) -> list[ColumnElement[bool]]:
    """The conditions that keep a read to one workspace's records and, for ``member``, to the ones it may see."""
    conditions: list[ColumnElement[bool]] = []
    if workspace_id is not None:
        conditions.append(ForgottenVectorStore.workspace_id == workspace_id)
    if member is not None:
        conditions.append(
            or_(
                ForgottenVectorStore.visibility == VectorStoreVisibility.WORKSPACE.value,
                ForgottenVectorStore.created_by == member,
            )
        )
    return conditions
