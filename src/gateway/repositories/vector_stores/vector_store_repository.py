"""Data access for vector stores.

Every read takes the workspace, so a store is never reached across tenants. A
read on behalf of a key also takes its ``StoreAudience``, whose predicate is the
one statement of who inside the workspace reaches which store.
"""

import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, and_, delete, false, func, or_, select, update
from sqlalchemy.exc import IntegrityError

from gateway.core.database import database_refusal
from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStore, VectorStoreVisibility
from gateway.repositories.base_repository import BaseRepository

UNIQUE_VIOLATION = frozenset({"23505", "SQLITE_CONSTRAINT_UNIQUE", "SQLITE_CONSTRAINT_PRIMARYKEY"})
FOREIGN_KEY_VIOLATION = frozenset({"23503", "SQLITE_CONSTRAINT_FOREIGNKEY"})
_CREATOR_FK = "fk_vector_stores_created_by"


class CallerGone(Exception):
    """The user or API key a row names was deleted after the request authenticated; raised so the service needs no
    database import."""


@dataclass(frozen=True)
class PageCut:
    """Where a page starts and which way it runs.

    ``after`` is the ``(created_at, id)`` of the row the page starts strictly past,
    in the listing's own order. ``before`` is the row it ends strictly before; a
    page read that way is fetched backwards and handed back in the listing's order.
    """

    limit: int
    ascending: bool = False
    after: tuple[datetime, str | uuid.UUID] | None = None
    before: tuple[datetime, str | uuid.UUID] | None = None

    @property
    def reads_forward(self) -> bool:
        """Whether rows are fetched in the listing's own order (else backwards from ``before``)."""
        return self.before is None or self.after is not None

    @property
    def fetch_ascending(self) -> bool:
        return self.ascending if self.reads_forward else not self.ascending


def ordering(created: Any, key: Any, *, ascending: bool) -> tuple[Any, Any]:
    """The sort a page is cut along."""
    if ascending:
        return created.asc(), key.asc()
    return created.desc(), key.desc()


def past(created: Any, key: Any, cursor: tuple[datetime, str | uuid.UUID], *, ascending: bool) -> ColumnElement[bool]:
    """Everything strictly past ``cursor`` in the given order, as two clauses SQLite also reads."""
    at, value = cursor
    if ascending:
        return or_(created > at, and_(created == at, key > value))
    return or_(created < at, and_(created == at, key < value))


@dataclass(frozen=True)
class StoreAudience:
    """Who a read is for: the stores of ``workspace_id`` it reaches.

    A key reaches every store shared with its workspace and the private stores
    its own user created; a key with no user (``user_id`` None) reaches the
    shared ones alone. A workspace manager's audience (``sees_private``) reaches
    every store, and is only ever used for bookkeeping and deletion, never to
    read a store's files.
    """

    workspace_id: uuid.UUID
    user_id: str | None
    sees_private: bool = False

    @classmethod
    def managing(cls, workspace_id: uuid.UUID) -> "StoreAudience":
        """Every store of the workspace, whatever its visibility."""
        return cls(workspace_id=workspace_id, user_id=None, sees_private=True)

    def predicate(self) -> ColumnElement[bool]:
        """The stores this audience reaches, as one SQL condition."""
        in_workspace = VectorStore.workspace_id == self.workspace_id
        if self.sees_private:
            return in_workspace
        reached: ColumnElement[bool] = VectorStore.visibility == VectorStoreVisibility.WORKSPACE.value
        if self.user_id is not None:
            reached = or_(reached, VectorStore.created_by == self.user_id)
        return and_(in_workspace, reached)


class VectorStoreRepository(BaseRepository[VectorStore, Never, Never]):
    """Repository for ``vector_stores`` rows."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStore)

    async def add(self, **values: Any) -> VectorStore:
        """Stage a new store and read it back with its generated values.

        Raises:
            CallerGone: the creator was deleted meanwhile.
        """
        row = VectorStore(**values)
        self.db.add(row)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            code, constraint = database_refusal(exc)
            # SQLite names no constraint. A workspace cannot go before its keys, so without it the caller is gone too.
            if code in FOREIGN_KEY_VIOLATION and constraint in (_CREATOR_FK, None):
                raise CallerGone from exc
            raise
        await self.db.refresh(row)
        return row

    async def any_in_workspaces(self, workspace_ids: Collection[uuid.UUID]) -> bool:
        """Whether any of these workspaces still holds a vector store, which keeps it from being deleted."""
        if not workspace_ids:
            return False
        result = await self.db.execute(
            select(VectorStore.id).where(VectorStore.workspace_id.in_(list(workspace_ids))).limit(1)
        )
        return result.first() is not None

    async def hold_for_creators(self, user_ids: Collection[str], store_ids: Collection[str]) -> list[str]:
        """Lock the stores these users created, and ``store_ids``, in id order, and return the ids of all of them.

        FOR UPDATE, which waits for the ingestion worker's hold (``by_id_held``):
        the worker may go on to change the store, which a weaker lock would let
        this take from under it. SQLite has no row locks, so there a write that
        matches no row takes the engine's one write lock first.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        result = await self.db.execute(
            select(VectorStore.id)
            .where(or_(VectorStore.created_by.in_(list(user_ids)), VectorStore.id.in_(list(store_ids))))
            .order_by(VectorStore.id)
            .with_for_update()
        )
        return list(result.scalars())

    async def clear_creators(self, store_ids: Collection[str], user_ids: Collection[str]) -> None:
        """Stage clearing these users as the creators of those of ``store_ids`` they created."""
        await self.db.execute(
            update(VectorStore)
            .where(VectorStore.id.in_(list(store_ids)), VectorStore.created_by.in_(list(user_ids)))
            .values(created_by=None)
            .execution_options(synchronize_session=False)
        )

    async def names_creator(self, user_ids: Collection[str]) -> bool:
        """Whether one of these users is the creator of a store."""
        found = await self.db.execute(select(VectorStore.id).where(VectorStore.created_by.in_(list(user_ids))).limit(1))
        return found.first() is not None

    async def reachable(self, store_id: str, audience: StoreAudience) -> VectorStore | None:
        """A store by id, only when ``audience`` reaches it."""
        result = await self.db.execute(select(VectorStore).where(VectorStore.id == store_id, audience.predicate()))
        return result.scalar_one_or_none()

    async def reachable_locked(self, store_id: str, audience: StoreAudience) -> VectorStore | None:
        """A store by id read fresh, only when ``audience`` reaches it, and a hold until the transaction ends.

        The hold is what lets one of two forgets find the store gone, and what
        makes a change of visibility and a read that depends on it take turns.
        On PostgreSQL it is the row's own lock. SQLite has no row locks, so a
        write that matches no row takes the engine's one write lock first.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        result = await self.db.execute(
            select(VectorStore)
            .where(VectorStore.id == store_id, audience.predicate())
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def managed(self, store_id: str, workspace_id: uuid.UUID) -> VectorStore | None:
        """A store by id in ``workspace_id``, whatever its visibility: for a manager's path or a re-read."""
        return await self.reachable(store_id, StoreAudience.managing(workspace_id))

    async def managed_locked(self, store_id: str, workspace_id: uuid.UUID) -> VectorStore | None:
        """``managed``, read fresh and held until the transaction ends."""
        return await self.reachable_locked(store_id, StoreAudience.managing(workspace_id))

    async def by_id(self, store_id: str) -> VectorStore | None:
        """A store by id alone, for work that runs outside any caller, such as ingestion. Read fresh."""
        result = await self.db.execute(
            select(VectorStore).where(VectorStore.id == store_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def by_id_held(self, store_id: str) -> VectorStore | None:
        """A store by id alone, read fresh, which cannot be deleted until the transaction ends."""
        return await self._shared(VectorStore.id == store_id)

    async def reachable_held(self, store_id: str, audience: StoreAudience) -> VectorStore | None:
        """``reachable``, read fresh and held as ``by_id_held`` holds it.

        A change of visibility locks the store whole, so it waits for this and
        this for it; another holder of this kind, such as the ingestion worker,
        does neither.
        """
        return await self._shared(and_(VectorStore.id == store_id, audience.predicate()))

    async def _shared(self, condition: ColumnElement[bool]) -> VectorStore | None:
        """FOR KEY SHARE on PostgreSQL: a delete of the store waits for it, an update of the store's other columns
        does not. SQLite has no row locks and drops the clause, so there a write that matches no row takes the
        engine's one write lock first.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        result = await self.db.execute(
            select(VectorStore)
            .where(condition)
            .with_for_update(read=True, key_share=True)
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def record_collection(self, store_id: str, dimension: int) -> bool:
        """Stage that the store's collection now exists with ``dimension``. False when it was recorded already.

        Conditional on no collection being recorded, so of two files that both
        created it, one records it and the other reads the store again.
        """
        result = await self.db.execute(
            update(VectorStore)
            .where(VectorStore.id == store_id, VectorStore.collection_created.is_(False))
            .values(collection_created=True, embedding_dimension=dimension)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def pin_embedding_target(self, store_id: str, target: str) -> None:
        """Stage the store's embedding target, unless one is pinned already: of two files, the first pins it."""
        await self.db.execute(
            update(VectorStore)
            .where(VectorStore.id == store_id, VectorStore.embedding_target.is_(None))
            .values(embedding_target=target)
            .execution_options(synchronize_session=False)
        )

    async def cursor_of(self, store_id: str, audience: StoreAudience) -> tuple[datetime, str] | None:
        """The ``(created_at, id)`` a page cursor names, or None when it names no store ``audience`` reaches."""
        result = await self.db.execute(
            select(VectorStore.created_at, VectorStore.id).where(VectorStore.id == store_id, audience.predicate())
        )
        row = result.one_or_none()
        return None if row is None else (row[0], row[1])

    async def page(self, audience: StoreAudience, cut: PageCut) -> Sequence[VectorStore]:
        """One page of the stores ``audience`` reaches, ``limit + 1`` at most, so the caller can tell if more follow.

        Read along ``ix_vector_stores_workspace_created``: the visibility test
        filters the rows of the workspace the index walks in order.
        """
        query = select(VectorStore).where(audience.predicate())
        forward = cut.fetch_ascending
        if cut.after is not None:
            query = query.where(past(VectorStore.created_at, VectorStore.id, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(VectorStore.created_at, VectorStore.id, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(VectorStore.created_at, VectorStore.id, ascending=forward))
        result = await self.db.execute(query.limit(cut.limit + 1))
        return result.scalars().all()

    async def change(self, row: VectorStore, values: dict[str, Any]) -> VectorStore:
        """Stage new values on the store and read it back."""
        return await self.update(row, values)

    async def count_on_connection(self, connection_id: uuid.UUID) -> int:
        """How many stores keep their chunks in the database this connection names."""
        result = await self.db.execute(
            select(func.count()).select_from(VectorStore).where(VectorStore.connection_id == connection_id)
        )
        return int(result.scalar_one())

    async def rename_operator_database(self, old: str, new: str) -> int:
        """Record every store on the operator's database as ``old`` by ``new`` instead, and return how many moved."""
        named = VectorStore.connection_id.is_(None) & (VectorStore.operator_database == old)
        # In id order, as every write to many stores locks them.
        locked = select(VectorStore.id).where(named).order_by(VectorStore.id).with_for_update()
        result = await self.db.execute(
            update(VectorStore).where(VectorStore.id.in_(locked)).values(operator_database=new)
        )
        return int(getattr(result, "rowcount", 0) or 0)

    async def remove(self, row: VectorStore) -> None:
        """Stage the store's deletion; its files, chunk ids and jobs go with it (ON DELETE CASCADE)."""
        await self.delete(row)
