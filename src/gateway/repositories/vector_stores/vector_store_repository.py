"""A read on behalf of a key takes its ``StoreAudience``, whose predicate is the one statement of who
inside the workspace reaches which store.
"""

import uuid
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, Select, Subquery, and_, delete, false, func, or_, select, update
from sqlalchemy.exc import IntegrityError

from gateway.core.database import database_refusal
from gateway.core.sql import dialect_name, limit_lock_waits
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorStore, VectorStoreVisibility, collection_name_for
from gateway.repositories.base_repository import BaseRepository

UNIQUE_VIOLATION = frozenset({"23505", "SQLITE_CONSTRAINT_UNIQUE", "SQLITE_CONSTRAINT_PRIMARYKEY"})
FOREIGN_KEY_VIOLATION = frozenset({"23503", "SQLITE_CONSTRAINT_FOREIGNKEY"})
_CREATOR_FK = "fk_vector_stores_created_by"


class CallerGone(Exception):
    """The user or API key a row names was deleted after the request authenticated; raised so the service needs no
    database import."""


@asynccontextmanager
async def naming_the_caller(*constraints: str) -> AsyncIterator[None]:
    """Around a write of a row whose foreign keys these are: says so when the key or user it names is gone. The
    caller holds whatever else the row names.
    """
    try:
        yield
    except IntegrityError as exc:
        code, constraint = database_refusal(exc)
        # SQLite names no constraint.
        if code in FOREIGN_KEY_VIOLATION and constraint in (*constraints, None):
            raise CallerGone from exc
        raise


@dataclass(frozen=True)
class PageCut:
    limit: int
    ascending: bool = False
    after: tuple[datetime, str | uuid.UUID] | None = None
    before: tuple[datetime, str | uuid.UUID] | None = None

    @property
    def reads_forward(self) -> bool:
        return self.before is None or self.after is not None

    @property
    def fetch_ascending(self) -> bool:
        return self.ascending if self.reads_forward else not self.ascending


def ordering(created: Any, key: Any, *, ascending: bool) -> tuple[Any, Any]:
    if ascending:
        return created.asc(), key.asc()
    return created.desc(), key.desc()


def stores_on(connection_id: uuid.UUID | None) -> Select[str]:
    """The ids of the stores on that connection, or on the deployment's database for None."""
    return select(VectorStore.id).where(VectorStore.connection_id.is_not_distinct_from(connection_id))


def past(created: Any, key: Any, cursor: tuple[datetime, str | uuid.UUID], *, ascending: bool) -> ColumnElement[bool]:
    """Two clauses rather than a row-value comparison, which SQLite only partly supports."""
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


def stores_reached(audience: StoreAudience) -> Select[str]:
    return select(VectorStore.id).where(audience.predicate())


def stores_kept(audience: StoreAudience) -> Select[str]:
    """Those ``audience`` reaches, without those being deleted."""
    return stores_reached(audience).where(VectorStore.removing_at.is_(None))


def stores_towards(audience: StoreAudience, model: str, dimension: int | None) -> Subquery:
    """The stores ``audience`` reaches, those being deleted aside, each with whether it already is ``on_model`` with
    that dimension: the model's own for None.
    """
    width = VectorStore.embedding_dimension
    has_it = (
        or_(VectorStore.embedding_dimension_requested.is_(False), width.is_(None))
        if dimension is None
        else width == dimension
    )
    return (
        select(
            VectorStore.id,
            VectorStore.created_at,
            VectorStore.name,
            VectorStore.visibility,
            VectorStore.embedding_model,
            VectorStore.embedding_target,
            width,
            and_(VectorStore.embedding_model == model, has_it).label("on_model"),
        )
        .where(audience.predicate(), VectorStore.removing_at.is_(None))
        .subquery()
    )


def stores_without_collection(connection_id: uuid.UUID) -> Select[str]:
    return select(VectorStore.id).where(
        VectorStore.connection_id == connection_id, VectorStore.collection_created.is_(False)
    )


def _another_name(store: VectorStore) -> str:
    return f"{collection_name_for(store.id, store.index_version)}_{uuid.uuid4().hex[:8]}"


class VectorStoreRepository(BaseRepository[VectorStore, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStore)

    async def limit_lock_waits(self, milliseconds: int) -> None:
        """Of every statement left in this step, whatever it locks."""
        await limit_lock_waits(self.db, milliseconds)

    async def add(self, **values: Any) -> VectorStore:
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
        if not workspace_ids:
            return False
        result = await self.db.execute(
            select(VectorStore.id).where(VectorStore.workspace_id.in_(list(workspace_ids))).limit(1)
        )
        return result.first() is not None

    async def lock_in_workspaces(self, workspace_ids: Collection[uuid.UUID]) -> list[tuple[str, uuid.UUID]]:
        """Lock the stores of these workspaces in one id order and return each id with its workspace; one being
        deleted now is waited for.

        SQLite has no row locks, so there a write that matches no row takes the engine's one write lock first.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        if not workspace_ids:
            return []
        result = await self.db.execute(
            select(VectorStore.id, VectorStore.workspace_id)
            .where(VectorStore.workspace_id.in_(list(workspace_ids)))
            .order_by(VectorStore.id)
            .with_for_update()
        )
        return [(store_id, owner) for store_id, owner in result.all()]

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
        """A store by id, only when ``audience`` reaches it, read fresh."""
        result = await self.db.execute(
            select(VectorStore)
            .where(VectorStore.id == store_id, audience.predicate())
            .execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def reachable_among(self, store_ids: Collection[str], audience: StoreAudience) -> dict[str, bool]:
        """Which of ``store_ids`` name a store ``audience`` reaches, each with whether a delete of it has started."""
        if not store_ids:
            return {}
        result = await self.db.execute(
            select(VectorStore.id, VectorStore.removing_at.is_not(None)).where(
                VectorStore.id.in_(list(store_ids)), audience.predicate()
            )
        )
        return {store_id: bool(removing) for store_id, removing in result.all()}

    async def reachable_locked(self, store_id: str, audience: StoreAudience) -> VectorStore | None:
        """The hold lets one of two forgets find the store gone, and makes a change of visibility and a
        read that depends on it take turns; on SQLite a no-match write takes the one write lock.
        """
        return await self._exclusive(and_(VectorStore.id == store_id, audience.predicate()))

    async def _exclusive(self, condition: ColumnElement[bool]) -> VectorStore | None:
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        result = await self.db.execute(
            select(VectorStore).where(condition).with_for_update().execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def managed(self, store_id: str, workspace_id: uuid.UUID) -> VectorStore | None:
        """A store by id in ``workspace_id``, whatever its visibility: for a manager's path or a re-read."""
        return await self.reachable(store_id, StoreAudience.managing(workspace_id))

    async def managed_locked(self, store_id: str, workspace_id: uuid.UUID) -> VectorStore | None:
        """``managed``, read fresh and held until the transaction ends."""
        return await self.reachable_locked(store_id, StoreAudience.managing(workspace_id))

    async def by_id(self, store_id: str) -> VectorStore | None:
        result = await self.db.execute(
            select(VectorStore).where(VectorStore.id == store_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def by_id_locked(self, store_id: str) -> VectorStore | None:
        """Waits for every worker holding the store (``by_id_held``), so none of them ends a file against an index
        the store is leaving.
        """
        return await self._exclusive(VectorStore.id == store_id)

    async def by_id_held(self, store_id: str) -> VectorStore | None:
        return await self._shared(VectorStore.id == store_id)

    async def reachable_held(self, store_id: str, audience: StoreAudience) -> VectorStore | None:
        return await self._shared(and_(VectorStore.id == store_id, audience.predicate()))

    async def _shared(self, condition: ColumnElement[bool]) -> VectorStore | None:
        """FOR KEY SHARE on PostgreSQL: deleting or locking the store waits for it, updating its other
        columns does not.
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

    async def record_collection(self, store_id: str, collection: str, dimension: int) -> bool:
        """Conditional on no collection being recorded, so of two files that both created it, one
        records it and the other reads the store again, and on the store not having moved off this one.
        """
        result = await self.db.execute(
            update(VectorStore)
            .where(
                VectorStore.id == store_id,
                VectorStore.collection_name == collection,
                VectorStore.collection_created.is_(False),
            )
            .values(collection_created=True, embedding_dimension=dimension)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def pin_embedding_target(self, store_id: str, target: str) -> None:
        await self.db.execute(
            update(VectorStore)
            .where(VectorStore.id == store_id, VectorStore.embedding_target.is_(None))
            .values(embedding_target=target)
            .execution_options(synchronize_session=False)
        )

    async def settle_collection(
        self, store_id: str, *, revision: int | None, region: str
    ) -> tuple[VectorStore | None, str | None]:
        """The store, with the name and region its collection is to be made under: those another file's worker chose,
        unless the connection changed since. Then the store gets a new name, and the one given up is returned too."""
        store = await self.by_id_locked(store_id)
        if store is None or store.collection_created:
            return store, None
        given_up = None
        if revision is not None and store.collection_revision != revision:
            if store.collection_revision is not None:
                given_up = store.collection_name
                store.collection_name = _another_name(store)
            store.collection_revision = revision
            store.collection_region = region
        elif store.collection_region is None:
            store.collection_region = region
        await self.db.flush()
        return store, given_up

    async def abandon_unrecorded(self, connection_id: uuid.UUID) -> list[tuple[VectorStore, str]]:
        """Move every store off a collection a worker may have made but none recorded, before the connection's key
        becomes one that may not reach it. Each store with the name it gave up. On SQLite a no-match write takes the
        one write lock first."""
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStore).where(false()))
        result = await self.db.execute(
            select(VectorStore)
            .where(
                VectorStore.connection_id == connection_id,
                VectorStore.collection_created.is_(False),
                VectorStore.collection_revision.is_not(None),
            )
            .order_by(VectorStore.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        given_up = [(store, store.collection_name) for store in result.scalars()]
        for store, _ in given_up:
            self._move_off(store)
        await self.db.flush()
        return given_up

    async def abandon_collection(self, store_id: str, name: str) -> bool:
        """Move the store off a collection made with a former key, for good. False when the store has recorded it, so
        it is the one in use."""
        store = await self.by_id_locked(store_id)
        if store is None or store.collection_name != name:
            return True
        if store.collection_created:
            return False
        self._move_off(store)
        await self.db.flush()
        return True

    @staticmethod
    def _move_off(store: VectorStore) -> None:
        store.collection_name = _another_name(store)
        store.collection_revision = store.collection_region = None

    async def release_region(self, store_id: str, collection: str, region: str) -> None:
        """The provider refused it, so nothing was made there and another may be chosen. The collection's name says the
        refusal came from the account the store is still on."""
        await self.db.execute(
            update(VectorStore)
            .where(
                VectorStore.id == store_id,
                VectorStore.collection_name == collection,
                VectorStore.collection_region == region,
                VectorStore.collection_created.is_(False),
            )
            .values(collection_region=None)
            .execution_options(synchronize_session=False)
        )

    async def cursor_of(self, store_id: str, audience: StoreAudience) -> tuple[datetime, str] | None:
        result = await self.db.execute(
            select(VectorStore.created_at, VectorStore.id).where(VectorStore.id == store_id, audience.predicate())
        )
        row = result.one_or_none()
        return None if row is None else (row[0], row[1])

    async def page(self, audience: StoreAudience, cut: PageCut) -> Sequence[VectorStore]:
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
        return await self.update(row, values)

    async def count_on_connection(self, connection_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(func.count()).select_from(VectorStore).where(VectorStore.connection_id == connection_id)
        )
        return int(result.scalar_one())

    async def collections_on_connection(self, connection_id: uuid.UUID) -> list[str]:
        """The collections recorded as created, the newest store's first."""
        result = await self.db.execute(
            select(VectorStore.collection_name)
            .where(VectorStore.connection_id == connection_id, VectorStore.collection_created.is_(True))
            .order_by(VectorStore.created_at.desc(), VectorStore.id)
        )
        return list(result.scalars())

    async def collections_on_operator_database(self, identity: str, *, limit: int) -> list[str]:
        """The oldest first: those made before a key was changed tell more than those made after."""
        result = await self.db.execute(
            select(VectorStore.collection_name)
            .where(
                VectorStore.connection_id.is_(None),
                VectorStore.operator_database == identity,
                VectorStore.collection_created.is_(True),
            )
            .order_by(VectorStore.created_at, VectorStore.id)
            .limit(limit)
        )
        return list(result.scalars())

    async def rename_operator_database(self, old: str, new: str) -> int:
        named = VectorStore.connection_id.is_(None) & (VectorStore.operator_database == old)
        # In id order, as every write to many stores locks them.
        locked = select(VectorStore.id).where(named).order_by(VectorStore.id).with_for_update()
        result = await self.db.execute(
            update(VectorStore).where(VectorStore.id.in_(locked)).values(operator_database=new)
        )
        return int(getattr(result, "rowcount", 0) or 0)

    async def remove(self, row: VectorStore) -> None:
        """Files, chunk ids and jobs go with it (ON DELETE CASCADE)."""
        await self.delete(row)
