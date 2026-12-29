import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from functools import partial
from typing import Any, Never

from sqlalchemy import ColumnElement, Select, Subquery, and_, case, delete, false, func, literal, or_, select, update
from sqlalchemy.orm import aliased

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.money import UsdCost
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    LONGEST_CLOSING,
    VectorStoreReindex,
    VectorStoreReindexStatus,
    VectorStoreVisibility,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.vector_stores.vector_store_repository import (
    PageCut,
    StoreAudience,
    naming_the_caller,
    ordering,
    past,
    stores_kept,
    stores_reached,
    stores_towards,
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


def runs_among(reindex_ids: Collection[str]) -> Subquery:
    return (
        select(VectorStoreReindex.id, VectorStoreReindex.vector_store_id, VectorStoreReindex.to_index_version)
        .where(VectorStoreReindex.id.in_(list(reindex_ids)))
        .subquery()
    )


def active_among(reindex_ids: Collection[str]) -> Subquery:
    run = VectorStoreReindex
    return (
        select(run.id, run.vector_store_id, run.to_index_version)
        .where(run.id.in_(list(reindex_ids)), run.status.in_(ACTIVE_REINDEX))
        .subquery()
    )


def _known_target() -> ColumnElement[str | None]:
    """The provider:model a run embeds with, None where only its name says so: the rule of ``model_of``."""
    undone = aliased(VectorStoreReindex)
    return func.coalesce(
        VectorStoreReindex.to_embedding_target,
        select(undone.from_embedding_target)
        .where(undone.id == VectorStoreReindex.rolls_back)
        .correlate(VectorStoreReindex)
        .scalar_subquery(),
    )


def paused_runs(audience: StoreAudience) -> Subquery:
    """Those of every store ``audience`` reaches that is not being deleted. ``model`` is what the run embeds with: a
    name may reach another model by now, so it only counts where nothing says what it reached.
    """
    run = VectorStoreReindex
    return (
        select(
            run.id,
            run.vector_store_id,
            run.to_index_version,
            func.coalesce(_known_target(), run.to_embedding_model).label("model"),
            run.to_embedding_target.is_not(None).label("prepared"),
            run.pauses,
        )
        .where(run.status == VectorStoreReindexStatus.PAUSED, run.vector_store_id.in_(stores_kept(audience)))
        .subquery()
    )


@dataclass(frozen=True)
class PausedRun:
    id: str
    store_id: str
    model: str
    prepared: bool


class StoreMove(StrEnum):
    """Where a store stands before a move of the whole workspace to one model."""

    TO_MOVE = "to_move"
    MOVING = "moving"
    MOVING_ELSEWHERE = "moving_elsewhere"
    ON_MODEL = "on_model"


@dataclass(frozen=True)
class WorkspaceMove:
    """Every store ``audience`` reaches, taken to one model. Stores being deleted have no part in it."""

    audience: StoreAudience
    model: str
    dimension: int | None

    def standings(self) -> Subquery:
        """Each store with its ``StoreMove``, by the rule ``already_moving`` applies to one store. One that is on
        the model but moving off it is ``MOVING_ELSEWHERE``: it will not be on it for long.
        """
        run = VectorStoreReindex
        requested = case((run.to_dimension_requested.is_(True), run.to_embedding_dimension), else_=None)
        here = and_(run.to_embedding_model == self.model, requested.is_not_distinct_from(self.dimension))
        runs = (
            select(run.vector_store_id, run.id, run.status, _known_target().label("target"), here.label("here"))
            .where(run.status.in_(ACTIVE_REINDEX))
            .subquery()
        )
        stores = stores_towards(self.audience, self.model, self.dimension)
        standing = case(
            (runs.c.here.is_(True), StoreMove.MOVING),
            (runs.c.id.is_not(None), StoreMove.MOVING_ELSEWHERE),
            (stores.c.on_model, StoreMove.ON_MODEL),
            else_=StoreMove.TO_MOVE,
        )
        return (
            select(
                stores,
                runs.c.id.label("reindex_id"),
                runs.c.status.label("reindex_status"),
                runs.c.target.label("reindex_target"),
                standing.label("standing"),
            )
            .select_from(stores.outerjoin(runs, runs.c.vector_store_id == stores.c.id))
            .subquery()
        )

    def to_move(self) -> Select[str]:
        stores = self.standings()
        return select(stores.c.id).where(stores.c.standing == StoreMove.TO_MOVE)


@dataclass(frozen=True)
class SearchedModel:
    """What a search of some store embeds its query with today."""

    visibility: VectorStoreVisibility
    model: str
    target: str | None
    """The provider:model it resolved to, None before the store's first file."""
    becomes: str | None
    """The provider:model its active run embeds with, None where only the name says so."""


@dataclass(frozen=True)
class StandingStore:
    store_id: str
    name: str | None
    embedding_model: str
    embedding_dimension: int | None
    standing: StoreMove
    reindex: tuple[str, str] | None
    """The id and status of its active run."""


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

    async def cursor_reached(self, reindex_id: str, audience: StoreAudience) -> tuple[datetime, str] | None:
        result = await self.db.execute(
            select(VectorStoreReindex.created_at, VectorStoreReindex.id).where(
                VectorStoreReindex.id == reindex_id, VectorStoreReindex.vector_store_id.in_(stores_reached(audience))
            )
        )
        row = result.one_or_none()
        return None if row is None else (row[0], row[1])

    async def page_reached(
        self, audience: StoreAudience, cut: PageCut, *, status: str | None
    ) -> Sequence[VectorStoreReindex]:
        """Of every store ``audience`` reaches."""
        query = select(VectorStoreReindex).where(VectorStoreReindex.vector_store_id.in_(stores_reached(audience)))
        if status is not None:
            query = query.where(VectorStoreReindex.status == status)
        return await self._paged(query, cut)

    async def page(self, store_id: str, cut: PageCut) -> Sequence[VectorStoreReindex]:
        return await self._paged(select(VectorStoreReindex).where(VectorStoreReindex.vector_store_id == store_id), cut)

    async def _paged(self, query: Select[VectorStoreReindex], cut: PageCut) -> Sequence[VectorStoreReindex]:
        created, key = VectorStoreReindex.created_at, VectorStoreReindex.id
        if cut.after is not None:
            query = query.where(past(created, key, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(created, key, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(created, key, ascending=cut.fetch_ascending))
        return (await self.db.execute(query.limit(cut.limit + 1))).scalars().all()

    async def standings(self, move: WorkspaceMove) -> dict[StoreMove, dict[VectorStoreVisibility, int]]:
        """How many stores stand where, by visibility."""
        stores = move.standings()
        result = await self.db.execute(
            select(stores.c.standing, stores.c.visibility, func.count()).group_by(
                stores.c.standing, stores.c.visibility
            )
        )
        counts: dict[StoreMove, dict[VectorStoreVisibility, int]] = {standing: {} for standing in StoreMove}
        for standing, visibility, count in result.all():
            counts[StoreMove(standing)][VectorStoreVisibility(visibility)] = int(count)
        return counts

    async def models_moved(self, move: WorkspaceMove) -> list[SearchedModel]:
        """What the stores to move or moving are searched with, each once."""
        stores = move.standings()
        result = await self.db.execute(
            select(stores.c.visibility, stores.c.embedding_model, stores.c.embedding_target, stores.c.reindex_target)
            .where(stores.c.standing.in_((StoreMove.TO_MOVE, StoreMove.MOVING)))
            .distinct()
        )
        return [
            SearchedModel(VectorStoreVisibility(seen_by), model, target, becomes)
            for seen_by, model, target, becomes in result.all()
        ]

    async def page_of_move(self, move: WorkspaceMove, cut: PageCut, *, standing: str | None) -> list[StandingStore]:
        stores = move.standings()
        created, key = stores.c.created_at, stores.c.id
        query = select(stores)
        if standing is not None:
            query = query.where(stores.c.standing == standing)
        if cut.after is not None:
            query = query.where(past(created, key, cut.after, ascending=cut.ascending))
        if cut.before is not None:
            query = query.where(past(created, key, cut.before, ascending=not cut.ascending))
        query = query.order_by(*ordering(created, key, ascending=cut.fetch_ascending)).limit(cut.limit + 1)
        return [
            StandingStore(
                store_id=row.id,
                name=row.name,
                embedding_model=row.embedding_model,
                embedding_dimension=row.embedding_dimension,
                standing=StoreMove(row.standing),
                reindex=None if row.reindex_id is None else (row.reindex_id, row.reindex_status),
            )
            for row in (await self.db.execute(query)).all()
        ]

    async def stores_to_move(self, move: WorkspaceMove) -> list[str]:
        stores = move.to_move().subquery()
        return list((await self.db.execute(select(stores.c.id).order_by(stores.c.id))).scalars())

    async def paused(self, audience: StoreAudience) -> list[PausedRun]:
        """By run id."""
        runs = paused_runs(audience)
        query = select(runs.c.id, runs.c.vector_store_id, runs.c.model, runs.c.prepared).order_by(runs.c.id)
        return [
            PausedRun(run_id, store_id, model, bool(prepared))
            for run_id, store_id, model, prepared in (await self.db.execute(query)).all()
        ]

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
