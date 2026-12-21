"""Deleting from the tenant's database what a removed store or attachment left there.

A removal drops Otari's rows at once and records what to delete in ``vector_store_leftovers``. A worker then
deletes it, tries again with growing waits while the database cannot be reached, and deletes once more after the
last write a cancelled ingestion could still send. What it cannot delete within ``GIVE_UP_AFTER`` is given up
and listed.
"""

import uuid
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from any_vector import AnyVectorError, Capability, NotFoundError, and_, eq, in_
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import NoVectorDatabaseError, VectorDatabaseUnavailableError
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.vector_stores import (
    RemovalGivenUp,
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreFile,
    VectorStoreLeftover,
    VectorStoreVisibility,
    collection_name_for,
)
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.services.vector_stores._database import (
    CLOSE_SECONDS,
    FILE_ID_KEY,
    GENERATION_KEY,
    OPERATION_SECONDS,
    ResolvedDatabase,
    VectorDatabaseOpener,
    failure_tag,
    opened,
    operator_database,
    tenant_database,
    without_secrets,
)

GIVE_UP_AFTER = timedelta(hours=24)
# Who a record of a removal given up names as having forgotten it: no person did.
GIVEN_UP_BY = "otari"
_FIRST_WAIT = timedelta(minutes=1)
_LONGEST_WAIT = timedelta(hours=1)
# A claim holds its row past every call it makes, client close included, so no other worker takes it meanwhile.
_HELD_FOR = timedelta(seconds=2 * (OPERATION_SECONDS + CLOSE_SECONDS))


# The failure tags that say the database is not the one the chunks are on, rather than that it failed to answer.
_DATABASE_CHANGED = "database_changed"
_UNCONFIGURED = "unconfigured"


REMOVALS = Counter(
    "otari_vector_store_removals_total",
    "Deletions of a removed vector store's or attachment's chunks from the tenant's database, by outcome.",
    ["outcome"],
    registry=REGISTRY,
)


def _now() -> datetime:
    return datetime.now(UTC)


def late_writes_window(config: GatewayConfig) -> timedelta:
    """The longest a write sent by an ingestion attempt cancelled by the removal can still land after it."""
    return timedelta(seconds=config.vector_store_ingestion_job_timeout_sec + OPERATION_SECONDS + CLOSE_SECONDS)


def _wait(attempt: int) -> timedelta:
    wait: timedelta = _FIRST_WAIT * 4 ** min(max(attempt - 1, 0), 3)
    return min(wait, _LONGEST_WAIT)


async def stage_file_removal(
    repos: VectorStoreRepositories, store: VectorStore, row: VectorStoreFile, *, now: datetime, late_until: datetime
) -> None:
    """Drop the attachment's rows, recording its chunks for a worker to delete when ingestion ever wrote any.

    The caller holds the store and locks the attachment. Generations and chunk ids are read under that lock, so
    they are this attachment's alone: a file attached again later writes under new ones.
    """
    file_id = row.file_id
    if await repos.jobs.was_claimed(store.id, file_id):
        generations = sorted(
            {
                *await repos.jobs.generations_for_file(store.id, file_id),
                *await repos.chunks.generations_for_file(store.id, file_id),
            },
            key=str,
        )
        chunk_ids = list(await repos.chunks.ids_for_generations(store.id, file_id, generations))
        await repos.leftovers.add(
            **_of_store(store),
            file_id=file_id,
            generations=[str(generation) for generation in generations],
            chunk_ids=chunk_ids,
            removed_at=now,
            run_after=now,
            late_writes_until=late_until,
        )
    await repos.files.remove(row)


async def stage_store_removal(
    repos: VectorStoreRepositories, store: VectorStore, *, now: datetime, late_until: datetime
) -> None:
    """Drop the store's rows, recording its collections for a worker to drop when one may exist.

    A collection may exist once one was created or a worker pinned a model, which it does before creating one.
    The caller locks the store.
    """
    if store.collection_created or store.embedding_target is not None or store.next_index_version is not None:
        await repos.leftovers.add(
            **_of_store(store),
            file_id=None,
            removed_at=now,
            run_after=now,
            late_writes_until=late_until,
        )
    await repos.stores.remove(store)


def _of_store(store: VectorStore) -> dict[str, object]:
    shared = store.visibility == VectorStoreVisibility.WORKSPACE.value
    return {
        "workspace_id": store.workspace_id,
        "vector_store_id": store.id,
        "connection_id": store.connection_id,
        "operator_database": store.operator_database,
        "collection_names": _collections(store),
        "visibility": store.visibility,
        "created_by": store.created_by,
        # Managers read every record: a private store's name stays its creator's to know.
        "vector_store_name": store.name if shared else None,
    }


def _collections(store: VectorStore) -> list[str]:
    names = [store.collection_name]
    if store.next_index_version is not None:
        names.append(collection_name_for(store.id, store.next_index_version))
    return names


class VectorStoreFileRemovals:
    """Removes a file the Files API no longer serves from every store it is attached to, as removing it from each
    would. Runs in the caller's Unit of Work, which it never commits.
    """

    def __init__(self, repositories: VectorStoreRepositories, config: GatewayConfig) -> None:
        self._repos = repositories
        self._config = config

    async def files_gone(self, file_ids: Collection[str]) -> None:
        attached = await self._repos.files.attachments_of(file_ids)
        if not attached:
            return
        now = _now()
        late_until = now + late_writes_window(self._config)
        # Each store before its attachments, as every other writer takes them; in one order, so two callers wait.
        for store_id, file_id in sorted(attached):
            store = await self._repos.stores.by_id_held(store_id)
            row = await self._repos.files.in_store_locked(store_id, file_id) if store is not None else None
            if store is None or row is None:
                continue
            await stage_file_removal(self._repos, store, row, now=now, late_until=late_until)
            logger.info("File %s is no longer served, so it was removed from vector store %s", file_id, store_id)


@dataclass(frozen=True)
class _Claimed:
    id: uuid.UUID
    attempt: int
    workspace_id: uuid.UUID
    store_id: str
    file_id: str | None
    collections: tuple[str, ...]
    generations: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    removed_at: datetime
    late_until: datetime | None
    deleted_once: bool
    connection_id: uuid.UUID | None
    operator_database: str | None
    visibility: str
    created_by: str | None
    store_name: str | None

    @classmethod
    def of(cls, row: VectorStoreLeftover) -> "_Claimed":
        return cls(
            id=row.id,
            attempt=row.attempts,
            workspace_id=row.workspace_id,
            store_id=row.vector_store_id,
            file_id=row.file_id,
            collections=tuple(row.collection_names),
            generations=tuple(row.generations),
            chunk_ids=tuple(row.chunk_ids or ()),
            removed_at=_as_utc(row.removed_at),
            late_until=None if row.late_writes_until is None else _as_utc(row.late_writes_until),
            deleted_once=row.deleted_once,
            connection_id=row.connection_id,
            operator_database=row.operator_database,
            visibility=row.visibility,
            created_by=row.created_by,
            store_name=row.vector_store_name,
        )


class _Unusable(Exception):
    def __init__(self, tag: str) -> None:
        super().__init__(tag)
        self.tag = tag


class _GiveUp(Exception):
    def __init__(self, reason: RemovalGivenUp) -> None:
        super().__init__(reason)
        self.reason = reason


class VectorStoreRemovals:
    """Runs on the ingestion workers' loop. Claims are fenced on ``attempts``, so two processes never both act on
    one record's outcome.
    """

    def __init__(
        self,
        *,
        units: Callable[[], AbstractAsyncContextManager[UnitOfWork]],
        databases: VectorDatabaseOpener,
        config: GatewayConfig,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self._units = units
        self._databases = databases
        self._config = config
        self._clock = clock

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator[VectorStoreRepositories]:
        async with self._units() as uow, uow:
            yield VectorStoreRepositories.on(uow)

    async def run_one(self) -> bool:
        """Work on the record due longest, if any is due; whether there was one."""
        now = self._clock()
        async with self._tx() as repos:
            if not await repos.leftovers.any_due(now):
                return False
        async with self._tx() as repos:
            row = await repos.leftovers.claim_due(now, held_until=now + _HELD_FOR)
            if row is None:
                return False
            claimed = _Claimed.of(row)
            database: ResolvedDatabase | None = None
            tag: str | None = None
            try:
                database = await self._database(repos, row)
            except _GiveUp as given_up:
                await self._give_up(repos, claimed, given_up.reason)
                return True
            except _Unusable as unusable:
                tag = unusable.tag
        if database is not None:
            tag = await self._delete(database, claimed)
        async with self._tx() as repos:
            await self._record(repos, claimed, tag, started=now)
        return True

    async def _database(self, repos: VectorStoreRepositories, row: VectorStoreLeftover) -> ResolvedDatabase:
        """The database the chunks are on, never another: a deployment database that is not the one recorded is
        tried again later, as an unreachable one is.
        """
        if row.connection_id is None:
            try:
                database = operator_database(self._config)
            except NoVectorDatabaseError:
                raise _Unusable(_DATABASE_CHANGED) from None
            if row.operator_database not in (database.operator_identity, database.operator_address_identity):
                raise _Unusable(_DATABASE_CHANGED)
            return database
        connection = await repos.connections.in_workspace(row.connection_id, row.workspace_id)
        if connection is None:
            raise _GiveUp(RemovalGivenUp.CONNECTION_REMOVED)
        try:
            return tenant_database(connection, use_recorded_capabilities=True)
        except (VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError):
            raise _Unusable(_UNCONFIGURED) from None

    async def _delete(self, database: ResolvedDatabase, claimed: _Claimed) -> str | None:
        """None once every collection named holds none of it; otherwise the failure's tag."""
        try:
            async with opened(self._databases, database, deadline=OPERATION_SECONDS) as client:
                if claimed.file_id is None:
                    for collection in claimed.collections:
                        await client.drop_collection(collection)
                    return None
                by_filter = Capability.DELETE_BY_FILTER in await client.capabilities()
                for collection in claimed.collections:
                    try:
                        if by_filter and claimed.generations:
                            await client.ensure_indexes(collection, [FILE_ID_KEY, GENERATION_KEY])
                            await client.delete_where(
                                collection,
                                and_(eq(FILE_ID_KEY, claimed.file_id), in_(GENERATION_KEY, list(claimed.generations))),
                            )
                        elif claimed.chunk_ids:
                            await client.delete(collection, list(claimed.chunk_ids))
                    except NotFoundError:
                        continue
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            return failure_tag(exc)
        return None

    async def _record(
        self, repos: VectorStoreRepositories, claimed: _Claimed, tag: str | None, *, started: datetime
    ) -> None:
        now = self._clock()
        what = (
            f"vector store {claimed.store_id}"
            if claimed.file_id is None
            else (f"file {claimed.file_id} of vector store {claimed.store_id}")
        )
        if tag is None:
            # A delete that started past the window found every late write already landed.
            if claimed.late_until is None or started >= claimed.late_until or claimed.deleted_once:
                if await repos.leftovers.finish(claimed.id, claimed.attempt):
                    REMOVALS.labels(outcome="deleted").inc()
                    logger.info("Deleted what %s left in its vector database", what)
                return
            await repos.leftovers.settle(
                claimed.id,
                claimed.attempt,
                {"deleted_once": True, "last_error": None, "run_after": claimed.late_until},
            )
            return
        if now - claimed.removed_at >= GIVE_UP_AFTER:
            reason = RemovalGivenUp.DATABASE_CHANGED if tag == _DATABASE_CHANGED else RemovalGivenUp.UNREACHABLE
            await self._give_up(repos, claimed, reason, last_error=tag)
            return
        REMOVALS.labels(outcome="retried").inc()
        logger.warning("Could not delete what %s left in its vector database (%s); trying again later", what, tag)
        await repos.leftovers.settle(
            claimed.id, claimed.attempt, {"last_error": tag[:64], "run_after": now + _wait(claimed.attempt)}
        )

    async def _give_up(
        self,
        repos: VectorStoreRepositories,
        claimed: _Claimed,
        reason: RemovalGivenUp,
        *,
        last_error: str | None = None,
    ) -> None:
        if not await repos.leftovers.finish(claimed.id, claimed.attempt):
            return
        connection = None
        if claimed.connection_id is not None:
            connection = await repos.connections.in_workspace(claimed.connection_id, claimed.workspace_id)
        await _record_given_up(repos, claimed, reason, connection, last_error)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


async def give_up_on_connection(
    repos: VectorStoreRepositories, connection: VectorDatabaseConnection, reason: RemovalGivenUp
) -> None:
    """Give up every removal still waiting on this connection, which is about to be deleted or moved."""
    rows: Sequence[VectorStoreLeftover] = await repos.leftovers.on_connection(connection.id)
    for row in rows:
        claimed = _Claimed.of(row)
        await repos.leftovers.remove(row)
        await _record_given_up(repos, claimed, reason, connection, row.last_error)


async def _record_given_up(
    repos: VectorStoreRepositories,
    claimed: _Claimed,
    reason: RemovalGivenUp,
    connection: VectorDatabaseConnection | None,
    last_error: str | None,
) -> None:
    """Listed with the forgotten stores, since both are what Otari left in the database and no longer touches."""
    if connection is not None:
        where: dict[str, object] = {
            "connection_id": connection.id,
            "provider": connection.provider,
            "api_base": without_secrets(connection.api_base),
        }
    else:
        provider = (claimed.operator_database or "").partition(":")[0] if claimed.connection_id is None else "unknown"
        where = {"connection_id": claimed.connection_id, "provider": provider, "api_base": None}
    await repos.forgotten.add(
        workspace_id=claimed.workspace_id,
        vector_store_id=claimed.store_id,
        vector_store_name=claimed.store_name,
        collection_names=list(claimed.collections),
        forgotten_by=GIVEN_UP_BY,
        created_by=claimed.created_by,
        visibility=claimed.visibility,
        file_id=claimed.file_id,
        generations=list(claimed.generations) if claimed.file_id is not None else None,
        reason=reason,
        **where,
    )
    REMOVALS.labels(outcome="given_up").inc()
    what = (
        f"vector store {claimed.store_id}"
        if claimed.file_id is None
        else (f"file {claimed.file_id} of vector store {claimed.store_id}")
    )
    logger.warning(
        "Gave up deleting what %s left in its vector database (%s%s); it is listed with the forgotten stores",
        what,
        reason,
        f", last error {last_error}" if last_error else "",
    )


__all__ = [
    "GIVEN_UP_BY",
    "GIVE_UP_AFTER",
    "VectorStoreFileRemovals",
    "VectorStoreRemovals",
    "give_up_on_connection",
    "late_writes_window",
    "stage_file_removal",
    "stage_store_removal",
]
