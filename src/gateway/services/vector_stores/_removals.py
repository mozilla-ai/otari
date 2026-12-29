"""Deleting from the tenant's database what a removed store or attachment left there.

A removal drops Otari's rows at once and records what to delete in ``vector_store_leftovers``. A worker then
deletes it, tries again with growing waits while the database cannot be reached, and deletes once more after the
last write a cancelled ingestion could still send. What it cannot delete within ``GIVE_UP_AFTER`` is given up
and listed.
"""

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from any_vector import AnyVectorError, Capability, NotFoundError, and_, in_
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import (
    NoVectorDatabaseError,
    VectorDatabaseUnavailableError,
    WorkspacePostgresDisabledError,
)
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.vector_stores import (
    RemovalGivenUp,
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreFile,
    VectorStoreLeftover,
    VectorStoreVisibility,
)
from gateway.repositories.vector_stores import Finished, RemovalDatabase, VectorStoreRepositories, WrittenChunks
from gateway.services.vector_stores._database import (
    CLEANUP_SECONDS,
    CLOSE_SECONDS,
    FILE_ID_KEY,
    GENERATION_KEY,
    OPERATION_SECONDS,
    ResolvedDatabase,
    VectorDatabaseOpener,
    comparable_address,
    failure_tag,
    fixed_address,
    kept_database,
    opened,
    operator_database,
    tenant_database,
    without_secrets,
)
from gateway.services.vector_stores._idle import work_queued

GIVE_UP_AFTER = timedelta(hours=24)
# Who a record of a removal given up names as having forgotten it: no person did.
GIVEN_UP_BY = "otari"
_FIRST_WAIT = timedelta(minutes=1)
_LONGEST_WAIT = timedelta(hours=1)
# A claim holds its row past every call it makes, client close included, so no other worker takes it meanwhile.
# Three: the delete, and once a former key is refused, the search with the key there is now and the delete with it.
_HELD_FOR = timedelta(seconds=3 * (CLEANUP_SECONDS + CLOSE_SECONDS))
_ORPHANS_EVERY = timedelta(minutes=5)
# The file records of one store a worker deletes in one call.
_BATCH = 50


# The failure tags that say the database is not the one the chunks are on, rather than that it failed to answer.
_DATABASE_CHANGED = "database_changed"
_UNCONFIGURED = "unconfigured"
_NOT_ALLOWED = "vector_store_workspace_postgres_enabled is false"
# A failure of a kind the worker does not expect, retried and given up like any other.
_UNEXPECTED = "unexpected"
# This process was reading too much from every database at once: nothing is known of the one asked.
_BUSY = "busy"
# A collection known to exist is not there. At a hosted provider the deployment's key may be for another account.
_MISSING = "collection_missing"
# Failures of the database as a whole, which hold back every other record on it; any other is the record's own.
DATABASE_WIDE = frozenset(
    {
        "timeout",
        "network",
        "authentication",
        "invalid_header",
        "invalid_settings",
        "rate_limited",
        _BUSY,
        "server_error",
        "certificate_refused",
        "database_not_found",
        "extension_missing",
        "extension_too_old",
        "read_only",
        "payment_required",
        "unexpected_host",
        _UNCONFIGURED,
        _NOT_ALLOWED,
        _DATABASE_CHANGED,
    }
)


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


def _wait(failures: int) -> timedelta:
    wait: timedelta = _FIRST_WAIT * 4 ** min(max(failures - 1, 0), 3)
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
                *await repos.files.served_generations(store.id, file_id),
                *await repos.chunks.generations_for_file(store.id, file_id),
            },
            key=str,
        )
        chunk_ids = list(await repos.chunks.ids_for_generations(store.id, file_id, generations))
        repos.leftovers.after_commit(work_queued.raise_)
        await repos.leftovers.add(
            **await _of_store(repos, store),
            file_id=file_id,
            generations=[str(generation) for generation in generations],
            chunk_ids=chunk_ids,
            removed_at=now,
            run_after=now,
            late_writes_until=late_until,
        )
    await repos.files.remove(row)


async def stage_chunks_removal(
    repos: VectorStoreRepositories,
    store: VectorStore,
    file_id: str,
    chunks: WrittenChunks,
    *,
    now: datetime,
    late_until: datetime,
) -> None:
    """Forget what a file left in the store's current index without ever being served from it, recording it for a
    worker to delete. The caller holds the store and locks the file.
    """
    repos.leftovers.after_commit(work_queued.raise_)
    await repos.leftovers.add(
        **{**await _of_store(repos, store), "collection_names": [store.collection_name]},
        file_id=file_id,
        generations=sorted(str(generation) for generation in chunks.generations),
        chunk_ids=chunks.ids,
        removed_at=now,
        run_after=now,
        late_writes_until=late_until,
    )
    await repos.chunks.forget_generations(store.id, file_id, chunks.generations)


async def stage_store_removal(
    repos: VectorStoreRepositories, store: VectorStore, *, now: datetime, late_until: datetime
) -> None:
    """Drop the store's rows, recording its collections for a worker to drop when one may exist.

    A collection may exist once one was created or a worker pinned a model, which it does before creating one.
    The caller locks the store.
    """
    if store.collection_created or store.embedding_target is not None or store.next_index_version is not None:
        repos.leftovers.after_commit(work_queued.raise_)
        await repos.leftovers.add(
            **await _of_store(repos, store),
            file_id=None,
            removed_at=now,
            run_after=now,
            late_writes_until=late_until,
        )
    await repos.stores.remove(store)


async def stage_unrecorded_collections(
    repos: VectorStoreRepositories, connection: VectorDatabaseConnection, *, now: datetime, late_until: datetime
) -> None:
    """For a key about to be replaced by one that may be another account's: what a worker that stopped may have made
    with it is removed with it, and listed as left behind if that fails. The caller holds the connection and then
    keeps its database for the removals waiting on it."""
    for store, collection in await repos.stores.abandon_unrecorded(connection.id):
        repos.leftovers.after_commit(work_queued.raise_)
        await repos.leftovers.add(
            **{**await _of_store(repos, store), "collection_names": [collection]},
            file_id=None,
            removed_at=now,
            run_after=now,
            late_writes_until=late_until,
        )


async def stage_abandoned_collection(
    repos: VectorStoreRepositories,
    *,
    workspace_id: uuid.UUID,
    organization_id: uuid.UUID,
    store_id: str,
    collection: str,
    now: datetime,
    late_until: datetime,
    database: dict[str, Any],
) -> None:
    """A collection its store, which goes on, was moved off. Nothing was written to it and no store takes its name
    again, so dropping it is safe whatever key the connection holds by then."""
    repos.leftovers.after_commit(work_queued.raise_)
    await repos.leftovers.add_on_former_key(
        **database,
        organization_id=organization_id,
        workspace_id=workspace_id,
        vector_store_id=store_id,
        collection_names=[collection],
        removed_at=now,
        run_after=now,
        late_writes_until=late_until,
    )


def _operator_provider(operator_database: str | None) -> str | None:
    return (operator_database or "").partition(":")[0] or None


async def _of_store(repos: VectorStoreRepositories, store: VectorStore) -> dict[str, object]:
    shared = store.visibility == VectorStoreVisibility.WORKSPACE.value
    provider, api_base = _operator_provider(store.operator_database), None
    if store.connection_id is not None:
        connection = await repos.connections.in_workspace(store.connection_id, store.workspace_id)
        if connection is not None:
            provider, api_base = connection.provider, without_secrets(connection.api_base)
    return {
        "workspace_id": store.workspace_id,
        "vector_store_id": store.id,
        "connection_id": store.connection_id,
        "operator_database": store.operator_database,
        "provider": provider,
        "api_base": api_base,
        "collection_names": await collections_of(repos, store),
        "collection_created": store.collection_created,
        "visibility": store.visibility,
        "created_by": store.created_by,
        # Managers read every record: a private store's name stays its creator's to know.
        "vector_store_name": store.name if shared else None,
    }


async def collections_of(repos: VectorStoreRepositories, store: VectorStore) -> list[str]:
    """The index searched, the one a re-index builds, and those it left that are not removed yet."""
    names = [store.collection_name]
    if (run := await repos.reindexes.active(store.id)) is not None:
        names.append(run.to_collection)
    names.extend(collection for _version, collection in await repos.reindexes.kept_indexes(store.id))
    # A store going back builds on one it kept.
    return list(dict.fromkeys(names))


async def collections_by_version(repos: VectorStoreRepositories, store_id: str) -> dict[int, str]:
    """The collection of every index the store has had, as its runs and its own row record them."""
    names = await repos.reindexes.collections(store_id)
    store = await repos.stores.by_id(store_id)
    if store is not None:
        names[store.index_version] = store.collection_name
    return names


async def stage_index_removal(
    repos: VectorStoreRepositories,
    store: VectorStore,
    version: int,
    collection: str,
    *,
    created: bool,
    now: datetime,
    late_until: datetime,
) -> None:
    """Forget what one index of the store held, recording its collection for a worker to drop. The caller locks the
    store, which no longer uses that index. ``created`` when the collection is known to exist.
    """
    if version == store.index_version or collection == store.collection_name:
        msg = f"index {version} of vector store {store.id} is the one it searches"
        raise ValueError(msg)
    repos.leftovers.after_commit(work_queued.raise_)
    await repos.leftovers.add(
        **{**await _of_store(repos, store), "collection_names": [collection], "collection_created": created},
        file_id=None,
        removed_at=now,
        run_after=now,
        late_writes_until=late_until,
    )
    await repos.files.withdraw_index(store.id, version)
    await repos.chunks.forget_index(store.id, version)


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
    failures: int
    workspace_id: uuid.UUID
    store_id: str
    file_id: str | None
    collections: tuple[str, ...]
    generations: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    removed_at: datetime
    late_until: datetime | None
    deleted_once: bool
    deleted_account: str | None
    collection_created: bool
    connection_id: uuid.UUID | None
    operator_database: str | None
    kept_database_id: uuid.UUID | None
    provider: str | None
    api_base: str | None
    visibility: str
    created_by: str | None
    store_name: str | None

    @classmethod
    def of(cls, row: VectorStoreLeftover) -> "_Claimed":
        return cls(
            id=row.id,
            attempt=row.attempts,
            failures=row.failures,
            workspace_id=row.workspace_id,
            store_id=row.vector_store_id,
            file_id=row.file_id,
            collections=tuple(row.collection_names),
            generations=tuple(row.generations),
            chunk_ids=tuple(row.chunk_ids or ()),
            removed_at=_as_utc(row.removed_at),
            late_until=None if row.late_writes_until is None else _as_utc(row.late_writes_until),
            deleted_once=row.deleted_once,
            deleted_account=row.deleted_account,
            collection_created=row.collection_created is True,
            connection_id=row.connection_id,
            operator_database=row.operator_database,
            kept_database_id=row.kept_database_id,
            provider=row.provider,
            api_base=row.api_base,
            visibility=row.visibility,
            created_by=row.created_by,
            store_name=row.vector_store_name,
        )

    @property
    def database(self) -> RemovalDatabase:
        return RemovalDatabase(
            connection_id=self.connection_id,
            operator_database=self.operator_database,
            kept_database_id=self.kept_database_id,
            provider=self.provider,
            api_base=self.api_base,
        )

    @property
    def what(self) -> str:
        return (
            f"vector store {self.store_id}"
            if self.file_id is None
            else f"file {self.file_id} of vector store {self.store_id}"
        )


def _server(database: RemovalDatabase) -> tuple[str | None, str] | None:
    return None if database.api_base is None else (database.provider, comparable_address(database.api_base))


class _ServerBusy(Exception): ...


class _Unusable(Exception):
    def __init__(self, tag: str) -> None:
        super().__init__(tag)
        self.tag = tag


class _Superseded(Exception):
    pass


class _GiveUp(Exception):
    def __init__(self, reason: RemovalGivenUp) -> None:
        super().__init__(reason)
        self.reason = reason


class VectorStoreRemovals:
    """Runs on loops of its own beside the ingestion workers'. Claims are fenced on ``attempts``, so two processes
    never both act on one record's outcome.

    Claiming counts a failure in advance, so a try whose outcome is never recorded still waits longer each time;
    a delete that works clears the count. A failure pushes back every other record on the same database to the
    same wait, so a dead database costs one try per wait, not one per record. Loops that share one of these never
    work at once on one provider and address, so a database that never answers holds up a single loop. One server
    reached under two host names counts as two.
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
        self._orphans_swept: datetime | None = None
        self._busy: set[RemovalDatabase] = set()
        # Held from reading ``_busy`` to adding to it, so two loops never pick the same database.
        self._claiming = asyncio.Lock()

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator[VectorStoreRepositories]:
        async with self._units() as uow, uow:
            yield VectorStoreRepositories.on(uow)

    async def run_one(self) -> bool:
        """Work on the record due longest, with the other due file records of its store, if any is due; whether
        there was one."""
        async with self._claiming:
            now = self._clock()
            claims = await self._claim(now)
            if not claims:
                return False
            database = self._reached(claims[0])
            self._busy.add(database)
        try:
            await self._work(claims, now)
        finally:
            self._busy.discard(database)
        return True

    async def _claim(self, now: datetime) -> list[_Claimed]:
        for _ in range(3):
            # A copy can lose its last record to a race the finish cannot see; none outlives a few minutes.
            sweeping = self._orphans_swept is None or now - self._orphans_swept >= _ORPHANS_EVERY
            async with self._tx() as repos:
                if sweeping:
                    await repos.leftovers.erase_orphaned()
                busy = await self._busy_as_recorded(repos, now)
                due = await repos.leftovers.any_due(now, busy=busy)
            if sweeping:
                self._orphans_swept = now
            if not due:
                return []
            try:
                async with self._tx() as repos:
                    rows = await repos.leftovers.claim_due(
                        now,
                        held_until=lambda failures: now + max(_HELD_FOR, _wait(failures)),
                        batch=_BATCH,
                        busy=busy,
                    )
                    claims = [_Claimed.of(row) for row in rows]
                    servers = {_server(database) for database in self._busy} - {None}
                    if any(_server(self._reached(claimed)) in servers for claimed in claims):
                        raise _ServerBusy
                    return claims
            except _ServerBusy:
                # Recorded since ``busy`` was read, under a spelling not in it. Raising undid the claim.
                continue
        return []

    def _deployment(self) -> tuple[str, str] | None:
        try:
            database = operator_database(self._config)
        except NoVectorDatabaseError:
            return None
        return None if database.api_base is None else (database.provider, without_secrets(database.api_base))

    def _reached(self, claimed: _Claimed) -> RemovalDatabase:
        """The record's database, with the deployment's address filled in for one that is on it."""
        deployment = self._deployment() if claimed.connection_id is None else None
        if deployment is None:
            return claimed.database
        return replace(claimed.database, provider=deployment[0], api_base=deployment[1])

    async def _busy_as_recorded(self, repos: VectorStoreRepositories, now: datetime) -> set[RemovalDatabase]:
        """``_busy``, with each address in every spelling the due records give it, and the deployment's database
        when a connection to its address is busy."""
        busy = set(self._busy)
        servers = {server: database for database in self._busy if (server := _server(database)) is not None}
        if not servers:
            return busy
        for provider, spelling in await repos.leftovers.addresses_due(now):
            if (database := servers.get((provider, comparable_address(spelling)))) is not None:
                busy.add(replace(database, api_base=spelling))
        deployment = self._deployment()
        if deployment is not None and (deployment[0], comparable_address(deployment[1])) in servers:
            busy.add(RemovalDatabase(None, None, None, *deployment))
        return busy

    async def _work(self, claims: Sequence[_Claimed], now: datetime) -> None:
        lead = claims[0]
        tag: str | None = None
        database: ResolvedDatabase | None = None
        freed: set[uuid.UUID] = set()
        try:
            async with self._tx() as repos:
                database, kept_id = await self._database(repos, lead)
            lead = replace(lead, kept_database_id=kept_id)
        except _Superseded:
            return
        except _GiveUp as given_up:
            async with self._tx() as repos:
                for claimed in sorted(claims, key=_by_id):
                    await self._give_up(repos, claimed, given_up.reason, freed=freed)
                await repos.leftovers.erase_unused(freed)
            return
        except _Unusable as unusable:
            tag = unusable.tag
        except Exception:
            logger.exception("Could not resolve the vector database of %s", lead.what)
            tag = _UNEXPECTED
        if database is not None:
            tag = await self._delete(database, claims)
            if tag == "authentication" and lead.kept_database_id is not None:
                tag = await self._delete_with_the_current_key(database, claims)
        try:
            async with self._tx() as repos:
                if tag == _BUSY:
                    await self._defer(repos, lead, claims)
                    return
                # In id order, as a connection delete takes them, so the two never wait on each other in a cycle.
                for claimed in sorted(claims, key=_by_id):
                    await self._record(repos, claimed, tag, database=database, started=now, freed=freed)
                if tag is not None and tag in DATABASE_WIDE:
                    await self._hold_back_the_rest(repos, lead, claims, tag, freed=freed)
                await repos.leftovers.erase_unused(freed)
        except Exception:
            # The claims already wait as a failure would, so they come back later rather than at once.
            logger.exception("Could not record the outcome of deleting what %s left", lead.what)

    async def _database(
        self, repos: VectorStoreRepositories, claimed: _Claimed
    ) -> tuple[ResolvedDatabase, uuid.UUID | None]:
        """The database the chunks are on, never another, and the kept copy it came from, if any.

        The copy is the one the record names now: a connection deleted since the claim left one. A record another
        claim took or finished since is left to it. A deployment database that is not the one recorded is tried
        again later, as an unreachable one is.
        """
        held = await repos.leftovers.held(claimed.id)
        if held is None or held.attempts != claimed.attempt:
            raise _Superseded
        kept_id = held.kept_database_id
        if kept_id is not None:
            kept = await repos.leftovers.kept_database(kept_id)
            if kept is None:
                raise _GiveUp(RemovalGivenUp.CONNECTION_REMOVED)
            try:
                return kept_database(self._config, kept), kept_id
            except WorkspacePostgresDisabledError:
                raise _Unusable(_NOT_ALLOWED) from None
            except (VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError):
                raise _Unusable(_UNCONFIGURED) from None
        if claimed.connection_id is None:
            try:
                database = operator_database(self._config)
            except NoVectorDatabaseError:
                raise _Unusable(_DATABASE_CHANGED) from None
            if claimed.operator_database not in (database.operator_identity, database.operator_address_identity):
                raise _Unusable(_DATABASE_CHANGED)
            return database, None
        connection = await repos.connections.in_workspace(claimed.connection_id, claimed.workspace_id)
        if connection is None:
            raise _GiveUp(RemovalGivenUp.CONNECTION_REMOVED)
        # Moved by an instance that keeps no copy, the earlier version during a rolling upgrade.
        if claimed.api_base is not None and (
            without_secrets(connection.api_base) != claimed.api_base or connection.provider != claimed.provider
        ):
            raise _GiveUp(RemovalGivenUp.DATABASE_CHANGED)
        if claimed.api_base is None and _may_have_moved_since(connection, claimed.removed_at):
            raise _GiveUp(RemovalGivenUp.DATABASE_CHANGED)
        try:
            return tenant_database(self._config, connection, use_recorded_capabilities=True), None
        except WorkspacePostgresDisabledError:
            raise _Unusable(_NOT_ALLOWED) from None
        except (VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError):
            raise _Unusable(_UNCONFIGURED) from None

    async def _current(self, workspace_id: uuid.UUID) -> ResolvedDatabase | None:
        async with self._tx() as repos:
            connection = await repos.connections.for_workspace(workspace_id)
            if connection is None:
                return None
            try:
                return tenant_database(self._config, connection, use_recorded_capabilities=False)
            except (VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError):
                raise _Unusable(_UNCONFIGURED) from None

    async def _holds_one(self, database: ResolvedDatabase, collections: Collection[str]) -> bool:
        async with opened(self._databases, database, deadline=CLEANUP_SECONDS) as client:
            for collection in collections:
                try:
                    await client.describe_collection(collection)
                except NotFoundError:
                    continue
                return True
        return False

    async def _goes_on(self, claimed: _Claimed) -> bool:
        async with self._tx() as repos:
            return await repos.stores.by_id(claimed.store_id) is not None

    async def _delete_with_the_current_key(self, kept: ResolvedDatabase, claims: Sequence[_Claimed]) -> str | None:
        """For a former key refused, as one revoked after a new key of the same account was saved. The workspace's key
        now is for that account only if it finds the collection."""
        refused = "authentication"
        try:
            current = await self._current(claims[0].workspace_id)
            if (
                current is None
                or fixed_address(kept.provider) is None
                or (current.provider, current.api_base) != (kept.provider, kept.api_base)
                or not await self._holds_one(current, sorted({name for each in claims for name in each.collections}))
            ):
                return refused
        except (_Unusable, AnyVectorError, ValueError, TimeoutError):
            return refused
        except Exception:
            logger.exception("Unexpected failure looking for what %s left in its vector database", claims[0].what)
            return _UNEXPECTED
        return await self._delete(current, claims)

    async def _delete(self, database: ResolvedDatabase, claims: Sequence[_Claimed]) -> str | None:
        """None once every collection named holds none of them; otherwise the failure's tag. Not finding a collection
        proves nothing on the deployment's account at a hosted provider, where nothing checks a new key.

        File records of one store share a call per collection: a generation is one attachment's alone, so the
        union of their files and generations names their chunks and nothing else.
        """
        doubted = _unchecked_account(database)
        # The store's own; a second one, for an index being built, may not exist yet. After a first delete it is
        # expected gone, but only from the account that delete was made on.
        expected = {
            claimed.collections[0]
            for claimed in claims
            if doubted
            and (
                claimed.deleted_account != _account(database, claimed)
                if claimed.deleted_once
                else claimed.collection_created
            )
        }
        missing: set[str] = set()
        try:
            async with opened(self._databases, database, deadline=CLEANUP_SECONDS) as client:
                if claims[0].file_id is None:
                    for collection in claims[0].collections:
                        if not await client.drop_collection(collection):
                            missing.add(collection)
                    return _MISSING if missing & expected else None
                by_filter = Capability.DELETE_BY_FILTER in await client.capabilities()
                for collection in sorted({name for claimed in claims for name in claimed.collections}):
                    named = [claimed for claimed in claims if collection in claimed.collections]
                    file_ids = sorted({claimed.file_id for claimed in named if claimed.file_id is not None})
                    generations = sorted({generation for claimed in named for generation in claimed.generations})
                    chunk_ids = sorted({chunk_id for claimed in named for chunk_id in claimed.chunk_ids})
                    try:
                        if by_filter and generations:
                            await client.ensure_indexes(collection, [FILE_ID_KEY, GENERATION_KEY])
                            await client.delete_where(
                                collection, and_(in_(FILE_ID_KEY, file_ids), in_(GENERATION_KEY, generations))
                            )
                        elif chunk_ids:
                            await client.delete(collection, chunk_ids)
                    except NotFoundError:
                        missing.add(collection)
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            return failure_tag(exc)
        except Exception:
            logger.exception("Unexpected failure deleting what %s left in its vector database", claims[0].what)
            return _UNEXPECTED
        # Once the store is deleted too, its own record has the doubt.
        return _MISSING if missing & expected and await self._goes_on(claims[0]) else None

    async def _record(
        self,
        repos: VectorStoreRepositories,
        claimed: _Claimed,
        tag: str | None,
        *,
        database: ResolvedDatabase | None,
        started: datetime,
        freed: set[uuid.UUID],
    ) -> None:
        now = self._clock()
        if tag is None:
            # The earlier version records no window, so one is counted from the removal.
            late_until = claimed.late_until or claimed.removed_at + late_writes_window(self._config)
            # A delete that started past the window found every late write already landed.
            if started >= late_until or claimed.deleted_once:
                if await _finish(repos, claimed, freed) is not None:
                    REMOVALS.labels(outcome="deleted").inc()
                    logger.info("Deleted what %s left in its vector database", claimed.what)
                return
            await repos.leftovers.settle(
                claimed.id,
                claimed.attempt,
                {
                    "deleted_once": True,
                    "deleted_account": None if database is None else _account(database, claimed),
                    "failures": 0,
                    "last_error": None,
                    "run_after": late_until,
                },
            )
            return
        if now - claimed.removed_at >= GIVE_UP_AFTER:
            await self._give_up(repos, claimed, _reason_of(tag), last_error=tag, freed=freed)
            return
        if await repos.leftovers.settle(
            claimed.id, claimed.attempt, {"last_error": tag[:64], "run_after": now + _wait(claimed.failures)}
        ):
            REMOVALS.labels(outcome="retried").inc()
            logger.warning(
                "Could not delete what %s left in its vector database (%s); trying again in %s",
                claimed.what,
                tag,
                _wait(claimed.failures),
            )

    async def _defer(self, repos: VectorStoreRepositories, lead: _Claimed, claims: Sequence[_Claimed]) -> None:
        """Every record on the database waits the shortest wait. None counts a failure or is given up, however old."""
        until = self._clock() + _FIRST_WAIT
        for claimed in sorted(claims, key=_by_id):
            await repos.leftovers.settle(
                claimed.id,
                claimed.attempt,
                {"failures": max(claimed.failures - 1, 0), "last_error": _BUSY, "run_after": until},
            )
        await repos.leftovers.hold_back(
            lead.database, excluding={claimed.id for claimed in claims}, until=until, failures=0
        )
        REMOVALS.labels(outcome="deferred").inc(len(claims))
        logger.info("Put off deleting what %s left: too much is being read from vector databases at once", lead.what)

    async def _hold_back_the_rest(
        self,
        repos: VectorStoreRepositories,
        lead: _Claimed,
        claims: Sequence[_Claimed],
        tag: str,
        *,
        freed: set[uuid.UUID],
    ) -> None:
        """Every other record on the failed database waits as long as this one, and those past the deadline go."""
        now = self._clock()
        held = {claimed.id for claimed in claims}
        database = lead.database
        # Before the hold back, which moves them out of due: a record not due is one a worker has claimed.
        for row in await repos.leftovers.overdue_on(
            database, now=now, removed_before=now - GIVE_UP_AFTER, excluding=held
        ):
            # For what fails now, whatever failed when it was last tried.
            await self._give_up(repos, _Claimed.of(row), _reason_of(tag), last_error=tag, freed=freed)
        await repos.leftovers.hold_back(
            database, excluding=held, until=now + _wait(lead.failures), failures=lead.failures
        )

    async def _give_up(
        self,
        repos: VectorStoreRepositories,
        claimed: _Claimed,
        reason: RemovalGivenUp,
        *,
        last_error: str | None = None,
        freed: set[uuid.UUID],
    ) -> None:
        finished = await _finish(repos, claimed, freed)
        if finished is not None:
            await _record_given_up(repos, replace(claimed, created_by=finished.created_by), reason, last_error)


async def _finish(repos: VectorStoreRepositories, claimed: _Claimed, freed: set[uuid.UUID]) -> Finished | None:
    """None unless the claim still held the record; the copy it names now, not when claimed, joins ``freed``."""
    finished = await repos.leftovers.finish(claimed.id, claimed.attempt)
    if finished is not None and finished.kept_database_id is not None:
        freed.add(finished.kept_database_id)
    return finished


def _unchecked_account(database: ResolvedDatabase) -> bool:
    """The deployment's key at a hosted provider: nothing checks that a new one is for the same account."""
    return database.connection_id is None and fixed_address(database.provider) is not None


def _account(database: ResolvedDatabase, claimed: _Claimed) -> str | None:
    if not _unchecked_account(database):
        return None
    return hashlib.scrypt((database.api_key or "").encode(), salt=claimed.id.bytes, n=2**12, r=8, p=1, dklen=32).hex()


def _may_have_moved_since(connection: VectorDatabaseConnection, removed_at: datetime) -> bool:
    """For a removal the earlier version wrote, with no address: a move or a new key bumps ``revision`` and clears
    the last test, which a test or a model change does not, so one kept from before the removal rules a move out."""
    return (
        connection.revision > 0
        and _as_utc(connection.updated_at) > removed_at
        and (connection.last_probe_at is None or _as_utc(connection.last_probe_at) > removed_at)
    )


def _by_id(claimed: _Claimed) -> uuid.UUID:
    return claimed.id


def _reason_of(tag: str) -> RemovalGivenUp:
    if tag in (_DATABASE_CHANGED, _MISSING):
        return RemovalGivenUp.DATABASE_CHANGED
    return RemovalGivenUp.DATABASE_NOT_ALLOWED if tag == _NOT_ALLOWED else RemovalGivenUp.UNREACHABLE


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


async def keep_for_removals(
    repos: VectorStoreRepositories, connection: VectorDatabaseConnection, organization_id: uuid.UUID
) -> bool:
    """Keep the connection's database, as it is now, for the removals still waiting on it there: it is about to be
    deleted or moved. Whether any was."""
    return await repos.leftovers.keep_database(
        connection, organization_id, address=without_secrets(connection.api_base)
    )


async def _record_given_up(
    repos: VectorStoreRepositories, claimed: _Claimed, reason: RemovalGivenUp, last_error: str | None
) -> None:
    """Listed with the forgotten stores, since both are what Otari left in the database and no longer touches.

    The provider and address are those recorded with the removal, so the record names the server even once the
    connection, or the workspace with it, is gone.
    """
    provider = claimed.provider or _operator_provider(claimed.operator_database) or "unknown"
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
        connection_id=claimed.connection_id,
        provider=provider,
        api_base=claimed.api_base,
    )
    REMOVALS.labels(outcome="given_up").inc()
    logger.warning(
        "Gave up deleting what %s left in its vector database (%s%s); it is listed with the forgotten stores",
        claimed.what,
        reason,
        f", last error {last_error}" if last_error else "",
    )


__all__ = [
    "GIVEN_UP_BY",
    "GIVE_UP_AFTER",
    "VectorStoreFileRemovals",
    "VectorStoreRemovals",
    "collections_of",
    "keep_for_removals",
    "stage_abandoned_collection",
    "late_writes_window",
    "stage_file_removal",
    "stage_index_removal",
    "stage_store_removal",
    "stage_unrecorded_collections",
]
