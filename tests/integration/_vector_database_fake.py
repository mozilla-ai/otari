"""An in-memory vector database behind any-vector's interface, for the vector store routes' tests.

The opener hands every request a client over one shared state, so a test reads
what the routes did to "the tenant's database" and can make it fail.
"""

import asyncio
import inspect
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

import pytest

from any_vector import (
    And,
    AnyVector,
    Capability,
    CollectionInfo,
    DimensionMismatchError,
    Distance,
    DistanceMismatchError,
    Eq,
    Filter,
    Hit,
    In,
    NotFoundError,
    Point,
    ProviderError,
    ProviderMetadata,
    ProviderTimeoutError,
    Record,
    WriteNotConfirmedError,
)
from gateway.services.vector_stores import ResolvedDatabase


@dataclass
class FakeState:
    collections: dict[str, dict[str, Point]] = field(default_factory=dict)
    dimensions: dict[str, int] = field(default_factory=dict)
    distances: dict[str, Distance] = field(default_factory=dict)
    # The metadata keys each collection indexes. A filter on any other is refused, as Qdrant's strict mode does.
    indexes: dict[str, set[str]] = field(default_factory=dict)
    capabilities: frozenset[Capability] = frozenset(Capability)
    unreachable: bool = False
    # Writes land but are answered unconfirmed, as Qdrant does when it only queued one.
    unconfirmed_writes: bool = False
    opened: list[ResolvedDatabase] = field(default_factory=list)
    # The address, key and collection of each upsert: which database it was sent to, though all share this state.
    written_to: list[tuple[str | None, str | None, str]] = field(default_factory=list)
    # How many records each upsert held.
    upsert_sizes: list[int] = field(default_factory=list)
    deleted_by_id: list[list[str]] = field(default_factory=list)
    # Every filter a delete by filter was given.
    filtered_deletes: list[Any] = field(default_factory=list)
    # Runs once a collection is created, so a test can act inside the window before the store's row is written.
    after_create: Callable[[], None] | None = None
    # Awaited once the collection exists, before the worker hears of it.
    created: Callable[[], Awaitable[None]] | None = None
    # How many collections were created, counting a create that found one already there.
    creates: int = 0
    # How many of the next upserts fail as an unreachable database would, writing nothing.
    failing_upserts: int = 0
    # How many of the next upserts write the first half of their points, then fail.
    partial_upserts: int = 0
    # How many of the next upserts write every point but are not confirmed, as a timeout after the write.
    unconfirmed_upserts: int = 0
    # How many of the next upserts are answered with this error, not yet applied, and held for ``land_held``: a write
    # the database queued and applies after the caller has given up on it.
    held_upserts: int = 0
    held_error: Exception | None = None
    held: list[tuple[str, list[Point]]] = field(default_factory=list)
    # Every upsert call, landed or not.
    upserts: int = 0
    # Raised by the next upsert, once, before it writes anything.
    upsert_error: Exception | None = None
    # Runs, and is awaited when it returns an awaitable, before each upsert writes: a slow write.
    before_upsert: Callable[[], None | Awaitable[None]] | None = None
    # Runs, and is awaited when it returns an awaitable, before each collection is created: a slow create.
    before_create: Callable[[], None | Awaitable[None]] | None = None
    # Runs, and is awaited when it returns an awaitable, before each delete: a stalled or interleaved cleanup.
    before_delete: Callable[[], None | Awaitable[None]] | None = None
    # Runs before each collection is dropped, so a test can make the drop fail.
    before_drop: Callable[[], None] | None = None
    # Runs while the database is asked what it can do, so a test can change the connection mid-test.
    while_probing: Callable[[], None] | None = None
    # Runs once a file's chunks are deleted, so a test can act before the attachment's row is removed.
    after_delete: Callable[[], None] | None = None
    # Asking what the database can do answers 404, as a server whose root or listing moved does.
    discovery_not_found: bool = False
    # Asking what the database can do never answers, so only the gateway's own deadline ends the call.
    discovery_hangs: bool = False
    discovery_started: threading.Event = field(default_factory=threading.Event)
    discovery_cancelled: threading.Event = field(default_factory=threading.Event)
    # Closing a client never returns, as a teardown stuck on a dead connection does.
    close_hangs: bool = False
    close_started: threading.Event = field(default_factory=threading.Event)
    close_cancelled: threading.Event = field(default_factory=threading.Event)
    # When set, a probe signals ``probe_started`` and then waits, without blocking the event loop, until this is
    # set, so a test can send other requests while one probe is paused.
    probe_gate: threading.Event | None = None
    probe_started: threading.Event = field(default_factory=threading.Event)

    def land_held(self) -> None:
        """Apply the writes held back, as a database that queued them applies them later."""
        for collection, points in self.held:
            stored = self.collections.get(collection)
            if stored is not None:
                stored.update((point.id, point) for point in points)
        self.held.clear()


class FakeVectorDatabase(AnyVector):
    METADATA: ClassVar[ProviderMetadata] = ProviderMetadata(
        name="fake",
        description="In-memory test database",
        doc_url="https://example.com",
        requires_api_key=False,
        tier="test",
        capabilities=frozenset(Capability),
        max_dimension=65_536,
        upsert_batch=256,
    )

    def __init__(self, state: FakeState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._state = state
        self._address = (kwargs.get("api_base"), kwargs.get("api_key"))

    async def aclose(self) -> None:
        if self._state.close_hangs:
            self._state.close_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self._state.close_cancelled.set()
                raise
        await super().aclose()

    def _reach(self) -> None:
        if self._state.unreachable:
            raise ProviderError("fake", None, "network")

    def _confirm(self) -> None:
        """Called after a write has landed: an unconfirmed one still lands, as it may on Qdrant."""
        if self._state.unconfirmed_writes:
            raise WriteNotConfirmedError("fake", "acknowledged")

    def _collection(self, name: str) -> dict[str, Point]:
        self._reach()
        if name not in self._state.collections:
            raise NotFoundError("fake", 404)
        return self._state.collections[name]

    def _checked_address(self, api_base: str) -> str:
        return api_base

    async def _discover_capabilities(self) -> frozenset[Capability]:
        self._reach()
        if self._state.discovery_not_found:
            raise NotFoundError("fake", 404)
        if self._state.discovery_hangs:
            self._state.discovery_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self._state.discovery_cancelled.set()
                raise
        if (gate := self._state.probe_gate) is not None:
            self._state.probe_started.set()
            while not gate.is_set():
                await asyncio.sleep(0.01)
        if self._state.while_probing is not None:
            self._state.while_probing()
        return self._state.capabilities

    async def _create_collection(
        self, name: str, dimension: int, distance: Distance, keyword_language: str | None, indexed_keys: list[str]
    ) -> CollectionInfo:
        self._reach()
        if self._state.before_create is not None:
            waiting = self._state.before_create()
            if inspect.isawaitable(waiting):
                await waiting
        existing = self._state.dimensions.get(name)
        # As any-vector does when the collection is already there with another shape.
        if existing is not None and existing != dimension:
            raise DimensionMismatchError("fake", None, expected=existing, actual=dimension)
        found_distance = self._state.distances.get(name, Distance.COSINE)
        if existing is not None and found_distance != distance:
            raise DistanceMismatchError("fake", expected=found_distance.value, actual=distance.value)
        self._state.creates += 1
        self._state.collections.setdefault(name, {})
        self._state.dimensions[name] = dimension
        self._state.distances[name] = distance
        self._state.indexes.setdefault(name, set()).update(indexed_keys)
        if self._state.after_create is not None:
            self._state.after_create()
        if self._state.created is not None:
            await self._state.created()
        self._confirm()
        return CollectionInfo(name=name, dimension=dimension, distance=distance, count=0)

    async def _ensure_indexes(self, name: str, keys: list[str]) -> None:
        self._collection(name)
        self._state.indexes.setdefault(name, set()).update(keys)

    async def _describe_collection(self, name: str) -> CollectionInfo:
        points = self._collection(name)
        return CollectionInfo(
            name=name,
            dimension=self._state.dimensions[name],
            distance=self._state.distances.get(name, Distance.COSINE),
            count=len(points),
        )

    async def _drop_collection(self, name: str) -> bool:
        self._reach()
        if self._state.before_drop is not None:
            self._state.before_drop()
        self._state.dimensions.pop(name, None)
        self._state.distances.pop(name, None)
        self._state.indexes.pop(name, None)
        dropped = self._state.collections.pop(name, None) is not None
        self._confirm()
        return dropped

    async def _upsert(self, collection: str, points: list[Point]) -> None:
        # Counted first, so a write refused for a missing collection or an unreachable database still shows.
        self._state.upserts += 1
        self._state.written_to.append((*self._address, collection))
        self._state.upsert_sizes.append(len(points))
        self._collection(collection)
        if self._state.upsert_error is not None:
            error, self._state.upsert_error = self._state.upsert_error, None
            raise error
        if self._state.before_upsert is not None:
            waiting = self._state.before_upsert()
            if inspect.isawaitable(waiting):
                await waiting
        # Resolved again after the hook: a collection dropped or recreated meanwhile is the one written, or missing.
        stored = self._collection(collection)
        if self._state.held_upserts:
            self._state.held_upserts -= 1
            self._state.held.append((collection, list(points)))
            raise self._state.held_error or WriteNotConfirmedError("fake", "acknowledged")
        if self._state.failing_upserts:
            self._state.failing_upserts -= 1
            raise ProviderError("fake", None, "network")
        if self._state.partial_upserts:
            self._state.partial_upserts -= 1
            for point in points[: len(points) // 2]:
                stored[point.id] = point
            raise ProviderError("fake", None, "network")
        for point in points:
            stored[point.id] = point
        if self._state.unconfirmed_upserts:
            self._state.unconfirmed_upserts -= 1
            raise ProviderTimeoutError("fake")
        self._confirm()

    async def _fetch(self, collection: str, ids: list[str]) -> list[Record]:
        stored = self._collection(collection)
        return [
            Record(id=i, text=stored[i].text, metadata=stored[i].metadata, vector=stored[i].vector)
            for i in ids
            if i in stored
        ]

    async def _before_delete(self) -> None:
        if self._state.before_delete is not None:
            waiting = self._state.before_delete()
            if inspect.isawaitable(waiting):
                await waiting

    async def _delete(self, collection: str, ids: list[str]) -> None:
        # Recorded before the hook, so a delete the hook stalls or fails still shows as issued.
        self._state.deleted_by_id.append(list(ids))
        await self._before_delete()
        stored = self._collection(collection)
        for point_id in ids:
            stored.pop(point_id, None)
        self._confirm()
        if self._state.after_delete is not None:
            self._state.after_delete()

    async def _delete_where(self, collection: str, filter: Filter) -> None:
        self._state.filtered_deletes.append(filter)
        await self._before_delete()
        stored = self._collection(collection)
        clauses = filter.clauses if isinstance(filter, And) else [filter]
        if not all(isinstance(clause, Eq | In) for clause in clauses):
            # Not an assertion: the worker would catch that as a failed call, and the test could still pass.
            pytest.fail("the fake database only filters on eq and in_")
        if any(clause.key not in self._state.indexes.get(collection, set()) for clause in clauses):  # type: ignore[union-attr]
            raise ProviderError("fake", 400, "bad_request")

        def matches(metadata: dict[str, Any], clause: Any) -> bool:
            value = metadata.get(clause.key)
            return value in clause.values if isinstance(clause, In) else value == clause.value

        for point_id in [i for i, p in stored.items() if all(matches(p.metadata, c) for c in clauses)]:
            del stored[point_id]
        self._confirm()
        if self._state.after_delete is not None:
            self._state.after_delete()

    async def _count(self, collection: str, filter: Filter | None) -> int:
        return len(self._collection(collection))

    async def _search(self, collection: str, vector: list[float], limit: int, filter: Filter | None) -> list[Hit]:
        return []

    async def _keyword_search(self, collection: str, query: str, limit: int, filter: Filter | None) -> list[Hit]:
        return []

    async def _hybrid_search(
        self, collection: str, vector: list[float], query: str, limit: int, filter: Filter | None
    ) -> list[Hit]:
        return []


@dataclass
class FakeDatabases:
    """The opener the routes get in a test: every client shares ``state``."""

    state: FakeState = field(default_factory=FakeState)

    def open(self, database: ResolvedDatabase) -> AnyVector:
        self.state.opened.append(database)
        capabilities = None if database.capabilities is None else list(database.capabilities)
        return FakeVectorDatabase(
            self.state, api_base=database.api_base, api_key=database.api_key, capabilities=capabilities
        )


def run_removals(client: Any, databases: Any, *, later: timedelta = timedelta(0), since: datetime | None = None) -> int:
    """Work through every removal due ``later`` from ``since`` (now by default), as the ingestion workers do; how many
    records were worked."""
    from gateway.core.unit_of_work import create_unit_of_work  # noqa: PLC0415
    from gateway.services.vector_stores import VectorStoreRemovals  # noqa: PLC0415

    at = (since or datetime.now(UTC)) + later
    removals = VectorStoreRemovals(
        units=create_unit_of_work, databases=databases, config=client.app.state.config, clock=lambda: at
    )
    portal = client.portal
    assert portal is not None
    worked = 0
    while portal.call(removals.run_one):
        worked += 1
        assert worked < 1000
    return worked


def run_removals_to_the_end(client: Any, databases: Any) -> int:
    """Both deletes of every removal: the one at once, and the one after the last late write could land."""
    return run_removals(client, databases) + run_removals(client, databases, later=timedelta(hours=2))
