"""An in-memory vector database behind any-vector's interface, for the vector store routes' tests.

The opener hands every request a client over one shared state, so a test reads
what the routes did to "the tenant's database" and can make it fail.
"""

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from any_vector import (
    And,
    AnyVector,
    Capability,
    CollectionInfo,
    DimensionMismatchError,
    Distance,
    Eq,
    Filter,
    Hit,
    NotFoundError,
    Point,
    ProviderError,
    ProviderMetadata,
    ProviderTimeoutError,
    Record,
)
from gateway.services.vector_stores import ResolvedDatabase


@dataclass
class FakeState:
    collections: dict[str, dict[str, Point]] = field(default_factory=dict)
    dimensions: dict[str, int] = field(default_factory=dict)
    capabilities: frozenset[Capability] = frozenset(Capability)
    unreachable: bool = False
    opened: list[ResolvedDatabase] = field(default_factory=list)
    deleted_by_id: list[list[str]] = field(default_factory=list)
    # Runs once a collection is created, so a test can act inside the window before the store's row is written.
    after_create: Callable[[], None] | None = None
    # How many collections were created, counting a create that found one already there.
    creates: int = 0
    # How many of the next upserts fail as an unreachable database would, writing nothing.
    failing_upserts: int = 0
    # How many of the next upserts write the first half of their points, then fail.
    partial_upserts: int = 0
    # How many of the next upserts write every point but are not confirmed, as a timeout after the write.
    unconfirmed_upserts: int = 0
    # Every upsert call, landed or not.
    upserts: int = 0
    # Raised by the next upsert, once, before it writes anything.
    upsert_error: Exception | None = None
    # Runs, and is awaited when it returns an awaitable, before each upsert writes: a slow write.
    before_upsert: Callable[[], None | Awaitable[None]] | None = None
    # Runs, and is awaited when it returns an awaitable, before each delete: a stalled or interleaved cleanup.
    before_delete: Callable[[], None | Awaitable[None]] | None = None


class FakeVectorDatabase(AnyVector):
    METADATA: ClassVar[ProviderMetadata] = ProviderMetadata(
        name="fake",
        description="In-memory test database",
        doc_url="https://example.com",
        requires_api_key=False,
        tier="test",
        capabilities=frozenset(Capability),
    )

    def __init__(self, state: FakeState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._state = state

    def _reach(self) -> None:
        if self._state.unreachable:
            raise ProviderError("fake", None, "network")

    def _collection(self, name: str) -> dict[str, Point]:
        self._reach()
        if name not in self._state.collections:
            raise NotFoundError("fake", 404)
        return self._state.collections[name]

    async def _discover_capabilities(self) -> frozenset[Capability]:
        self._reach()
        return self._state.capabilities

    async def _create_collection(
        self, name: str, dimension: int, distance: Distance, keyword_language: str | None, indexed_keys: list[str]
    ) -> CollectionInfo:
        self._reach()
        existing = self._state.dimensions.get(name)
        if existing is not None and existing != dimension:
            # As any-vector does when the collection is already there with another shape.
            raise DimensionMismatchError("fake", None, expected=existing, actual=dimension)
        self._state.creates += 1
        self._state.collections.setdefault(name, {})
        self._state.dimensions[name] = dimension
        if self._state.after_create is not None:
            self._state.after_create()
        return CollectionInfo(name=name, dimension=dimension, distance=distance, count=0)

    async def _describe_collection(self, name: str) -> CollectionInfo:
        points = self._collection(name)
        return CollectionInfo(
            name=name, dimension=self._state.dimensions[name], distance=Distance.COSINE, count=len(points)
        )

    async def _drop_collection(self, name: str) -> bool:
        self._reach()
        self._state.dimensions.pop(name, None)
        return self._state.collections.pop(name, None) is not None

    async def _upsert(self, collection: str, points: list[Point]) -> None:
        stored = self._collection(collection)
        self._state.upserts += 1
        if self._state.upsert_error is not None:
            error, self._state.upsert_error = self._state.upsert_error, None
            raise error
        if self._state.before_upsert is not None:
            waiting = self._state.before_upsert()
            if inspect.isawaitable(waiting):
                await waiting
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
        await self._before_delete()
        stored = self._collection(collection)
        self._state.deleted_by_id.append(list(ids))
        for point_id in ids:
            stored.pop(point_id, None)

    async def _delete_where(self, collection: str, filter: Filter) -> None:
        await self._before_delete()
        stored = self._collection(collection)
        clauses = filter.clauses if isinstance(filter, And) else [filter]
        assert all(isinstance(clause, Eq) for clause in clauses)
        for point_id in [
            i
            for i, p in stored.items()
            if all(p.metadata.get(c.key) == c.value for c in clauses)  # type: ignore[union-attr]
        ]:
            del stored[point_id]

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
