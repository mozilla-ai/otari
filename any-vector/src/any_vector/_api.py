"""The provider interface."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from types import TracebackType
from typing import Any, ClassVar, Self

import httpx
from pydantic import TypeAdapter

from any_vector import _registry
from any_vector._errors import CapabilityNotSupportedError, MissingSettingError
from any_vector._http import ProviderHttp, is_web_url
from any_vector._types import (
    Capability,
    CollectionInfo,
    Distance,
    Filter,
    Hit,
    Point,
    ProviderMetadata,
    Record,
    RecordId,
    check_collection,
    check_key,
)

DEFAULT_TIMEOUT = 30.0
"""Seconds per request when the caller names no timeout."""

_FILTER: TypeAdapter[Filter] = TypeAdapter(Filter)
_IDS: TypeAdapter[list[RecordId]] = TypeAdapter(list[RecordId])


def _ids(ids: Sequence[str]) -> list[str]:
    """The ids, each held to the rules of ``Point.id``, without repeats and in order."""
    if isinstance(ids, str):
        raise ValueError("ids is a list of ids, not one id")
    return list(dict.fromkeys(_IDS.validate_python(list(ids))))


def _limit(limit: int) -> int:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a whole number of at least 1")
    return limit


def _query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be text that is not blank")
    return query


def _vector(vector: Sequence[float]) -> list[float]:
    # Validated through Point, so a query vector is held to the same rules as a stored one.
    return Point(id="query", vector=list(vector)).vector


class AnyVector(ABC):
    """A vector database. Build one with ``AnyVector.create``.

    Every provider serves collections, upsert, vector search, fetch, delete by
    id and count. Keyword search, hybrid search, delete by filter and count by
    filter are capabilities: the public calls validate their arguments, then
    check the capability and raise ``CapabilityNotSupportedError`` before
    sending anything else. The check asks the server once, on a provider built
    without ``capabilities``. A provider implements the underscored calls,
    which receive validated arguments.
    """

    METADATA: ClassVar[ProviderMetadata]

    def __init__(
        self,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        client: httpx.AsyncClient | None = None,
        capabilities: Iterable[Capability | str] | None = None,
    ) -> None:
        name = self.METADATA.name
        if not api_base:
            raise MissingSettingError(name, "api_base")
        if not is_web_url(api_base):
            raise ValueError("api_base must be an http or https URL with a host")
        if self.METADATA.requires_api_key and not api_key:
            raise MissingSettingError(name, "api_key")
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key or None
        self._declared = None if capabilities is None else frozenset(Capability(c) for c in capabilities)
        self._http = ProviderHttp(name, client, timeout)

    @classmethod
    def create(cls, provider: str, **kwargs: Any) -> "AnyVector":
        """Build a provider by name.

        Takes ``api_base`` (the database's URL, required; never read from the
        environment, so a host that hands over a tenant's settings cannot end
        up on its own database), ``api_key``, ``timeout`` in seconds per
        request, ``client`` (an ``httpx.AsyncClient`` the caller owns, never
        closed or reconfigured), and ``capabilities`` (what the host takes the
        provider to declare, such as what a connection test found, instead of
        asking the server).
        """
        return _registry.create(provider, **kwargs)

    @classmethod
    def get_supported_providers(cls) -> list[str]:
        """Return the names of every provider this package serves."""
        return _registry.get_supported_providers()

    @classmethod
    def get_provider_class(cls, provider: str) -> type["AnyVector"]:
        """Return a provider's class without building it."""
        return _registry.get_provider_class(provider)

    @classmethod
    def get_provider_metadata(cls, provider: str) -> ProviderMetadata:
        """Return a provider's metadata."""
        return _registry.get_provider_metadata(provider)

    @property
    def metadata(self) -> ProviderMetadata:
        return self.METADATA

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the client the provider opened, if it opened one."""
        await self._http.aclose()

    def __repr__(self) -> str:
        # The key and the base URL stay out: either can be a secret.
        return f"<{type(self).__name__} provider={self.METADATA.name!r}>"

    # Capabilities.

    async def capabilities(self) -> frozenset[Capability]:
        """What the provider declares: the host's ``capabilities`` if given, else what the server said once asked."""
        if self._declared is None:
            self._declared = await self._discover_capabilities()
        return self._declared

    async def probe(self) -> frozenset[Capability]:
        """Ask the server what it supports now, whatever was cached or given, and keep the answer.

        It is the connection test: it raises ``AuthenticationError`` for a refused
        key and ``ProviderError`` when the server does not answer.
        """
        self._declared = await self._discover_capabilities()
        return self._declared

    async def _require(self, capability: Capability) -> None:
        if capability not in await self.capabilities():
            raise CapabilityNotSupportedError(self.METADATA.name, capability.value)

    # Collections.

    async def create_collection(
        self,
        name: str,
        *,
        dimension: int,
        distance: Distance = Distance.COSINE,
        keyword_language: str | None = None,
        indexed_keys: Sequence[str] = (),
    ) -> CollectionInfo:
        """Create a collection, or return it when it exists with this dimension and distance.

        One that exists with another dimension raises ``DimensionMismatchError``,
        and one with this dimension but another distance raises
        ``DistanceMismatchError``. ``keyword_language`` (such as ``english``)
        sets stemming and stop words for keyword search, where the provider
        supports it; ``None`` leaves words as written. ``indexed_keys`` names
        string metadata keys the database should index for filtering, where it
        has such indexes.
        """
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 1:
            raise ValueError("dimension must be a whole number of at least 1")
        if dimension > self.METADATA.max_dimension:
            raise ValueError(f"{self.METADATA.name} holds vectors of at most {self.METADATA.max_dimension} dimensions")
        if keyword_language is not None and not (keyword_language.isascii() and keyword_language.isalpha()):
            raise ValueError("keyword_language is a language name such as english")
        return await self._create_collection(
            check_collection(name),
            dimension,
            Distance(distance),
            keyword_language.lower() if keyword_language else None,
            [check_key(key) for key in indexed_keys],
        )

    async def ensure_indexes(self, name: str, keys: Sequence[str]) -> None:
        """Index these string metadata keys for filtering on a collection that exists, those it already indexes aside.

        For a collection created before a key was filtered on: a database may
        refuse a filter on a key it does not index. Raises ``NotFoundError``
        when the collection does not exist, and never creates it. Where the
        database has no such indexes it changes nothing.
        """
        await self._ensure_indexes(check_collection(name), [check_key(key) for key in keys])

    async def describe_collection(self, name: str) -> CollectionInfo:
        """A collection's dimension, distance and record count. Raises ``NotFoundError`` when it does not exist."""
        return await self._describe_collection(check_collection(name))

    async def drop_collection(self, name: str) -> bool:
        """Delete a collection and every record in it. Returns whether it existed."""
        return await self._drop_collection(check_collection(name))

    # Records.

    async def upsert(self, collection: str, points: Sequence[Point]) -> None:
        """Write records, replacing any with the same id. The write is visible to the next call.

        A large write goes in batches, so a failure part way leaves the earlier
        batches written, and a timeout can report a failure for a write the
        database applied. Retrying the whole call is safe: writing the same
        records again leaves the same result.
        """
        # A Point is validated again too: its metadata dict may have been changed since it was built.
        points = [Point.model_validate(point) for point in points]
        if points:
            await self._upsert(check_collection(collection), points)

    async def fetch(self, collection: str, ids: Sequence[str]) -> list[Record]:
        """The records with these ids, in the order asked; an id with no record is left out."""
        ids = _ids(ids)
        if not ids:
            return []
        return await self._fetch(check_collection(collection), ids)

    async def delete(self, collection: str, ids: Sequence[str]) -> None:
        """Delete records by id. An id with no record is not an error."""
        ids = _ids(ids)
        if ids:
            await self._delete(check_collection(collection), ids)

    async def delete_where(self, collection: str, filter: Filter) -> None:
        """Delete every record that matches ``filter``, such as every chunk of one file."""
        name, valid = check_collection(collection), _FILTER.validate_python(filter)
        await self._require(Capability.DELETE_BY_FILTER)
        await self._delete_where(name, valid)

    async def count(self, collection: str, filter: Filter | None = None) -> int:
        """How many records the collection holds, or how many match ``filter``. Exact, not estimated."""
        name = check_collection(collection)
        if filter is not None:
            filter = _FILTER.validate_python(filter)
            await self._require(Capability.COUNT_BY_FILTER)
        return await self._count(name, filter)

    # Search.

    async def search(
        self, collection: str, vector: Sequence[float], *, limit: int, filter: Filter | None = None
    ) -> list[Hit]:
        """The records nearest ``vector``, best first, at most ``limit``; an empty list when none match."""
        valid = None if filter is None else _FILTER.validate_python(filter)
        hits = await self._search(check_collection(collection), _vector(vector), _limit(limit), valid)
        return hits[:limit]

    async def keyword_search(
        self, collection: str, query: str, *, limit: int, filter: Filter | None = None
    ) -> list[Hit]:
        """The records whose text best matches ``query`` by keyword (BM25 or the database's own), best first."""
        name, query, limit = check_collection(collection), _query(query), _limit(limit)
        valid = None if filter is None else _FILTER.validate_python(filter)
        await self._require(Capability.KEYWORD_SEARCH)
        hits = await self._keyword_search(name, query, limit, valid)
        return hits[:limit]

    async def hybrid_search(
        self,
        collection: str,
        vector: Sequence[float],
        query: str,
        *,
        limit: int,
        filter: Filter | None = None,
    ) -> list[Hit]:
        """Vector and keyword search fused on the server, best first.

        The score is the fusion's (reciprocal rank fusion where the provider
        uses it), so it orders hits but is not a similarity: do not compare
        it with a vector search's score or hold it to the same threshold.
        """
        name, valid_vector = check_collection(collection), _vector(vector)
        query, limit = _query(query), _limit(limit)
        valid = None if filter is None else _FILTER.validate_python(filter)
        await self._require(Capability.HYBRID_SEARCH)
        hits = await self._hybrid_search(name, valid_vector, query, limit, valid)
        return hits[:limit]

    # What a provider implements.

    @abstractmethod
    async def _discover_capabilities(self) -> frozenset[Capability]: ...

    @abstractmethod
    async def _create_collection(
        self,
        name: str,
        dimension: int,
        distance: Distance,
        keyword_language: str | None,
        indexed_keys: list[str],
    ) -> CollectionInfo: ...

    @abstractmethod
    async def _ensure_indexes(self, name: str, keys: list[str]) -> None: ...

    @abstractmethod
    async def _describe_collection(self, name: str) -> CollectionInfo: ...

    @abstractmethod
    async def _drop_collection(self, name: str) -> bool: ...

    @abstractmethod
    async def _upsert(self, collection: str, points: list[Point]) -> None: ...

    @abstractmethod
    async def _fetch(self, collection: str, ids: list[str]) -> list[Record]: ...

    @abstractmethod
    async def _delete(self, collection: str, ids: list[str]) -> None: ...

    @abstractmethod
    async def _delete_where(self, collection: str, filter: Filter) -> None: ...

    @abstractmethod
    async def _count(self, collection: str, filter: Filter | None) -> int: ...

    @abstractmethod
    async def _search(self, collection: str, vector: list[float], limit: int, filter: Filter | None) -> list[Hit]: ...

    @abstractmethod
    async def _keyword_search(self, collection: str, query: str, limit: int, filter: Filter | None) -> list[Hit]: ...

    @abstractmethod
    async def _hybrid_search(
        self, collection: str, vector: list[float], query: str, limit: int, filter: Filter | None
    ) -> list[Hit]: ...
