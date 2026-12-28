import re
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
from any_vector.postgres import PostgresPools

DEFAULT_TIMEOUT = 30.0
"""Seconds per request when the caller names no timeout."""

DEFAULT_LABEL = "any-vector"
_LABEL = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
_MAX_LABEL = 16

_FILTER: TypeAdapter[Filter] = TypeAdapter(Filter)
_IDS: TypeAdapter[list[RecordId]] = TypeAdapter(list[RecordId])


def _ids(ids: Sequence[str]) -> list[str]:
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
    return Point(id="query", vector=list(vector)).vector


class AnyVector(ABC):
    METADATA: ClassVar[ProviderMetadata]

    def __init__(
        self,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        client: httpx.AsyncClient | PostgresPools | None = None,
        capabilities: Iterable[Capability | str] | None = None,
        ca_certificate: str | None = None,
        region: str | None = None,
        label: str = DEFAULT_LABEL,
    ) -> None:
        name = self.METADATA.name
        api_base = api_base or self.METADATA.default_api_base
        if not api_base:
            raise MissingSettingError(name, "api_base")
        self._api_base = self._checked_address(api_base)
        if self.METADATA.requires_api_key and not api_key:
            raise MissingSettingError(name, "api_key")
        if len(label) > _MAX_LABEL or not _LABEL.fullmatch(label):
            raise ValueError(f"label is at most {_MAX_LABEL} lowercase letters, digits and hyphens")
        self._label = label
        self._region = None if region is None else self.check_region(region)
        self._api_key = api_key or None
        self._timeout = timeout
        self._declared = None if capabilities is None else frozenset(Capability(c) for c in capabilities)
        self._connect(client, ca_certificate)

    def _checked_address(self, api_base: str) -> str:
        if not is_web_url(api_base):
            raise ValueError("api_base must be an http or https URL with a host")
        return api_base.rstrip("/")

    def _connect(self, client: httpx.AsyncClient | PostgresPools | None, ca_certificate: str | None) -> None:
        if isinstance(client, PostgresPools):
            raise ValueError(f"{self.METADATA.name} is reached over HTTP, not through PostgresPools")
        if ca_certificate is not None:
            raise ValueError(f"{self.METADATA.name} takes no ca_certificate; give the client one")
        self._http = ProviderHttp(self.METADATA.name, client, self._timeout)

    @classmethod
    def create(cls, provider: str, **kwargs: Any) -> "AnyVector":
        """``api_base`` is never read from the environment, so a host handing over a tenant's
        settings cannot end up on its own database.
        """
        return _registry.create(provider, **kwargs)

    @classmethod
    def get_supported_providers(cls) -> list[str]:
        return _registry.get_supported_providers()

    @classmethod
    def get_provider_class(cls, provider: str) -> type["AnyVector"]:
        return _registry.get_provider_class(provider)

    @classmethod
    def get_provider_metadata(cls, provider: str) -> ProviderMetadata:
        return _registry.get_provider_metadata(provider)

    @classmethod
    def check_region(cls, region: str) -> str:
        """The region, or a ``ValueError`` for one no database of this provider could be in."""
        raise ValueError(f"{cls.METADATA.name} takes no region")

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
        await self._http.aclose()

    def __repr__(self) -> str:
        # The key and the base URL stay out: either can be a secret.
        return f"<{type(self).__name__} provider={self.METADATA.name!r}>"

    async def capabilities(self) -> frozenset[Capability]:
        if self._declared is None:
            self._declared = await self._discover_capabilities()
        return self._declared

    async def probe(self) -> frozenset[Capability]:
        self._declared = await self._discover_capabilities()
        return self._declared

    async def _require(self, capability: Capability) -> None:
        if capability not in await self.capabilities():
            raise CapabilityNotSupportedError(self.METADATA.name, capability.value)

    async def create_collection(
        self,
        name: str,
        *,
        dimension: int,
        distance: Distance = Distance.COSINE,
        keyword_language: str | None = None,
        indexed_keys: Sequence[str] = (),
    ) -> CollectionInfo:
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
        await self._ensure_indexes(check_collection(name), [check_key(key) for key in keys])

    async def describe_collection(self, name: str) -> CollectionInfo:
        return await self._describe_collection(check_collection(name))

    async def drop_collection(self, name: str) -> bool:
        return await self._drop_collection(check_collection(name))

    async def upsert(self, collection: str, points: Sequence[Point]) -> str | None:
        """A timeout can report failure for a write the database applied; retrying the whole call is
        safe.

        Returns a marker for ``is_searchable`` where reads lag writes, and None where the next read
        sees the write. ``delete`` and ``delete_where`` do the same.
        """
        points = [Point.model_validate(point) for point in points]
        return await self._upsert(check_collection(collection), points) if points else None

    async def is_searchable(self, collection: str, marker: str) -> bool:
        """Whether searches now see the write ``marker`` came from, and every earlier one to the collection."""
        return await self._is_searchable(check_collection(collection), marker)

    async def fetch(self, collection: str, ids: Sequence[str]) -> list[Record]:
        ids = _ids(ids)
        if not ids:
            return []
        return await self._fetch(check_collection(collection), ids)

    async def delete(self, collection: str, ids: Sequence[str]) -> str | None:
        ids = _ids(ids)
        return await self._delete(check_collection(collection), ids) if ids else None

    async def delete_where(self, collection: str, filter: Filter) -> str | None:
        name, valid = check_collection(collection), _FILTER.validate_python(filter)
        await self._require(Capability.DELETE_BY_FILTER)
        return await self._delete_where(name, valid)

    async def count(self, collection: str, filter: Filter | None = None) -> int:
        name = check_collection(collection)
        if filter is not None:
            filter = _FILTER.validate_python(filter)
            await self._require(Capability.COUNT_BY_FILTER)
        return await self._count(name, filter)

    async def search(
        self, collection: str, vector: Sequence[float], *, limit: int, filter: Filter | None = None
    ) -> list[Hit]:
        valid = None if filter is None else _FILTER.validate_python(filter)
        hits = await self._search(check_collection(collection), _vector(vector), _limit(limit), valid)
        return hits[:limit]

    async def keyword_search(
        self, collection: str, query: str, *, limit: int, filter: Filter | None = None
    ) -> list[Hit]:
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
        name, valid_vector = check_collection(collection), _vector(vector)
        query, limit = _query(query), _limit(limit)
        valid = None if filter is None else _FILTER.validate_python(filter)
        await self._require(Capability.HYBRID_SEARCH)
        hits = await self._hybrid_search(name, valid_vector, query, limit, valid)
        return hits[:limit]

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
    async def _upsert(self, collection: str, points: list[Point]) -> str | None: ...

    async def _is_searchable(self, collection: str, marker: str) -> bool:
        return True

    @abstractmethod
    async def _fetch(self, collection: str, ids: list[str]) -> list[Record]: ...

    @abstractmethod
    async def _delete(self, collection: str, ids: list[str]) -> str | None: ...

    @abstractmethod
    async def _delete_where(self, collection: str, filter: Filter) -> str | None: ...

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
