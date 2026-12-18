"""Qdrant, over its REST API, which is the same on Qdrant Cloud and a self-hosted server.

The key travels in the ``api-key`` header. Every write waits for the server to
apply it (``wait=true``), so the next call reads it on a single node, and an
answer that does not say ``completed`` (``acknowledged``, or ``wait_timeout``
when the server stopped waiting) raises ``WriteNotConfirmedError``. On a
cluster that replicates a collection, Qdrant reads one replica by default and
``wait`` names no replica count, so a read right after a write can reach a
replica that has not applied it yet; setting the collection's
``write_consistency_factor`` to its ``replication_factor`` is the operator's
lever for that, and this adapter sets neither.

**Ids.** Qdrant takes only unsigned integers and UUIDs, so every id, a UUID
included, is stored under the UUIDv5 of itself, and the id as written is kept
in the payload under ``_id`` and is what a hit or a record returns. Mapping
every id the same way is what keeps upsert, fetch and delete pointing at one
record: no id can name the point another id is stored under.

**Payload.** A point's payload is ``{"_id": ..., "text": ..., "metadata": {...}}``,
so a filter on metadata key ``k`` reads ``metadata.k``.

**Scores.** Cosine and dot are similarities, higher is better, and come back as
Qdrant sends them. Euclidean comes back from Qdrant as a distance, lower is
better, and is returned as ``1 / (1 + distance)``. Which one a collection
uses is read and kept for ``DISTANCE_LIFETIME`` seconds, and checked against
every answer: Qdrant orders a distance lowest first and never below zero, a
similarity highest first, so an answer that disagrees with the kept distance
makes the adapter read it again. What that check cannot see is a collection
dropped and created again under the same name with the other kind of distance
by another client, answering a search with one hit or with equal scores: that
hit's score can be converted as the old distance would be, but only until the
kept distance expires, ``probe`` runs, or this client describes or creates the
collection.

**Keyword and hybrid search** need Qdrant v1.20 or later, which scores a
full-text payload index with BM25: the client sends plain text, the server
tokenizes and scores. ``probe`` reads the server's version from ``GET /`` and
declares neither capability below v1.20. ``create_collection`` builds that
index on ``text`` when the server can score it, and repairs one that does not
score, such as one made by another tool or before the server was upgraded:
Qdrant replaces an index in place when it is put again with another schema. It
does not rebuild an index made for another ``keyword_language``, scored or not;
that raises
``KeywordIndexError``, so a stemming choice is never changed by a caller that
forgot it. A keyword or hybrid search on a collection without a scoring index
raises ``KeywordIndexError`` too, not a bare ``bad_request``. Hybrid search
prefetches both and fuses them with reciprocal rank fusion on the server (the
Query API, v1.10).

A failure is an HTTP status with ``{"status": {"error": "..."}}``. The message
can quote a collection name or a request, so only a vector dimension error is
read from it, for its two numbers; the rest becomes a tag by status. A 404 is
a missing collection only when it is Qdrant's own answer naming the collection
the request was for (v1.19 and v1.20 answer a points request on a missing one
with ``Not found: Collection `<name>` doesn't exist!``, and dropping one with
200 ``false``). Any other 404, such as a reverse proxy's or a route the server
does not have, is ``invalid_response``, so a caller never takes a request
that did not reach the collection for proof that the collection is gone.

API: https://api.qdrant.tech/api-reference.
"""

import math
import re
import time
import uuid
from typing import Any

import httpx
from pydantic import ValidationError

from any_vector._api import AnyVector
from any_vector._errors import (
    AuthenticationError,
    DimensionMismatchError,
    DistanceMismatchError,
    KeywordIndexError,
    NotFoundError,
    ProviderError,
    WriteNotConfirmedError,
)
from any_vector._types import (
    And,
    Capability,
    CollectionInfo,
    Distance,
    Eq,
    Filter,
    Hit,
    In,
    MetadataValue,
    Or,
    Point,
    ProviderMetadata,
    Record,
)

NAME = "qdrant"

KEYWORD_SINCE = (1, 20)
"""The first Qdrant version that scores a full-text index with BM25."""

TEXT_FIELD = "text"
UPSERT_BATCH = 256
# What Qdrant validates a collection's vector size against.
MAX_DIMENSION = 65_536
# How many candidates each side of a hybrid search contributes to the fusion, per hit asked for.
PREFETCH_FACTOR = 4
PREFETCH_MIN = 20

DISTANCE_LIFETIME = 30.0
"""Seconds a collection's distance is kept before the next search reads it again."""

# Read through the module so a test can move time forward.
_clock = time.monotonic

# A fixed namespace, so the same id maps to the same point from every client.
ID_NAMESPACE = uuid.UUID("6f3d1c5e-7a1b-5b8e-9c2d-4e0f1a2b3c4d")

_DISTANCES = {Distance.COSINE: "Cosine", Distance.DOT: "Dot", Distance.EUCLIDEAN: "Euclid"}
_FROM_QDRANT = {value: key for key, value in _DISTANCES.items()}
_VERSION = re.compile(r"(\d+)\.(\d+)")
_DIMENSION = re.compile(r"expected dim: (\d+), got (\d+)")
# Qdrant's own answer for a collection that does not exist, and the collection a request path is about.
_MISSING_COLLECTION = re.compile(r"Not found: Collection `(.+)` doesn't exist!")
_COLLECTION_PATH = re.compile(r"/collections/([^/]+)")
# What Qdrant 1.20 answers a text query on a field with no text index, or with one that does not score.
_NO_KEYWORD_INDEX = re.compile(r"needs a text index|does not score")
_LANGUAGE = re.compile(r"[a-z]{1,32}")
# What a write answers with ``wait=true`` besides ``completed``; any other answer is reported as unrecognized.
_UNCONFIRMED = frozenset({"acknowledged", "wait_timeout"})


def point_id(id: str) -> str:
    """The Qdrant point id an any_vector id is stored under: the UUIDv5 of it, whatever it is."""
    return str(uuid.uuid5(ID_NAMESPACE, id))


def parse_version(version: Any) -> tuple[int, int] | None:
    """``(major, minor)`` from a version string such as ``1.20.3``, or ``None`` when it is not one."""
    match = _VERSION.match(version) if isinstance(version, str) else None
    return (int(match.group(1)), int(match.group(2))) if match else None


def to_qdrant_filter(filter: Filter) -> dict[str, Any]:
    """The Qdrant filter object for an any_vector filter."""
    condition = _condition(filter)
    return condition if isinstance(filter, And | Or) else {"must": [condition]}


def _condition(filter: Filter) -> dict[str, Any]:
    match filter:
        case Eq(key=key, value=value):
            return {"key": f"metadata.{key}", "match": {"value": value}}
        case In(key=key, values=values):
            return {"key": f"metadata.{key}", "match": {"any": list(values)}}
        case And(clauses=clauses):
            return {"must": [_condition(clause) for clause in clauses]}
        case Or(clauses=clauses):
            return {"should": [_condition(clause) for clause in clauses]}
    raise TypeError("not a filter")  # pragma: no cover


class QdrantProvider(AnyVector):
    METADATA = ProviderMetadata(
        name=NAME,
        description="Qdrant, on Qdrant Cloud or self-hosted, over its REST API.",
        doc_url="https://api.qdrant.tech/api-reference",
        requires_api_key=False,
        tier="production",
        capabilities=frozenset(Capability),
        max_dimension=MAX_DIMENSION,
        upsert_batch=UPSERT_BATCH,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Each collection's distance and when it was read, to turn a Euclidean distance into a score.
        self._distances: dict[str, tuple[Distance, float]] = {}

    # Plumbing.

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["api-key"] = self._api_key
        return headers

    async def _call(self, method: str, path: str, *, json: Any = None, params: Any = None) -> Any:
        """Send one request and return the ``result`` of its answer, or raise the error it signaled."""
        response = await self._http.request(
            method, f"{self._api_base}{path}", json=json, params=params, headers=self._headers()
        )
        body = _json(response)
        if response.status_code >= 400:
            target = _COLLECTION_PATH.match(path)
            raise _error(response, body, collection=None if target is None else target.group(1))
        if not isinstance(body, dict) or "result" not in body:
            raise ProviderError(NAME, response.status_code, "invalid_response")
        return body["result"]

    async def _write(self, method: str, path: str, *, json: Any) -> None:
        """Send a write that waits for the server, and raise unless the server says it applied it."""
        result = await self._call(method, path, json=json, params={"wait": "true"})
        state = result.get("status") if isinstance(result, dict) else None
        if state != "completed":
            raise WriteNotConfirmedError(NAME, state if isinstance(state, str) and state in _UNCONFIRMED else None)

    async def _discover_capabilities(self) -> frozenset[Capability]:
        self._distances.clear()
        response = await self._http.request("GET", f"{self._api_base}/", headers=self._headers())
        body = _json(response)
        if response.status_code >= 400:
            raise _error(response, body)
        version = parse_version(body.get("version") if isinstance(body, dict) else None)
        # GET / answers without a key on some deployments, so the key is proved on a call that needs one.
        await self._call("GET", "/collections")
        declared = {Capability.DELETE_BY_FILTER, Capability.COUNT_BY_FILTER}
        if version is not None and version >= KEYWORD_SINCE:
            declared |= {Capability.KEYWORD_SEARCH, Capability.HYBRID_SEARCH}
        return frozenset(declared)

    # Collections.

    async def _create_collection(
        self,
        name: str,
        dimension: int,
        distance: Distance,
        keyword_language: str | None,
        indexed_keys: list[str],
    ) -> CollectionInfo:
        try:
            info = await self._collection_info(name)
        except NotFoundError:
            info = None
        if info is None:
            body = {"vectors": {"size": dimension, "distance": _DISTANCES[distance]}}
            try:
                await self._call("PUT", f"/collections/{name}", json=body)
            except ProviderError as exc:
                # Another caller may have created it in between (409, or 400 on older servers):
                # then it is compared below like any existing one.
                if exc.status not in (400, 409):
                    raise
                try:
                    await self._collection_info(name)
                except NotFoundError:
                    raise exc from None
            info = await self._collection_info(name)
        found_dimension, found_distance, schema = info
        if found_dimension != dimension:
            raise DimensionMismatchError(NAME, None, expected=found_dimension, actual=dimension)
        if found_distance != distance:
            raise DistanceMismatchError(NAME, expected=found_distance.value, actual=distance.value)
        if Capability.KEYWORD_SEARCH in await self.capabilities():
            await self._ensure_keyword_index(name, schema.get(TEXT_FIELD), keyword_language)
        await self._index_missing(name, schema, indexed_keys)
        return CollectionInfo(name=name, dimension=dimension, distance=distance, count=await self._count(name, None))

    async def _ensure_indexes(self, name: str, keys: list[str]) -> None:
        # In strict mode Qdrant refuses a filter on a field with no index, a delete's included.
        _, _, schema = await self._collection_info(name)
        await self._index_missing(name, schema, keys)

    async def _index_missing(self, name: str, schema: dict[str, Any], keys: list[str]) -> None:
        for key in keys:
            if f"metadata.{key}" not in schema:
                await self._create_index(name, f"metadata.{key}", "keyword")

    async def _ensure_keyword_index(self, collection: str, index: Any, language: str | None) -> None:
        """Build the BM25 index on ``text``, or repair one that does not score; refuse one for another language."""
        params = index.get("params") if isinstance(index, dict) else None
        if isinstance(params, dict) and params.get("type") == "text":
            found, scored = _index_language(params), bool(params.get("scoring"))
            # An index that does not score is rebuilt anyway, so it may gain a language; it never loses or
            # changes the one it has.
            if found != language and (scored or found is not None):
                raise KeywordIndexError(NAME, None, "keyword_language_mismatch", found=found, asked=language)
            if scored:
                return
        await self._create_index(collection, TEXT_FIELD, _text_index(language))
        # A server that does not know BM25 scoring accepts the option and drops it, so check what it kept.
        _, _, schema = await self._collection_info(collection)
        kept = schema.get(TEXT_FIELD)
        kept_params = kept.get("params") if isinstance(kept, dict) else None
        if not (isinstance(kept_params, dict) and kept_params.get("scoring")):
            raise KeywordIndexError(NAME, None, "keyword_index_unscored")

    async def _create_index(self, collection: str, field: str, schema: Any) -> None:
        body = {"field_name": field, "field_schema": schema}
        await self._write("PUT", f"/collections/{collection}/index", json=body)

    async def _collection_info(self, name: str) -> tuple[int, Distance, dict[str, Any]]:
        """The collection's dimension, distance and payload index schema."""
        result = await self._call("GET", f"/collections/{name}")
        try:
            vectors = result["config"]["params"]["vectors"]
            size, distance = vectors["size"], _FROM_QDRANT[vectors["distance"]]
        except (KeyError, TypeError):
            # Named vectors, a distance this library does not serve, or a shape it does not know.
            raise ProviderError(NAME, 200, "unsupported_collection") from None
        if not isinstance(size, int):
            raise ProviderError(NAME, 200, "unsupported_collection")
        self._distances[name] = (distance, _clock())
        schema = result.get("payload_schema")
        return size, distance, schema if isinstance(schema, dict) else {}

    async def _describe_collection(self, name: str) -> CollectionInfo:
        dimension, distance, _ = await self._collection_info(name)
        return CollectionInfo(name=name, dimension=dimension, distance=distance, count=await self._count(name, None))

    async def _drop_collection(self, name: str) -> bool:
        self._distances.pop(name, None)
        try:
            result = await self._call("DELETE", f"/collections/{name}")
        except NotFoundError:
            return False
        # Only a boolean says whether it dropped one; anything else cannot be read as "did not exist".
        if not isinstance(result, bool):
            raise ProviderError(NAME, 200, "invalid_response")
        return result

    # Records.

    async def _upsert(self, collection: str, points: list[Point]) -> None:
        for start in range(0, len(points), UPSERT_BATCH):
            batch = [
                {
                    "id": point_id(point.id),
                    "vector": point.vector,
                    "payload": {"_id": point.id, TEXT_FIELD: point.text, "metadata": point.metadata},
                }
                for point in points[start : start + UPSERT_BATCH]
            ]
            await self._write("PUT", f"/collections/{collection}/points", json={"points": batch})

    async def _fetch(self, collection: str, ids: list[str]) -> list[Record]:
        body = {"ids": [point_id(id) for id in ids], "with_payload": True, "with_vector": True}
        result = await self._call("POST", f"/collections/{collection}/points", json=body)
        if not isinstance(result, list):
            raise ProviderError(NAME, 200, "unexpected_response")
        records: dict[str, Record] = {}
        for item in result:
            id, text, metadata = _payload(item)
            vector = item.get("vector")
            records[id] = _model(Record, id=id, text=text, metadata=metadata, vector=vector)
        return [records[id] for id in ids if id in records]

    async def _delete(self, collection: str, ids: list[str]) -> None:
        body = {"points": [point_id(id) for id in ids]}
        await self._write("POST", f"/collections/{collection}/points/delete", json=body)

    async def _delete_where(self, collection: str, filter: Filter) -> None:
        body = {"filter": to_qdrant_filter(filter)}
        await self._write("POST", f"/collections/{collection}/points/delete", json=body)

    async def _count(self, collection: str, filter: Filter | None) -> int:
        body: dict[str, Any] = {"exact": True}
        if filter is not None:
            body["filter"] = to_qdrant_filter(filter)
        result = await self._call("POST", f"/collections/{collection}/points/count", json=body)
        count = result.get("count") if isinstance(result, dict) else None
        if not isinstance(count, int):
            raise ProviderError(NAME, 200, "unexpected_response")
        return count

    # Search.

    async def _query(self, collection: str, body: dict[str, Any], filter: Filter | None) -> list[Hit]:
        body = {**body, "with_payload": True, "with_vector": False}
        if filter is not None:
            body["filter"] = to_qdrant_filter(filter)
        try:
            result = await self._call("POST", f"/collections/{collection}/points/query", json=body)
        except _KeywordQueryRefused:
            raise KeywordIndexError(NAME, 400, "keyword_index_missing") from None
        points = result.get("points") if isinstance(result, dict) else None
        if not isinstance(points, list):
            raise ProviderError(NAME, 200, "unexpected_response")
        return [_hit(point) for point in points]

    async def _search(self, collection: str, vector: list[float], limit: int, filter: Filter | None) -> list[Hit]:
        hits = await self._query(collection, {"query": vector, "limit": limit}, filter)
        if not hits:
            return hits
        scores = [hit.score for hit in hits]
        kept = self._distances.get(collection)
        distance = kept[0] if kept and _clock() - kept[1] < DISTANCE_LIFETIME else None
        if distance is None or not _ordered_as(distance, scores):
            _, distance, _ = await self._collection_info(collection)
            if not _ordered_as(distance, scores):
                raise ProviderError(NAME, 200, "unexpected_response")
        if distance is Distance.EUCLIDEAN:
            hits = [hit.model_copy(update={"score": 1.0 / (1.0 + hit.score)}) for hit in hits]
        return hits

    async def _keyword_search(self, collection: str, query: str, limit: int, filter: Filter | None) -> list[Hit]:
        body = {"query": {"text": query}, "using": TEXT_FIELD, "limit": limit}
        return await self._query(collection, body, filter)

    async def _hybrid_search(
        self, collection: str, vector: list[float], query: str, limit: int, filter: Filter | None
    ) -> list[Hit]:
        candidates = max(limit * PREFETCH_FACTOR, PREFETCH_MIN)
        qdrant_filter = None if filter is None else to_qdrant_filter(filter)
        prefetch: list[dict[str, Any]] = [
            {"query": vector, "limit": candidates},
            {"query": {"text": query}, "using": TEXT_FIELD, "limit": candidates},
        ]
        if qdrant_filter is not None:
            for entry in prefetch:
                entry["filter"] = qdrant_filter
        body = {"prefetch": prefetch, "query": {"fusion": "rrf"}, "limit": limit}
        return await self._query(collection, body, filter)


class _KeywordQueryRefused(ProviderError):
    """A 400 for a text query on a field with no scoring text index; ``_query`` raises ``KeywordIndexError`` for it."""


def _ordered_as(distance: Distance, scores: list[float]) -> bool:
    """Whether Qdrant could have answered these scores, in this order, for a collection with this distance."""
    pairs = list(zip(scores, scores[1:], strict=False))
    if distance is Distance.EUCLIDEAN:
        return all(score >= 0 for score in scores) and all(a <= b for a, b in pairs)
    return all(a >= b for a, b in pairs)


def _index_language(params: dict[str, Any]) -> str | None:
    """The stemming language a text index was built with, ``None`` when it stems nothing."""
    stemmer = params.get("stemmer")
    language = stemmer.get("language") if isinstance(stemmer, dict) else None
    return language if isinstance(language, str) and _LANGUAGE.fullmatch(language) else None


def _text_index(language: str | None) -> dict[str, Any]:
    """A full-text index on the text field that Qdrant scores with BM25."""
    schema: dict[str, Any] = {"type": "text", "tokenizer": "word", "lowercase": True, "scoring": True}
    if language:
        schema["stemmer"] = {"type": "snowball", "language": language}
        schema["stopwords"] = language
    return schema


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _error(response: httpx.Response, body: Any, *, collection: str | None = None) -> ProviderError:
    """The error a failed answer signals. ``collection`` is the one the request was about, if any."""
    status = response.status_code
    if status in (401, 403):
        return AuthenticationError(NAME, status)
    message = None
    if isinstance(body, dict) and isinstance(body.get("status"), dict):
        message = body["status"].get("error")
    if status == 404:
        missing = _MISSING_COLLECTION.fullmatch(message) if isinstance(message, str) else None
        if collection is not None and missing is not None and missing.group(1) == collection:
            return NotFoundError(NAME, status)
        return ProviderError(NAME, status, "invalid_response")
    if isinstance(message, str) and (match := _DIMENSION.search(message)):
        return DimensionMismatchError(NAME, status, expected=int(match.group(1)), actual=int(match.group(2)))
    if status == 400 and isinstance(message, str) and _NO_KEYWORD_INDEX.search(message):
        return _KeywordQueryRefused(NAME, status, "bad_request")
    if status == 409:
        return ProviderError(NAME, status, "conflict")
    if status == 429:
        return ProviderError(NAME, status, "rate_limited")
    if status >= 500:
        return ProviderError(NAME, status, "server_error")
    return ProviderError(NAME, status, "bad_request")


def _payload(item: Any) -> tuple[str, str, dict[str, MetadataValue]]:
    payload = item.get("payload") if isinstance(item, dict) else None
    if not isinstance(payload, dict):
        raise ProviderError(NAME, 200, "unexpected_response")
    id, text, metadata = payload.get("_id"), payload.get(TEXT_FIELD, ""), payload.get("metadata", {})
    if not isinstance(id, str) or not isinstance(text, str) or not isinstance(metadata, dict):
        # A point this library did not write.
        raise ProviderError(NAME, 200, "foreign_point")
    return id, text, metadata


def _hit(point: Any) -> Hit:
    id, text, metadata = _payload(point)
    score = point.get("score")
    if not isinstance(score, int | float) or isinstance(score, bool):
        raise ProviderError(NAME, 200, "unexpected_response")
    try:
        score = float(score)
    except OverflowError:
        # An integer too large for a float.
        raise ProviderError(NAME, 200, "unexpected_response") from None
    if not math.isfinite(score):
        raise ProviderError(NAME, 200, "unexpected_response")
    return _model(Hit, id=id, score=score, text=text, metadata=metadata)


def _model[M: (Hit, Record)](model: type[M], **fields: Any) -> M:
    """Build a hit or a record, refusing a payload of the wrong shape without quoting it, as pydantic would."""
    try:
        return model(**fields)
    except ValidationError:
        raise ProviderError(NAME, 200, "foreign_point") from None
