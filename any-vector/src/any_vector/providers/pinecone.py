"""Pinecone, over the Documents API of its serverless indexes.

A collection is a namespace. An index holds vectors of one width under one metric, both fixed when it is made, so
the provider keeps one index per width, metric and region, makes it when a collection first needs it, and never
deletes one. Nothing records which index a collection is in: a lookup lists this label's indexes and asks each for
the namespace, and the answer is remembered in the process.

Every host but the control plane's comes from Pinecone's own answers, and only names under ``pinecone.io`` are called.

Reads lag writes. A write answers with its place in the namespace's log and a search with the place it has read up
to, which is what ``is_searchable`` compares.

Pinecone's error text quotes ids and document text. It is matched against fixed patterns, never carried.
"""

import asyncio
import hashlib
import json
import math
import re
import secrets
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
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

NAME = "pinecone"
API_BASE = "https://api.pinecone.io"
API_VERSION = "2026-10"
DEFAULT_REGION = "aws/us-east-1"

TEXT_FIELD = "text"
VECTOR_FIELD = "embedding"
# Pinecone reserves names that start with "_", and a metadata key never holds "-", so these and the renamed keys
# below can meet no other key.
ID_FIELD = "id-"
BREAKS_FIELD = "breaks-"
# The metadata whole, as JSON. A search can ask for named fields or for all of them, vector included, so this is
# what lets it leave the vector out. It also keeps integers, which Pinecone stores as floats.
RECORD_FIELD = "record-"
# The numbers Pinecone would change, as JSON, on a record too large for the copy of it all.
EXACT_FIELD = "exact-"
_HIT_FIELDS = [TEXT_FIELD, ID_FIELD, BREAKS_FIELD, RECORD_FIELD]
_RENAMED = {TEXT_FIELD: f"{TEXT_FIELD}-", VECTOR_FIELD: f"{VECTOR_FIELD}-"}
_ORIGINAL = {stored: key for key, stored in _RENAMED.items()}

UPSERT_BATCH = 1000
IDS_BATCH = 1000
MAX_DIMENSION = 20_000
MAX_TOP_K = 10_000
# Pinecone's limit is 2 MB.
MAX_REQUEST_BYTES = 1_900_000
MAX_TEXT_BYTES = 100_000
# What a caller may send: spaces put into long words add at most one byte in a thousand.
MAX_TEXT_SENT = 99_000
MAX_TEXT_WORDS = 10_000
MAX_METADATA_BYTES = 40_960
MAX_QUERY_BYTES = 10_000
# Pinecone refuses a word over 1,024 bytes, and the whole request with it.
MAX_WORD_BYTES = 1000
MAX_INDEX_NAME = 45

READY_SECONDS = 40.0
"""How long ``create_collection`` waits for a new index, which takes a few seconds as a rule."""
READY_POLL_SECONDS = 1.0
MAX_RETRY_AFTER_SECONDS = 20.0
"""How long one call waits in all when Pinecone says when to try again."""

ID_NAMESPACE = uuid.UUID("0c9b7a52-3f4e-5d18-a6c1-8e2f7b90d4a3")

_RRF_CONSTANT = 60
_METRICS = {Distance.COSINE: "cosine", Distance.DOT: "dotproduct", Distance.EUCLIDEAN: "euclidean"}
_FROM_METRIC = {metric: distance for distance, metric in _METRICS.items()}
_REGION = re.compile(r"(aws|gcp|azure)/([a-z0-9]+(?:-[a-z0-9]+)*)")
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+pinecone\.io")
# The words Pinecone splits text into are never longer than these runs.
_RUN = re.compile(r"[^ \t\r\n]+")
_WORD = re.compile(r"\w+")
_QUOTA = re.compile(r"reached the max|quota", re.IGNORECASE)
# A 429 is a limit per second or minute, unless it is the month's.
_USED_UP = re.compile(r"current month|quota", re.IGNORECASE)
_INDEX_LIMIT = re.compile(r"max serverless indexes")
_NAMESPACE_LIMIT = re.compile(r"max namespaces allowed")
_REGION_REFUSED = re.compile(r"\bregion\b")

# States of an index that holds nothing: not made yet, never made, or being deleted.
_EMPTY_STATES = frozenset({"Initializing", "InitializationFailed", "Terminating"})
_UNREADABLE = "unreadable"

_clock = time.monotonic
_sleep = asyncio.sleep


@dataclass(frozen=True)
class _Index:
    name: str
    host: str
    dimension: int
    distance: Distance
    ready: bool
    state: str


_ACCOUNT_SECRET = secrets.token_bytes(32)
"""Makes an account's digest mean nothing outside this process."""


class _Locations:
    """The index each collection was last found in, for one process. The key is kept as a digest."""

    def __init__(self, most: int = 4096) -> None:
        self._most = most
        self._found: OrderedDict[tuple[str, str], _Index] = OrderedDict()

    def get(self, account: str, collection: str) -> _Index | None:
        found = self._found.get((account, collection))
        if found is not None:
            self._found.move_to_end((account, collection))
        return found

    def keep(self, account: str, collection: str, index: _Index) -> None:
        self._found[(account, collection)] = index
        self._found.move_to_end((account, collection))
        if len(self._found) > self._most:
            self._found.popitem(last=False)

    def forget(self, account: str, collection: str) -> None:
        self._found.pop((account, collection), None)


_locations = _Locations()


def point_id(id: str) -> str:
    return str(uuid.uuid5(ID_NAMESPACE, id))


def index_name(label: str, dimension: int, distance: Distance, region: str) -> str:
    name = f"{label}-{dimension}-{distance.value}-{region.replace('/', '-')}"
    if len(name) <= MAX_INDEX_NAME:
        return name
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"{name[: MAX_INDEX_NAME - 9].rstrip('-')}-{digest}"


def field_name(key: str) -> str:
    if key.startswith("_"):
        return f"-{key[1:]}"
    return _RENAMED.get(key, key)


def _key_of(field: str) -> str:
    return f"_{field[1:]}" if field.startswith("-") else _ORIGINAL.get(field, field)


def to_pinecone_filter(filter: Filter) -> dict[str, Any]:
    match filter:
        case Eq(key=key, value=value):
            _check_exact(key, [value])
            return {field_name(key): {"$eq": value}}
        case In(key=key, values=values):
            _check_exact(key, values)
            return {field_name(key): {"$in": list(values)}}
        case And(clauses=clauses):
            return {"$and": [to_pinecone_filter(clause) for clause in clauses]}
        case Or(clauses=clauses):
            return {"$or": [to_pinecone_filter(clause) for clause in clauses]}
    raise TypeError("not a filter")  # pragma: no cover


def _check_exact(key: str, values: Sequence[Any]) -> None:
    if not all(map(_survives, values)):
        raise ValueError(f"{NAME} cannot match {key} on an integer that a double does not hold exactly")


def break_long_words(text: str) -> tuple[str, list[int]]:
    """``text`` with a space put into each run Pinecone would refuse, and where in ``text`` each went."""
    breaks: list[int] = []
    for run in _RUN.finditer(text):
        if len(run.group().encode()) <= MAX_WORD_BYTES:
            continue
        size = 0
        for position in range(run.start(), run.end()):
            width = len(text[position].encode())
            if size + width > MAX_WORD_BYTES:
                breaks.append(position)
                size = 0
            size += width
    return _pieced(text, breaks, " "), breaks


def _pieced(text: str, cuts: Sequence[int], between: str) -> str:
    edges = [0, *cuts, len(text)]
    return between.join(text[start:end] for start, end in zip(edges, edges[1:], strict=False))


def join_long_words(text: str, breaks: Sequence[int]) -> str:
    parts, start = [], 0
    for added, position in enumerate(breaks):
        end = position + added
        if end < start or text[end : end + 1] != " ":
            raise ValueError("the text is not the one that was broken")
        parts.append(text[start:end])
        start = end + 1
    return "".join([*parts, text[start:]])


def keyword_query(query: str) -> str:
    """The query as Pinecone takes it: no word too long, and cut at the most bytes one may hold."""
    broken, _ = break_long_words(query)
    return broken.encode()[:MAX_QUERY_BYTES].decode(errors="ignore")


def _document(point: Point) -> bytes:
    text, breaks = break_long_words(point.text)
    if len(text.encode()) > MAX_TEXT_BYTES or len(_WORD.findall(text)) > MAX_TEXT_WORDS:
        raise ValueError(f"{NAME} holds texts of at most {MAX_TEXT_BYTES} bytes and {MAX_TEXT_WORDS} words")
    if not any(point.vector):
        raise ValueError(f"{NAME} does not hold a vector of zeros")
    changed = {key: value for key, value in point.metadata.items() if not _survives(value)}
    # Rounded, a filter on one number would match its neighbors: kept to be read, but in no field a filter reads.
    metadata: dict[str, Any] = {field_name(key): value for key, value in point.metadata.items() if key not in changed}
    metadata[ID_FIELD] = point.id
    if breaks:
        metadata[BREAKS_FIELD] = ",".join(map(str, breaks))
    whole = {**metadata, RECORD_FIELD: _encoded(point.metadata).decode()}
    if len(_encoded(whole)) <= MAX_METADATA_BYTES:
        metadata = whole
    elif changed:
        metadata[EXACT_FIELD] = _encoded(changed).decode()
    if len(_encoded(metadata)) > MAX_METADATA_BYTES:
        raise ValueError(f"{NAME} holds at most {MAX_METADATA_BYTES} bytes of metadata per record")
    return _encoded({"_id": point_id(point.id), VECTOR_FIELD: point.vector, TEXT_FIELD: text, **metadata})


def _encoded(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _batches(documents: Sequence[bytes]) -> list[bytes]:
    """Request bodies, each within Pinecone's limits on records and bytes."""
    head, tail = b'{"documents":[', b"]}"
    bodies: list[bytes] = []
    batch: list[bytes] = []
    size = 0
    for document in documents:
        if batch and (len(batch) == UPSERT_BATCH or size + len(document) + 1 > MAX_REQUEST_BYTES):
            bodies.append(head + b",".join(batch) + tail)
            batch, size = [], 0
        batch.append(document)
        size += len(document) + 1
    bodies.append(head + b",".join(batch) + tail)
    return bodies


class PineconeProvider(AnyVector):
    METADATA = ProviderMetadata(
        name=NAME,
        description="Pinecone's serverless indexes, over its Documents API.",
        doc_url="https://docs.pinecone.io/reference/api/introduction",
        requires_api_key=True,
        tier="production",
        capabilities=frozenset({Capability.KEYWORD_SEARCH, Capability.HYBRID_SEARCH, Capability.DELETE_BY_FILTER}),
        max_dimension=MAX_DIMENSION,
        upsert_batch=UPSERT_BATCH,
        max_text_bytes=MAX_TEXT_SENT,
        default_api_base=API_BASE,
        default_region=DEFAULT_REGION,
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not self._api_base.lower().startswith("https://"):
            raise ValueError(f"{NAME} takes its key over https only")
        account = f"{self._api_base}\n{self._label}\n{self._api_key}"
        made = rf"{re.escape(self._label)}-\d+-(?:{'|'.join(Distance)})-(?:aws|gcp|azure)-[a-z0-9-]+"
        # A name cut to Pinecone's length ends in a digest, maybe with the cloud cut off.
        cut = rf"(?={re.escape(self._label)}-\d+-)[a-z0-9-]{{{MAX_INDEX_NAME - 12},{MAX_INDEX_NAME - 9}}}-[0-9a-f]{{8}}"
        self._ours = re.compile(rf"{made}|{cut}")
        self._account = hashlib.blake2b(account.encode(), key=_ACCOUNT_SECRET, digest_size=32).hexdigest()

    @classmethod
    def check_region(cls, region: str) -> str:
        if not _REGION.fullmatch(region):
            raise ValueError(f"region is a cloud and one of its regions, such as {DEFAULT_REGION}")
        return region

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        headers = {
            "Accept": "application/json",
            "Api-Key": self._api_key or "",
            "X-Pinecone-Api-Version": API_VERSION,
            **kwargs.pop("headers", {}),
        }
        waited = 0.0
        while True:
            response = await self._http.request(method, url, headers=headers, **kwargs)
            wait = response.headers.get("retry-after", "")
            if response.status_code != 429 or not wait.isdecimal() or _USED_UP.search(_message(response)):
                return response
            waited += max(int(wait), 1)
            if waited > MAX_RETRY_AFTER_SECONDS:
                return response
            await _sleep(max(int(wait), 1))

    async def _call(self, index: _Index, method: str, path: str, **kwargs: Any) -> tuple[Any, httpx.Response]:
        response = await self._send(method, f"https://{index.host}{path}", **kwargs)
        if response.status_code >= 400:
            raise _error(response)
        body = _json(response)
        if not isinstance(body, dict):
            raise ProviderError(NAME, response.status_code, "invalid_response")
        return body, response

    # Indexes

    async def _indexes(self) -> list[_Index]:
        """The indexes this label made, whatever their region. One this version cannot read is listed as such, so that
        nothing takes its collections for gone."""
        response = await self._send("GET", f"{self._api_base}/indexes")
        if response.status_code >= 400:
            raise _error(response, control=True)
        body = _json(response)
        listed = body.get("indexes") if isinstance(body, dict) else None
        # Pinecone lists here, by name alone, what the version asked for cannot describe.
        apart = body.get("incompatible_indexes") or [] if isinstance(body, dict) else None
        if not isinstance(listed, list) or not isinstance(apart, list):
            raise ProviderError(NAME, response.status_code, "invalid_response")
        found = []
        for item in [*listed, *apart]:
            name = item.get("name") if isinstance(item, dict) else item
            if isinstance(name, str) and self._ours.fullmatch(name):
                found.append(_index(item) or _Index(name, "", 0, Distance.COSINE, False, _UNREADABLE))
        return sorted(found, key=lambda index: index.name)

    async def _ensure_index(self, name: str, dimension: int, distance: Distance) -> _Index:
        """The index of this name, made if it is missing. One still being prepared when the wait ends stays, so
        trying again carries on from there."""
        ends = _clock() + READY_SECONDS
        made = False
        while True:
            response = await self._send("GET", f"{self._api_base}/indexes/{name}")
            if response.status_code == 404 and not made:
                await self._make_index(name, dimension, distance)
                made = True
                continue
            if response.status_code < 400:
                index = _index(_json(response))
                if index is None or (index.dimension, index.distance) != (dimension, distance):
                    raise ProviderError(NAME, response.status_code, "index_conflict")
                if index.ready:
                    return index
                if index.state == "InitializationFailed":
                    raise ProviderError(NAME, response.status_code, "index_preparation_failed")
            elif response.status_code != 404:
                raise _error(response, control=True)
            if _clock() + READY_POLL_SECONDS > ends:
                raise ProviderError(NAME, None, "index_not_ready")
            await _sleep(READY_POLL_SECONDS)

    async def _make_index(self, name: str, dimension: int, distance: Distance) -> None:
        cloud, region = (self._region or DEFAULT_REGION).split("/")
        body = {
            "name": name,
            "deployment": {"deployment_type": "managed", "cloud": cloud, "region": region},
            "schema": {
                "fields": {
                    TEXT_FIELD: {"type": "string", "full_text_search": {"language": "en"}},
                    VECTOR_FIELD: {"type": "dense_vector", "dimension": dimension, "metric": _METRICS[distance]},
                }
            },
            "tags": {"managed-by": self._label},
        }
        response = await self._send("POST", f"{self._api_base}/indexes", json=body)
        status = response.status_code
        # 409 is another caller making the same index at the same time.
        if status < 400 or status == 409:
            return
        message = _message(response)
        if status == 403:
            limited = _INDEX_LIMIT.search(message)
            raise ProviderError(NAME, status, "index_limit_reached" if limited else "index_creation_refused")
        if status in (400, 404) and _REGION_REFUSED.search(message):
            raise ProviderError(NAME, status, "region_refused")
        raise _error(response, control=True)

    # Collections

    async def _namespace(self, index: _Index, name: str) -> int | None:
        """How many records the namespace holds, or None when the index has none of that name."""
        try:
            body, response = await self._call(index, "GET", f"/namespaces/{name}")
        except NotFoundError:
            return None
        count = body.get("record_count", "0")
        if not (isinstance(count, int | str) and str(count).isdecimal()):
            raise ProviderError(NAME, response.status_code, "unexpected_response")
        return int(count)

    async def _holding(self, indexes: Sequence[_Index], name: str) -> list[tuple[_Index, int]]:
        ready = [index for index in indexes if index.ready]
        counts = await asyncio.gather(*(self._namespace(index, name) for index in ready))
        return [(index, count) for index, count in zip(ready, counts, strict=True) if count is not None]

    async def _located(self, name: str) -> tuple[_Index, int]:
        """The collection's index and its count, read now: a remembered index is asked before it is believed."""
        remembered = _locations.get(self._account, name)
        if remembered is not None:
            with self._forgetting_a_lost_host(name):
                count = await self._namespace(remembered, name)
            if count is not None:
                return remembered, count
            _locations.forget(self._account, name)
        indexes = await self._indexes()
        holding = await self._holding(indexes, name)
        if not holding:
            _refuse_unknown(indexes)
            raise NotFoundError(NAME, 404)
        _locations.keep(self._account, name, holding[0][0])
        return holding[0]

    @contextmanager
    def _forgetting_a_lost_host(self, name: str) -> Iterator[None]:
        """An index deleted and made again has another host."""
        try:
            yield
        except ProviderError as exc:
            if exc.tag == "network":
                _locations.forget(self._account, name)
            raise

    async def _index_of(self, name: str) -> _Index:
        return _locations.get(self._account, name) or (await self._located(name))[0]

    async def _discover_capabilities(self) -> frozenset[Capability]:
        # Listing proves the key; the stats of an index prove it may read data too, once there is one.
        ready = [index for index in await self._indexes() if index.ready]
        if ready:
            await self._call(ready[0], "POST", "/describe_index_stats", json={})
        return self.METADATA.capabilities

    async def _create_collection(
        self,
        name: str,
        dimension: int,
        distance: Distance,
        keyword_language: str | None,
        indexed_keys: list[str],
    ) -> CollectionInfo:
        _refuse_default(name)
        if keyword_language is not None:
            # A language is fixed for a whole index, which collections share.
            raise KeywordIndexError(NAME, None, "keyword_language_mismatch", asked=keyword_language)
        found = await self._existing(name, dimension, distance)
        if found is not None:
            return found
        region = self._region or DEFAULT_REGION
        index = await self._ensure_index(index_name(self._label, dimension, distance, region), dimension, distance)
        # Looked for again after the wait: a caller with another region may have made it in another index.
        found = await self._existing(name, dimension, distance)
        if found is not None:
            return found
        response = await self._send("POST", f"https://{index.host}/namespaces", json={"name": name})
        if response.status_code >= 400 and response.status_code != 409:
            if _NAMESPACE_LIMIT.search(_message(response)):
                raise ProviderError(NAME, response.status_code, "namespace_limit_reached")
            raise _error(response)
        _locations.keep(self._account, name, index)
        return CollectionInfo(name=name, dimension=dimension, distance=distance, count=0)

    async def _existing(self, name: str, dimension: int, distance: Distance) -> CollectionInfo | None:
        indexes = await self._indexes()
        for index, count in await self._holding(indexes, name):
            if index.dimension != dimension:
                raise DimensionMismatchError(NAME, None, expected=index.dimension, actual=dimension)
            if index.distance != distance:
                raise DistanceMismatchError(NAME, expected=index.distance.value, actual=distance.value)
            _locations.keep(self._account, name, index)
            return CollectionInfo(name=name, dimension=dimension, distance=distance, count=count)
        _refuse_unknown(indexes)
        return None

    async def _ensure_indexes(self, name: str, keys: list[str]) -> None:
        # Pinecone indexes every metadata field by itself.
        await self._located(name)

    async def _describe_collection(self, name: str) -> CollectionInfo:
        index, count = await self._located(name)
        return CollectionInfo(name=name, dimension=index.dimension, distance=index.distance, count=count)

    async def _drop_collection(self, name: str) -> bool:
        """Asks every index, never the remembered one alone: a write that lands late makes its namespace again."""
        _refuse_default(name)
        _locations.forget(self._account, name)
        indexes = await self._indexes()
        dropped = await asyncio.gather(*(self._drop(index, name) for index in indexes if index.ready))
        _refuse_unknown(indexes)
        return any(dropped)

    async def _drop(self, index: _Index, name: str) -> bool:
        try:
            await self._call(index, "DELETE", f"/namespaces/{name}")
        except NotFoundError:
            return False
        return True

    async def _count(self, collection: str, filter: Filter | None) -> int:
        return (await self._located(collection))[1]

    # Records

    async def _upsert(self, collection: str, points: list[Point]) -> str | None:
        latest = {point.id: _document(point) for point in points}
        # Asked every time: Pinecone would make a missing namespace again rather than refuse the write.
        index, _ = await self._located(collection)
        for point in points:
            _check_width(index, point.vector)
        marker: str | None = None
        for body in _batches(list(latest.values())):
            _, response = await self._call(
                index,
                "POST",
                f"/namespaces/{collection}/documents/upsert",
                content=body,
                headers={"Content-Type": "application/json"},
            )
            marker = _written_at(response)
        return marker

    async def _is_searchable(self, collection: str, marker: str) -> bool:
        index = await self._index_of(collection)
        # Both kinds of search, so neither is still behind.
        score_by = [_nearest([1.0] * index.dimension), _wording("a")]
        body = {"score_by": score_by, "fusion": {"type": "rrf"}, "top_k": 1}
        with self._forgetting_a_lost_host(collection):
            _, response = await self._call(index, "POST", f"/namespaces/{collection}/documents/search", json=body)
        read = response.headers.get("x-pinecone-max-indexed-lsn", "")
        return read.isdecimal() and int(read) >= int(marker)

    async def _fetch(self, collection: str, ids: list[str]) -> list[Record]:
        index, _ = await self._located(collection)
        records: dict[str, Record] = {}
        for document in (await self._documents(index, collection, [point_id(id) for id in ids])).values():
            id, text, metadata = _read(document)
            records[id] = _model(Record, id=id, text=text, metadata=metadata, vector=document.get(VECTOR_FIELD))
        return [records[id] for id in ids if id in records]

    async def _documents(self, index: _Index, collection: str, stored_ids: list[str]) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for start in range(0, len(stored_ids), IDS_BATCH):
            body, _ = await self._call(
                index,
                "POST",
                f"/namespaces/{collection}/documents/fetch",
                json={"ids": stored_ids[start : start + IDS_BATCH]},
            )
            documents = body.get("documents")
            if not isinstance(documents, dict) or not all(isinstance(value, dict) for value in documents.values()):
                raise ProviderError(NAME, 200, "unexpected_response")
            found.update(documents)
        return found

    async def _delete(self, collection: str, ids: list[str]) -> str | None:
        marker: str | None = None
        for start in range(0, len(ids), IDS_BATCH):
            marker = await self._erase(collection, {"ids": [point_id(id) for id in ids[start : start + IDS_BATCH]]})
        return marker

    async def _delete_where(self, collection: str, filter: Filter) -> str | None:
        return await self._erase(collection, {"filter": to_pinecone_filter(filter)})

    async def _erase(self, collection: str, body: dict[str, Any]) -> str | None:
        """In every index that holds the collection: two callers racing with different regions can leave it in two."""
        indexes = await self._indexes()
        holding = [index for index, _ in await self._holding(indexes, collection)]
        if not holding:
            _refuse_unknown(indexes)
            _locations.forget(self._account, collection)
            raise NotFoundError(NAME, 404)
        remembered = _locations.get(self._account, collection)
        if remembered not in holding:
            remembered = holding[0]
            _locations.keep(self._account, collection, remembered)
        markers = await asyncio.gather(*(self._erase_in(index, collection, body) for index in holding))
        # What can be reached is erased first, and the call still fails while an index may hold more.
        _refuse_unknown(indexes)
        return markers[holding.index(remembered)]

    async def _erase_in(self, index: _Index, collection: str, body: dict[str, Any]) -> str | None:
        response = await self._send("POST", f"https://{index.host}/namespaces/{collection}/documents/delete", json=body)
        if response.status_code >= 400:
            raise _error(response)
        return _written_at(response)

    # Search

    async def _find(
        self, collection: str, score_by: list[dict[str, Any]], limit: int, filter: Filter | None
    ) -> tuple[_Index, list[Hit]]:
        index = await self._index_of(collection)
        for clause in score_by:
            if clause["type"] == "dense_vector":
                if len(clause["values"]) != index.dimension:
                    # Another process may have made the collection again at this width.
                    index, _ = await self._located(collection)
                _check_width(index, clause["values"])
        body: dict[str, Any] = {"score_by": score_by, "top_k": min(limit, MAX_TOP_K), "include_fields": _HIT_FIELDS}
        if len(score_by) > 1:
            body["fusion"] = {"type": "rrf", "rank_constant": _RRF_CONSTANT}
        if filter is not None:
            body["filter"] = to_pinecone_filter(filter)
        with self._forgetting_a_lost_host(collection):
            answer, _ = await self._call(index, "POST", f"/namespaces/{collection}/documents/search", json=body)
        matches = answer.get("matches")
        if not isinstance(matches, list):
            raise ProviderError(NAME, 200, "unexpected_response")
        if not all(isinstance(match, dict) and isinstance(match.get("_id"), str) for match in matches):
            raise ProviderError(NAME, 200, "unexpected_response")
        if not matches:
            # A missing namespace answers like an empty one.
            found, _ = await self._located(collection)
            if found.host != index.host:
                return await self._find(collection, score_by, limit, filter)
        if whole := [match["_id"] for match in matches if RECORD_FIELD not in match]:
            # Metadata too large to be kept twice is read with its document.
            documents = await self._documents(index, collection, whole)
            # One deleted since the search is left out.
            matches = [
                {**documents.get(match["_id"], {}), **match}
                for match in matches
                if RECORD_FIELD in match or match["_id"] in documents
            ]
        return index, [_hit(match) for match in matches]

    async def _search(self, collection: str, vector: list[float], limit: int, filter: Filter | None) -> list[Hit]:
        index, hits = await self._find(collection, [_nearest(vector)], limit, filter)
        if index.distance is not Distance.EUCLIDEAN:
            return hits
        # Pinecone's Euclidean score is the squared distance.
        return [hit.model_copy(update={"score": 1.0 / (1.0 + math.sqrt(max(hit.score, 0.0)))}) for hit in hits]

    async def _keyword_search(self, collection: str, query: str, limit: int, filter: Filter | None) -> list[Hit]:
        _, hits = await self._find(collection, [_wording(query)], limit, filter)
        return hits

    async def _hybrid_search(
        self, collection: str, vector: list[float], query: str, limit: int, filter: Filter | None
    ) -> list[Hit]:
        _, hits = await self._find(collection, [_nearest(vector), _wording(query)], limit, filter)
        # First on both sides scores 1.
        scale = (_RRF_CONSTANT + 1) / 2
        return [hit.model_copy(update={"score": hit.score * scale}) for hit in hits]


def _nearest(vector: list[float]) -> dict[str, Any]:
    return {"type": "dense_vector", "field": VECTOR_FIELD, "values": vector}


def _wording(query: str) -> dict[str, Any]:
    return {"type": "text", "fields": [TEXT_FIELD], "query": keyword_query(query)}


def _refuse_default(name: str) -> None:
    if name == "__default__":
        raise ValueError(f"{name} is Pinecone's own namespace, not a collection")


def _refuse_unknown(indexes: Sequence[_Index]) -> None:
    """An index that cannot be asked may hold the collection, so its silence is not proof the collection is gone."""
    silent = {index.state for index in indexes if not index.ready} - _EMPTY_STATES
    if silent:
        raise ProviderError(NAME, None, "index_unreadable" if _UNREADABLE in silent else "index_not_ready")


def _check_width(index: _Index, vector: Sequence[float]) -> None:
    if len(vector) != index.dimension:
        raise DimensionMismatchError(NAME, None, expected=index.dimension, actual=len(vector))


def _written_at(response: httpx.Response) -> str | None:
    marker = response.headers.get("x-pinecone-request-lsn", "")
    return marker if marker.isdecimal() else None


def _index(item: Any) -> _Index | None:
    """None for an index without the two fields this provider makes."""
    try:
        name, host, status = item["name"], item["host"], item["status"]
        fields = item["schema"]["fields"]
        vector, text = fields[VECTOR_FIELD], fields[TEXT_FIELD]
        if vector["type"] != "dense_vector" or not text["full_text_search"]:
            return None
        dimension, distance = vector["dimension"], _FROM_METRIC[vector["metric"]]
        ready, state = status["ready"], status["state"]
    except (KeyError, TypeError):
        return None
    if not (isinstance(name, str) and isinstance(dimension, int) and isinstance(state, str)):
        return None
    if ready is True and not (isinstance(host, str) and _HOST.fullmatch(host)):
        raise ProviderError(NAME, 200, "unexpected_host")
    return _Index(name, host, dimension, distance, ready is True, state)


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _message(response: httpx.Response) -> str:
    """For matching against fixed patterns only: it quotes ids and text."""
    body = _json(response)
    if not isinstance(body, dict):
        return ""
    error = body.get("error")
    message = error.get("message") if isinstance(error, dict) else body.get("message")
    return message if isinstance(message, str) else ""


def _error(response: httpx.Response, *, control: bool = False) -> ProviderError:
    status = response.status_code
    # Pinecone answers 403 for a limit reached as it does for a key without the right.
    if (status == 403 and _QUOTA.search(_message(response))) or (status == 429 and _USED_UP.search(_message(response))):
        return ProviderError(NAME, status, "quota_exceeded")
    if status in (401, 403):
        return AuthenticationError(NAME, status)
    if status == 402:
        return ProviderError(NAME, status, "payment_required")
    if status == 404:
        return ProviderError(NAME, status, "invalid_response") if control else NotFoundError(NAME, status)
    if status == 409:
        return ProviderError(NAME, status, "conflict")
    if status == 429:
        return ProviderError(NAME, status, "rate_limited")
    if status >= 500:
        return ProviderError(NAME, status, "server_error")
    return ProviderError(NAME, status, "bad_request")


def _read(document: Any) -> tuple[str, str, dict[str, MetadataValue]]:
    if not isinstance(document, dict):
        raise ProviderError(NAME, 200, "unexpected_response")
    id, text, breaks = document.get(ID_FIELD), document.get(TEXT_FIELD, ""), document.get(BREAKS_FIELD)
    if not isinstance(id, str) or not isinstance(text, str):
        raise ProviderError(NAME, 200, "foreign_point")
    if breaks is not None:
        try:
            text = join_long_words(text, [int(position) for position in breaks.split(",")])
        except (AttributeError, ValueError):
            raise ProviderError(NAME, 200, "foreign_point") from None
    if RECORD_FIELD in document:
        return id, text, _object(document[RECORD_FIELD])
    ours = {"_id", "_score", ID_FIELD, BREAKS_FIELD, EXACT_FIELD, TEXT_FIELD, VECTOR_FIELD}
    metadata = {_key_of(field): _value(value) for field, value in document.items() if field not in ours}
    return id, text, metadata | _object(document.get(EXACT_FIELD, "{}"))


def _object(text: Any) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        value = None
    if not isinstance(value, dict):
        raise ProviderError(NAME, 200, "foreign_point")
    return value


def _value(value: Any) -> Any:
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _survives(value: Any) -> bool:
    """Whether a value is itself again after Pinecone, which keeps every number as a double."""
    if isinstance(value, bool) or not isinstance(value, int):
        return True
    try:
        return int(float(value)) == value
    except OverflowError:
        return False


def _hit(match: Any) -> Hit:
    id, text, metadata = _read(match)
    score = match.get("_score")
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
    try:
        return model(**fields)
    except ValidationError:
        raise ProviderError(NAME, 200, "foreign_point") from None
