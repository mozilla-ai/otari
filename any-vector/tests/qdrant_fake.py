"""An in-memory Qdrant that answers the REST calls the adapter makes, as the real server does.

It keeps collections and points across requests, evaluates filters, scores
cosine, dot and Euclidean as Qdrant does (Euclidean as a distance, lowest
first), scores text against a BM25 full-text index, and fuses prefetches with
reciprocal rank fusion as Qdrant 1.20 does by default: ``1 / (rank + 2)`` per
side, ranks counted from zero (``DEFAULT_RRF_K = 2`` in Qdrant's
``reciprocal_rank_fusion.rs``). Its answers and errors have the server's shapes. The
conformance suite runs against it by default and against a real server when
one is named (``ANY_VECTOR_QDRANT_URL``), which is what keeps the two honest.
"""

import json
import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

_COLLECTION = re.compile(r"^/collections/([^/]+)(/.*)?$")
_TOKEN = re.compile(r"\w+")


@dataclass
class _Collection:
    size: int
    distance: str
    points: dict[str, dict[str, Any]] = field(default_factory=dict)
    payload_schema: dict[str, Any] = field(default_factory=dict)
    # Strict mode's refusal of an update whose filter names a field with no index.
    refuses_unindexed_updates: bool = False


def _answer(result: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"result": result, "status": "ok", "time": 0.0001})


def _fail(status: int, message: str) -> httpx.Response:
    return httpx.Response(status, json={"status": {"error": message}, "time": 0.0001})


def _resolve(payload: dict[str, Any], key: str) -> Any:
    value: Any = payload
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _matches(payload: dict[str, Any], condition: dict[str, Any]) -> bool:
    if "key" in condition:
        value = _resolve(payload, condition["key"])
        match = condition["match"]
        if "value" in match:
            return value is not None and type(value) is type(match["value"]) and value == match["value"]
        return value is not None and not isinstance(value, bool) and value in match["any"]
    return _filter(payload, condition)


def _filter(payload: dict[str, Any], filter: dict[str, Any] | None) -> bool:
    if not filter:
        return True
    must, should = filter.get("must") or [], filter.get("should") or []
    if not all(_matches(payload, condition) for condition in must):
        return False
    return not should or any(_matches(payload, condition) for condition in should)


class _Refused(Exception):
    """A query the server refuses with a 400 and this message, as written."""


class FakeQdrant:
    """A Qdrant server held in memory; ``transport`` gives an httpx transport that answers from it."""

    def __init__(self, version: str = "1.20.3", api_key: str | None = None) -> None:
        self.version = version
        self.api_key = api_key
        self.collections: dict[str, _Collection] = {}
        self.requests: list[httpx.Request] = []
        # What a write answers in ``result.status``; a test sets another to see a write go unconfirmed.
        self.write_status: Any = "completed"

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, method = request.url.path, request.method
        if path == "/" and method == "GET":
            return httpx.Response(200, json={"title": "qdrant - vector search engine", "version": self.version})
        if self.api_key is not None and request.headers.get("api-key") != self.api_key:
            return httpx.Response(401, text="Invalid api-key")
        body = json.loads(request.content) if request.content else {}
        if path == "/collections" and method == "GET":
            return _answer({"collections": [{"name": name} for name in self.collections]})
        match = _COLLECTION.match(path)
        if match is None:
            # As Qdrant answers a route it does not have: a bare 404.
            return httpx.Response(404)
        name, rest = match.group(1), match.group(2) or ""
        if rest == "" and method == "PUT":
            return self._create(name, body)
        collection = self.collections.get(name)
        if collection is None and (method, rest) == ("DELETE", ""):
            # Dropping a collection that is not there is not an error to Qdrant.
            return _answer(False)
        if collection is None:
            return _fail(404, f"Not found: Collection `{name}` doesn't exist!")
        route = (method, rest)
        if route == ("GET", ""):
            return self._info(collection)
        if route == ("DELETE", ""):
            del self.collections[name]
            return _answer(True)
        if route == ("PATCH", ""):
            strict = body["strict_mode_config"]
            collection.refuses_unindexed_updates = strict["enabled"] and not strict["unindexed_filtering_update"]
            return _answer(True)
        if route == ("PUT", "/index"):
            return self._index(collection, body)
        if route == ("PUT", "/points"):
            return self._upsert(collection, body)
        if route == ("POST", "/points"):
            return self._retrieve(collection, body)
        if route == ("POST", "/points/delete"):
            return self._delete(collection, body)
        if route == ("POST", "/points/count"):
            count = sum(1 for point in collection.points.values() if _filter(point["payload"], body.get("filter")))
            return _answer({"count": count})
        if route == ("POST", "/points/query"):
            return self._query(collection, body)
        return httpx.Response(404)

    def _create(self, name: str, body: dict[str, Any]) -> httpx.Response:
        if name in self.collections:
            return _fail(409, f"Wrong input: Collection `{name}` already exists!")
        vectors = body["vectors"]
        self.collections[name] = _Collection(size=vectors["size"], distance=vectors["distance"])
        return _answer(True)

    def _info(self, collection: _Collection) -> httpx.Response:
        return _answer(
            {
                "status": "green",
                "points_count": len(collection.points),
                "config": {"params": {"vectors": {"size": collection.size, "distance": collection.distance}}},
                "payload_schema": collection.payload_schema,
            }
        )

    def _scores_text(self) -> bool:
        return tuple(map(int, self.version.split(".")[:2])) >= (1, 20)

    def _index(self, collection: _Collection, body: dict[str, Any]) -> httpx.Response:
        schema = body["field_schema"]
        entry: dict[str, Any] = {"points": len(collection.points)}
        if isinstance(schema, dict):
            # Before 1.20 the server accepts ``scoring`` and drops it; from 1.20 it reports it as bm25.
            params = {key: value for key, value in schema.items() if key != "scoring"}
            if schema.get("scoring") and self._scores_text():
                params["scoring"] = {"type": "bm25"}
            entry |= {"data_type": schema["type"], "params": params}
        else:
            entry["data_type"] = schema
        # Putting an index again replaces it in place, whatever its schema was.
        collection.payload_schema[body["field_name"]] = entry
        return _answer({"operation_id": 1, "status": self.write_status})

    def _upsert(self, collection: _Collection, body: dict[str, Any]) -> httpx.Response:
        for point in body["points"]:
            if len(point["vector"]) != collection.size:
                return _fail(
                    400,
                    f"Wrong input: Vector dimension error: expected dim: {collection.size}, got {len(point['vector'])}",
                )
            uuid.UUID(str(point["id"]))
        for point in body["points"]:
            vector = point["vector"]
            if collection.distance == "Cosine":
                # Qdrant stores a cosine collection's vectors scaled to unit length, and returns them so.
                norm = math.sqrt(sum(x * x for x in vector))
                vector = [x / norm for x in vector] if norm else vector
            collection.points[str(point["id"])] = {"vector": vector, "payload": point["payload"]}
        return _answer({"operation_id": 1, "status": self.write_status})

    def _retrieve(self, collection: _Collection, body: dict[str, Any]) -> httpx.Response:
        found = []
        for id in body["ids"]:
            point = collection.points.get(str(id))
            if point is not None:
                item = {"id": id, "payload": point["payload"]}
                if body.get("with_vector"):
                    item["vector"] = point["vector"]
                found.append(item)
        return _answer(found)

    def _delete(self, collection: _Collection, body: dict[str, Any]) -> httpx.Response:
        if "points" in body:
            for id in body["points"]:
                collection.points.pop(str(id), None)
        else:
            named = {clause["key"] for clause in body["filter"].get("must", []) if "key" in clause}
            if collection.refuses_unindexed_updates and (missing := sorted(named - set(collection.payload_schema))):
                return _fail(400, f'Bad request: Index required but not found for "{missing[0]}"')
            for id in [id for id, point in collection.points.items() if _filter(point["payload"], body["filter"])]:
                del collection.points[id]
        return _answer({"operation_id": 1, "status": self.write_status})

    def _query(self, collection: _Collection, body: dict[str, Any]) -> httpx.Response:
        try:
            ranked = self._rank(collection, body)
        except _Refused as exc:
            return _fail(400, str(exc))
        points = [
            {"id": id, "version": 0, "score": score, "payload": collection.points[id]["payload"]}
            for id, score in ranked[: body["limit"]]
        ]
        return _answer({"points": points})

    def _rank(self, collection: _Collection, body: dict[str, Any]) -> list[tuple[str, float]]:
        filter = body.get("filter")
        candidates = {id: point for id, point in collection.points.items() if _filter(point["payload"], filter)}
        query = body["query"]
        if "prefetch" in body:
            if query != {"fusion": "rrf"}:
                raise _Refused("Wrong input: only rrf fusion is faked")
            fused: dict[str, float] = {}
            for prefetch in body["prefetch"]:
                ranked = self._rank(collection, {**prefetch, "filter": prefetch.get("filter")})[: prefetch["limit"]]
                for rank, (id, _) in enumerate(ranked):
                    if id in candidates:
                        fused[id] = fused.get(id, 0.0) + 1.0 / (rank + 2)
            return sorted(fused.items(), key=lambda item: -item[1])
        if isinstance(query, dict) and "text" in query:
            if not self._scores_text():
                raise _Refused("Format error in JSON body: Expected some form of vector, id, or a type of query")
            return self._bm25(collection, body["using"], query["text"], candidates)
        if len(query) != collection.size:
            raise _Refused(f"Wrong input: Vector dimension error: expected dim: {collection.size}, got {len(query)}")
        scored = [(id, self._score(collection.distance, query, point["vector"])) for id, point in candidates.items()]
        if collection.distance == "Euclid":
            return sorted(scored, key=lambda item: item[1])
        return sorted(scored, key=lambda item: -item[1])

    @staticmethod
    def _score(distance: str, a: list[float], b: list[float]) -> float:
        if distance == "Euclid":
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        if distance == "Dot":
            return dot
        norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return dot / norms if norms else 0.0

    def _bm25(
        self, collection: _Collection, field_name: str, text: str, candidates: dict[str, dict[str, Any]]
    ) -> list[tuple[str, float]]:
        index = collection.payload_schema.get(field_name)
        if index is None or index["data_type"] != "text":
            raise _Refused(f"Bad request: A text query needs a text index on `{field_name}`, which has none")
        if not index["params"].get("scoring"):
            raise _Refused(
                f"Bad request: The text index on `{field_name}` does not score: set `scoring` on it to query it"
            )
        documents = {
            id: Counter(_TOKEN.findall(str(point["payload"].get(field_name, "")).lower()))
            for id, point in collection.points.items()
        }
        average = sum(sum(tokens.values()) for tokens in documents.values()) / max(len(documents), 1)
        terms = set(_TOKEN.findall(text.lower()))
        scored = []
        for id in candidates:
            tokens, length, score = documents[id], sum(documents[id].values()), 0.0
            for term in terms:
                frequency = tokens[term]
                if not frequency:
                    continue
                having = sum(1 for other in documents.values() if other[term])
                idf = math.log(1 + (len(documents) - having + 0.5) / (having + 0.5))
                score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / max(average, 1)))
            if score > 0:
                scored.append((id, score))
        return sorted(scored, key=lambda item: -item[1])
