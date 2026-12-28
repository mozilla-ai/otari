"""An in-memory Pinecone project that answers the REST calls the adapter makes, as the service did on 2026-12-28.

It serves the control plane and every index's own host, and holds requests to the limits the service enforces, with
its statuses and message shapes. Reads lag writes as they do there: a write joins a namespace's log, and a search
or a fetch sees it only after ``lag`` more searches of that namespace.
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

_WORD = re.compile(r"\w+")
_TOKEN = re.compile(r"[^\s\-_/+=.,;:!?()\[\]{}'\"<>|&%$#@*~^`\\]+")
CONTROL = "api.pinecone.io"


@dataclass
class _Namespace:
    applied: dict[str, dict[str, Any]] = field(default_factory=dict)
    seen: dict[str, dict[str, Any]] = field(default_factory=dict)
    written: int = 0
    read: int = 0
    behind: int = 0


@dataclass
class _Index:
    model: dict[str, Any]
    namespaces: dict[str, _Namespace] = field(default_factory=dict)
    polls: int = 0


def _fail(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": message}, "status": status})


def _rpc(status: int, code: int, message: str) -> httpx.Response:
    return httpx.Response(status, json={"code": code, "message": message, "details": []})


class _Refused(Exception):
    pass


def _same(value: Any, wanted: Any) -> bool:
    return value is not None and isinstance(value, bool) == isinstance(wanted, bool) and value == wanted


def _matches(document: dict[str, Any], filter: dict[str, Any]) -> bool:
    for key, condition in filter.items():
        if key == "$and":
            held = all(_matches(document, clause) for clause in condition)
        elif key == "$or":
            held = any(_matches(document, clause) for clause in condition)
        else:
            [(operator, wanted)] = condition.items()
            assert operator in ("$eq", "$in")
            held = any(_same(document.get(key), one) for one in (wanted if operator == "$in" else [wanted]))
        if not held:
            return False
    return True


def _floats(value: Any) -> Any:
    return float(value) if isinstance(value, int) and not isinstance(value, bool) else value


class FakePinecone:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        lag: int = 1,
        ready_after: int = 1,
        max_indexes: int = 5,
        max_namespaces: int = 100,
    ) -> None:
        self.api_key = api_key
        self.lag = lag
        self.ready_after = ready_after
        self.max_indexes = max_indexes
        self.max_namespaces = max_namespaces
        # What a free plan offers; a test may add others.
        self.regions = {"us-east-1"}
        self.indexes: dict[str, _Index] = {}
        self.requests: list[httpx.Request] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def namespaces(self, name: str) -> list[str]:
        """The names of the indexes that hold this namespace."""
        return [index for index, held in self.indexes.items() if name in held.namespaces]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.url.scheme == "https"
        assert request.headers["X-Pinecone-Api-Version"] == "2026-10"
        if self.api_key is not None and request.headers.get("Api-Key") != self.api_key:
            return _fail(401, "UNAUTHENTICATED", "Invalid API key")
        body = json.loads(request.content) if request.content else {}
        if request.url.host == CONTROL:
            return self._control(request.method, request.url.path, body)
        for index in self.indexes.values():
            if index.model["host"] == request.url.host and index.model["status"]["ready"]:
                if len(request.content) > 2_000_000:
                    return _fail(413, "PAYLOAD_TOO_LARGE", "Request body is too large. Send fewer items per request.")
                try:
                    return self._data(index, request.method, request.url.path, body)
                except _Refused as refused:
                    return _fail(400, "INVALID_ARGUMENT", str(refused))
        raise httpx.ConnectError("name not known", request=request)

    def _control(self, method: str, path: str, body: dict[str, Any]) -> httpx.Response:
        name = path.removeprefix("/indexes").strip("/")
        for index in self.indexes.values():
            index.polls += 1
            if index.polls > self.ready_after and index.model["status"]["state"] == "Initializing":
                index.model["status"] = {"ready": True, "state": "Ready"}
        if method == "GET" and not name:
            models = [index.model for index in self.indexes.values()]
            return httpx.Response(200, json={"indexes": models, "incompatible_indexes": []})
        if method == "GET":
            if name not in self.indexes:
                return _fail(404, "NOT_FOUND", f"Resource {name} not found")
            return httpx.Response(200, json=self.indexes[name].model)
        assert (method, name) == ("POST", "")
        return self._create(body)

    def _create(self, body: dict[str, Any]) -> httpx.Response:
        name, deployment, fields = body["name"], body["deployment"], body["schema"]["fields"]
        assert re.fullmatch(r"[a-z0-9]([a-z0-9-]{0,43}[a-z0-9])?", name)
        if name in self.indexes:
            return _fail(409, "ALREADY_EXISTS", "Resource  already exists")
        where = f"cloud: {deployment['cloud']} region: {deployment['region']}"
        if deployment["region"] == "nowhere-1":
            return _fail(404, "NOT_FOUND", f"Resource {where} not found")
        if deployment["region"] not in self.regions:
            return _fail(400, "INVALID_ARGUMENT", "Bad request: Your free plan does not support indexes in the region.")
        if len(self.indexes) >= self.max_indexes:
            message = f"You've reached the max serverless indexes allowed in project Default ({self.max_indexes})."
            return _fail(403, "FORBIDDEN", f"Request failed. {message}")
        model = {
            "name": name,
            "host": f"{name}-abc1234.svc.example-0000.pinecone.io",
            "status": {"ready": False, "state": "Initializing"},
            "deployment": deployment,
            "schema": {"fields": fields},
            "tags": body.get("tags"),
            "deletion_protection": "disabled",
        }
        self.indexes[name] = _Index(model)
        return httpx.Response(201, json=model)

    def _data(self, index: _Index, method: str, path: str, body: dict[str, Any]) -> httpx.Response:
        dense = index.model["schema"]["fields"]["embedding"]
        if path == "/describe_index_stats":
            return httpx.Response(200, json={"dimension": dense["dimension"], "metric": dense["metric"]})
        if path == "/namespaces":
            name = body["name"]
            if name in index.namespaces:
                return _rpc(409, 6, f"Namespace '{name}' already exists on index '{index.model['name']}'")
            if len(index.namespaces) >= self.max_namespaces:
                limit = f"You've reached the max namespaces allowed in serverless index ({self.max_namespaces})."
                return _rpc(400, 3, f"Request failed. {limit}")
            index.namespaces[name] = _Namespace()
            return httpx.Response(200, json={"name": name, "record_count": "0", "size_bytes": "0"})
        _, _, name, *rest = path.split("/")
        held = index.namespaces.get(name)
        if not rest:
            if held is None:
                return _rpc(404, 5, "Namespace not found")
            if method == "DELETE":
                del index.namespaces[name]
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"name": name, "record_count": str(len(held.applied)), "size_bytes": "0"})
        call = rest[1]
        if call == "upsert":
            for document in body["documents"]:
                self._check(document, dense["dimension"])
            held = index.namespaces.setdefault(name, _Namespace())
            for document in body["documents"]:
                held.applied[document["_id"]] = {key: _floats(value) for key, value in document.items()}
            return self._written(held, {"upserted_count": len(body["documents"])})
        if call == "delete":
            if held is None:
                return _fail(404, "NOT_FOUND", "Namespace not found")
            assert len(body) == 1
            if "ids" in body:
                assert len(body["ids"]) <= 1000
                gone = [id for id in body["ids"] if id in held.applied]
            else:
                gone = [id for id, document in held.applied.items() if _matches(document, body["filter"])]
            for id in gone:
                del held.applied[id]
            return self._written(held, {"matched_records": len(gone)} if "filter" in body else {})
        if call == "fetch":
            assert len(body["ids"]) <= 1000
            seen = {} if held is None else self._read_now(held)
            found = {id: seen[id] for id in body["ids"] if id in seen}
            return httpx.Response(200, json={"documents": found, "namespace": name})
        assert call == "search"
        return self._search(held, name, dense, body)

    def _read_now(self, held: _Namespace) -> dict[str, dict[str, Any]]:
        if held.behind == 0:
            held.seen, held.read = dict(held.applied), held.written
        return held.seen

    def _written(self, held: _Namespace, answer: dict[str, Any]) -> httpx.Response:
        held.written += 1
        held.behind = self.lag
        return httpx.Response(202, json=answer, headers={"x-pinecone-request-lsn": str(held.written)})

    def _check(self, document: dict[str, Any], dimension: int) -> None:
        id, text = document["_id"], document.get("text", "")
        assert re.fullmatch(r"[\x01-\x7f]{1,512}", id)
        if len(document["embedding"]) != dimension:
            raise _Refused(f"Vector dimension {len(document['embedding'])} does not match the index {dimension}")
        if not any(document["embedding"]):
            raise _Refused(f"Dense vectors must contain at least one non-zero value. Vector ID '{id}'")
        if len(text.encode()) > 100_000:
            raise _Refused(f"Document with id '{id}': field 'text' is over the per-field limit of 100000 bytes.")
        if len(_WORD.findall(text)) > 10_000:
            raise _Refused(f"Document with id '{id}': field 'text' has more tokens than the limit of 10000.")
        if long := next((token for token in _TOKEN.findall(text) if len(token.encode()) > 1024), None):
            raise _Refused(f"Document with id '{id}': field 'text' contains a token (preview: \"{long[:64]}\")")
        metadata = {key: value for key, value in document.items() if key not in ("_id", "text", "embedding")}
        assert not any(key.startswith(("_", "$")) or not key or len(key.encode()) > 64 for key in metadata)
        if len(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode()) > 40_960:
            raise _Refused("Metadata size exceeds the limit of 40960 bytes per vector")

    def _search(
        self, held: _Namespace | None, name: str, dense: dict[str, Any], body: dict[str, Any]
    ) -> httpx.Response:
        for clause in body["score_by"]:
            if clause["type"] == "dense_vector" and len(clause["values"]) != dense["dimension"]:
                raise _Refused("Values length does not match dimension for vector scoring field 'embedding'")
            if clause["type"] == "text":
                if len(clause["query"].encode()) > 10_000:
                    raise _Refused("Scoring query exceeded the max size limit of 10000 bytes")
                if any(len(token.encode()) > 1024 for token in _TOKEN.findall(clause["query"])):
                    raise _Refused("Text query: text contains a token; max term length is 1024 bytes")
        assert 1 <= body["top_k"] <= 10_000
        if held is None:
            return httpx.Response(200, json={"matches": [], "namespace": name})
        self._read_now(held)
        held.behind = max(held.behind - 1, 0)
        documents = {
            id: document
            for id, document in held.seen.items()
            if "filter" not in body or _matches(document, body["filter"])
        }
        ranked = [self._ranked(held, documents, dense["metric"], clause) for clause in body["score_by"]]
        if len(ranked) == 1:
            scored = ranked[0]
        else:
            constant = body["fusion"].get("rank_constant", 60)
            fused: Counter[str] = Counter()
            for ranking in ranked:
                for rank, (id, _) in enumerate(ranking, start=1):
                    fused[id] += 1 / (constant + rank)
            scored = sorted(fused.items(), key=lambda item: -item[1])
        wanted = body.get("include_fields", [])
        matches = [
            {"_id": id, "_score": score}
            | {key: value for key, value in documents[id].items() if key in wanted and key != "_id"}
            for id, score in scored[: body["top_k"]]
        ]
        headers = {"x-pinecone-max-indexed-lsn": str(held.read)} if held.read else {}
        return httpx.Response(200, json={"matches": matches, "namespace": name}, headers=headers)

    def _ranked(
        self, held: _Namespace, documents: dict[str, dict[str, Any]], metric: str, clause: dict[str, Any]
    ) -> list[tuple[str, float]]:
        if clause["type"] == "text":
            terms = {word.lower() for word in _WORD.findall(clause["query"])}
            total = len(held.seen)
            texts = {id: [word.lower() for word in _WORD.findall(doc.get("text", ""))] for id, doc in held.seen.items()}
            scores = {}
            for id in documents:
                score = 0.0
                for term in terms:
                    having = sum(term in words for words in texts.values())
                    if term in texts[id]:
                        rarity = math.log(1 + (total - having + 0.5) / (having + 0.5))
                        score += rarity * texts[id].count(term) / (texts[id].count(term) + 0.3 + 0.1 * len(texts[id]))
                if score:
                    scores[id] = score
            return sorted(scores.items(), key=lambda item: -item[1])
        query = clause["values"]

        def scored(vector: list[float]) -> float:
            dot: float = sum(a * b for a, b in zip(query, vector, strict=True))
            if metric == "dotproduct":
                return dot
            if metric == "euclidean":
                return float(sum((a - b) ** 2 for a, b in zip(query, vector, strict=True)))
            return dot / (math.hypot(*query) * math.hypot(*vector))

        scores = {id: scored(document["embedding"]) for id, document in documents.items()}
        return sorted(scores.items(), key=lambda item: item[1] if metric == "euclidean" else -item[1])
