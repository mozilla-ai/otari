"""The Qdrant adapter: the requests it sends, how it reads Qdrant's answers, and what its errors carry.

It runs against ``FakeQdrant``, whose shapes were checked against a Qdrant
1.20.3 server; the conformance suite runs the same calls against a real one.
"""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from qdrant_fake import FakeQdrant

from any_vector import (
    AnyVector,
    AuthenticationError,
    Capability,
    DimensionMismatchError,
    Distance,
    MissingSettingError,
    Point,
    ProviderError,
    ProviderTimeoutError,
    and_,
    eq,
    in_,
    or_,
)
from any_vector._http import USER_AGENT
from any_vector.providers.qdrant import ID_NAMESPACE, parse_version, point_id, to_qdrant_filter

BASE = "http://qdrant.test:6333"
KEY = "sentinel-key-4b1e9c"


@asynccontextmanager
async def _store(server: FakeQdrant, **kwargs: Any) -> AsyncIterator[AnyVector]:
    async with httpx.AsyncClient(transport=server.transport()) as client:
        async with AnyVector.create("qdrant", api_base=BASE, client=client, **kwargs) as store:
            yield store


@asynccontextmanager
async def _answering(handler: Callable[[httpx.Request], httpx.Response], **kwargs: Any) -> AsyncIterator[AnyVector]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with AnyVector.create("qdrant", api_base=BASE, client=client, **kwargs) as store:
            yield store


def _body(request: httpx.Request) -> Any:
    return json.loads(request.content)


def test_metadata() -> None:
    metadata = AnyVector.get_provider_metadata("qdrant")
    assert (metadata.tier, metadata.requires_api_key) == ("production", False)
    assert metadata.capabilities == frozenset(Capability)


def test_needs_an_http_api_base() -> None:
    with pytest.raises(MissingSettingError):
        AnyVector.create("qdrant")
    with pytest.raises(ValueError):
        AnyVector.create("qdrant", api_base="localhost:6333")


def test_repr_carries_neither_key_nor_url() -> None:
    store = AnyVector.create("qdrant", api_base=BASE, api_key=KEY)
    assert KEY not in repr(store) and "qdrant.test" not in repr(store)


def test_every_id_a_uuid_included_is_stored_under_its_uuid5() -> None:
    canonical = "6f3d1c5e-7a1b-5b8e-9c2d-4e0f1a2b3c4d"
    assert str(ID_NAMESPACE) == canonical
    assert point_id(canonical) != canonical
    assert point_id("file-1:0") == point_id("file-1:0") != point_id("file-1:1")


@pytest.mark.asyncio
async def test_an_id_shaped_like_another_records_point_id_never_reaches_that_record() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [Point(id="a", vector=[1.0, 0.0], text="the real a")])
        stored_as = point_id("a")
        assert await store.fetch("docs", [stored_as]) == []
        await store.delete("docs", [stored_as])
        await store.upsert("docs", [Point(id=stored_as, vector=[0.0, 1.0], text="impostor")])
        [record] = await store.fetch("docs", ["a"])
        assert record.text == "the real a"
        assert [r.text for r in await store.fetch("docs", [stored_as])] == ["impostor"]
        assert await store.count("docs") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [[1], [None], [""], ["x" * 257], "abc"])
async def test_ids_to_fetch_or_delete_are_held_to_the_rules_of_a_point_id(ids: Any) -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        with pytest.raises(ValueError):
            await store.fetch("docs", ids)
        with pytest.raises(ValueError):
            await store.delete("docs", ids)
    assert server.requests == []


def test_in_refuses_booleans_and_eq_keeps_its_type() -> None:
    with pytest.raises(ValueError):
        in_("public", [True])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        in_("page", ["1", 2])  # type: ignore[arg-type]
    assert eq("public", True).value is True
    assert eq("page", 1).value == 1 and eq("page", 1).value is not True
    assert to_qdrant_filter(in_("page", [1, 2])) == {"must": [{"key": "metadata.page", "match": {"any": [1, 2]}}]}


@pytest.mark.asyncio
async def test_every_delete_waits_for_the_server_to_apply_it() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        await store.delete("docs", ["a"])
        await store.delete_where("docs", eq("file_id", "f1"))
    deletes = [r for r in server.requests if r.url.path == "/collections/docs/points/delete"]
    assert len(deletes) == 2
    assert all(r.url.params.get("wait") == "true" for r in deletes)
    writes = [r for r in server.requests if r.method == "PUT" and r.url.path.startswith("/collections/docs/")]
    assert writes and all(r.url.params.get("wait") == "true" for r in writes)


@pytest.mark.parametrize(
    ("version", "parsed"),
    [("1.20.3", (1, 20)), ("1.9.0", (1, 9)), ("2.0.0-rc1", (2, 0)), ("dev", None), (None, None), (120, None)],
)
def test_parse_version(version: Any, parsed: tuple[int, int] | None) -> None:
    assert parse_version(version) == parsed


def test_filters_translate_to_qdrant_conditions_on_metadata() -> None:
    assert to_qdrant_filter(eq("file_id", "f1")) == {"must": [{"key": "metadata.file_id", "match": {"value": "f1"}}]}
    assert to_qdrant_filter(in_("page", [1, 2])) == {"must": [{"key": "metadata.page", "match": {"any": [1, 2]}}]}
    assert to_qdrant_filter(and_(eq("a", True), or_(eq("b", 1), in_("c", ["x"])))) == {
        "must": [
            {"key": "metadata.a", "match": {"value": True}},
            {
                "should": [
                    {"key": "metadata.b", "match": {"value": 1}},
                    {"key": "metadata.c", "match": {"any": ["x"]}},
                ]
            },
        ]
    }


@pytest.mark.parametrize("key", ["", "a.b", "1abc", "has space", "x" * 65])
def test_a_metadata_key_that_could_be_read_as_a_path_is_refused(key: str) -> None:
    with pytest.raises(ValueError):
        eq(key, "v")
    with pytest.raises(ValueError):
        Point(id="p", vector=[1.0], metadata={key: "v"})


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["../admin", "a/b", "", "x" * 129, "with space"])
async def test_a_collection_name_that_is_not_safe_in_a_path_is_refused_before_any_request(name: str) -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        with pytest.raises(ValueError):
            await store.describe_collection(name)
    assert server.requests == []


@pytest.mark.asyncio
async def test_requests_carry_the_key_header_and_the_user_agent() -> None:
    server = FakeQdrant(api_key=KEY)
    async with _store(server, api_key=KEY) as store:
        await store.create_collection("docs", dimension=2)
    assert server.requests
    for request in server.requests:
        assert request.headers["api-key"] == KEY
        assert request.headers["User-Agent"] == USER_AGENT
        assert "Authorization" not in request.headers


@pytest.mark.asyncio
async def test_without_a_key_no_key_header_is_sent() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
    assert all("api-key" not in request.headers for request in server.requests)


@pytest.mark.asyncio
async def test_create_collection_sends_the_shape_and_a_bm25_index_in_the_chosen_language() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        info = await store.create_collection(
            "docs", dimension=3, distance=Distance.EUCLIDEAN, keyword_language="English", indexed_keys=["file_id"]
        )
    assert (info.dimension, info.distance, info.count) == (3, Distance.EUCLIDEAN, 0)
    create = next(r for r in server.requests if r.method == "PUT" and r.url.path == "/collections/docs")
    assert _body(create) == {"vectors": {"size": 3, "distance": "Euclid"}}
    indexes = [_body(r) for r in server.requests if r.url.path == "/collections/docs/index"]
    assert indexes == [
        {
            "field_name": "text",
            "field_schema": {
                "type": "text",
                "tokenizer": "word",
                "lowercase": True,
                "scoring": True,
                "stemmer": {"type": "snowball", "language": "english"},
                "stopwords": "english",
            },
        },
        {"field_name": "metadata.file_id", "field_schema": "keyword"},
    ]
    assert all(r.url.params.get("wait") == "true" for r in server.requests if r.url.path.endswith("/index"))


@pytest.mark.asyncio
async def test_below_v1_20_keyword_and_hybrid_are_not_declared_and_no_bm25_index_is_built() -> None:
    server = FakeQdrant(version="1.19.2")
    async with _store(server) as store:
        assert await store.probe() == {Capability.DELETE_BY_FILTER, Capability.COUNT_BY_FILTER}
        await store.create_collection("docs", dimension=2)
    assert not [r for r in server.requests if r.url.path.endswith("/index")]


@pytest.mark.asyncio
async def test_a_version_that_does_not_parse_declares_no_keyword_search() -> None:
    async with _store(FakeQdrant(version="dev")) as store:
        assert Capability.KEYWORD_SEARCH not in await store.probe()


@pytest.mark.asyncio
async def test_a_collection_made_before_an_upgrade_gets_its_bm25_index_when_ensured_again() -> None:
    server = FakeQdrant(version="1.19.0")
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
    server.version = "1.20.0"
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        assert await store.keyword_search("docs", "anything", limit=1) == []
    assert "text" in server.collections["docs"].payload_schema


@pytest.mark.asyncio
async def test_a_collection_created_by_someone_else_in_between_is_compared_not_refused() -> None:
    server = FakeQdrant()
    created: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # The first look finds nothing; another caller creates it before this one does.
        if request.method == "GET" and request.url.path == "/collections/docs" and not created:
            created.append("seen")
            server.handle(
                httpx.Request("PUT", f"{BASE}/collections/docs", json={"vectors": {"size": 2, "distance": "Cosine"}})
            )
            return httpx.Response(404, json={"status": {"error": "Not found: Collection `docs` doesn't exist!"}})
        return server.handle(request)

    async with _answering(handler) as store:
        info = await store.create_collection("docs", dimension=2)
    assert info.dimension == 2


@pytest.mark.asyncio
async def test_a_collection_with_another_distance_is_a_mismatch() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2, distance=Distance.DOT)
        with pytest.raises(DimensionMismatchError) as caught:
            await store.create_collection("docs", dimension=2, distance=Distance.COSINE)
    assert (caught.value.expected, caught.value.actual) == (2, 2)


@pytest.mark.asyncio
async def test_upsert_stores_the_written_id_text_and_metadata_and_waits() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [Point(id="f1:0", vector=[1.0, 0.0], text="hello", metadata={"file_id": "f1"})])
    upsert = next(r for r in server.requests if r.method == "PUT" and r.url.path == "/collections/docs/points")
    assert upsert.url.params["wait"] == "true"
    assert _body(upsert) == {
        "points": [
            {
                "id": point_id("f1:0"),
                "vector": [1.0, 0.0],
                "payload": {"_id": "f1:0", "text": "hello", "metadata": {"file_id": "f1"}},
            }
        ]
    }


@pytest.mark.asyncio
async def test_upsert_sends_large_writes_in_batches() -> None:
    server = FakeQdrant()
    points = [Point(id=f"p{i}", vector=[1.0, float(i)]) for i in range(600)]
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", points)
        assert await store.count("docs") == 600
    batches = [len(_body(r)["points"]) for r in server.requests if r.method == "PUT" and r.url.path.endswith("/points")]
    assert batches == [256, 256, 88]


@pytest.mark.asyncio
async def test_an_empty_write_or_read_sends_nothing() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.upsert("docs", [])
        await store.delete("docs", [])
        assert await store.fetch("docs", []) == []
    assert server.requests == []


@pytest.mark.asyncio
async def test_search_sends_the_vector_limit_and_filter_through_the_query_api() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        await store.search("docs", [0.5, 0.5], limit=3, filter=eq("file_id", "f1"))
    query = next(r for r in server.requests if r.url.path == "/collections/docs/points/query")
    assert _body(query) == {
        "query": [0.5, 0.5],
        "limit": 3,
        "with_payload": True,
        "with_vector": False,
        "filter": {"must": [{"key": "metadata.file_id", "match": {"value": "f1"}}]},
    }


@pytest.mark.asyncio
async def test_euclidean_distances_become_scores_where_higher_is_better() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2, distance=Distance.EUCLIDEAN)
        await store.upsert("docs", [Point(id="near", vector=[1.0, 0.0]), Point(id="far", vector=[4.0, 4.0])])
        hits = await store.search("docs", [1.0, 0.0], limit=2)
    assert [hit.id for hit in hits] == ["near", "far"]
    assert hits[0].score == 1.0
    assert hits[1].score == pytest.approx(1.0 / (1.0 + 5.0))


@pytest.mark.asyncio
async def test_hybrid_search_prefetches_both_sides_under_the_filter_and_fuses_with_rrf() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        await store.hybrid_search("docs", [1.0, 0.0], "revenue", limit=2, filter=eq("file_id", "f1"))
    query = _body(next(r for r in server.requests if r.url.path == "/collections/docs/points/query"))
    qdrant_filter = {"must": [{"key": "metadata.file_id", "match": {"value": "f1"}}]}
    assert query["query"] == {"fusion": "rrf"}
    assert query["prefetch"] == [
        {"query": [1.0, 0.0], "limit": 20, "filter": qdrant_filter},
        {"query": {"text": "revenue"}, "using": "text", "limit": 20, "filter": qdrant_filter},
    ]
    assert (query["limit"], query["filter"]) == (2, qdrant_filter)


@pytest.mark.asyncio
async def test_a_blank_keyword_query_is_refused() -> None:
    async with _store(FakeQdrant()) as store:
        with pytest.raises(ValueError):
            await store.keyword_search("docs", "  ", limit=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1, True])
async def test_a_limit_below_one_is_refused(limit: int) -> None:
    async with _store(FakeQdrant()) as store:
        with pytest.raises(ValueError):
            await store.search("docs", [1.0], limit=limit)


@pytest.mark.asyncio
async def test_a_refused_key_is_an_authentication_error_that_does_not_quote_it() -> None:
    server = FakeQdrant(api_key="the-right-key")
    async with _store(server, api_key=KEY) as store:
        with pytest.raises(AuthenticationError) as caught:
            await store.probe()
    assert (caught.value.status, caught.value.tag) == (401, "authentication")
    assert KEY not in str(caught.value) and KEY not in repr(caught.value)


@pytest.mark.asyncio
async def test_a_timeout_is_a_typed_error_without_the_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timed out reading {request.url}", request=request)

    async with _answering(handler, api_key=KEY) as store:
        with pytest.raises(ProviderTimeoutError) as caught:
            await store.describe_collection("docs")
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert "qdrant.test" not in str(caught.value)


@pytest.mark.asyncio
async def test_a_network_failure_does_not_carry_the_original_exception() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url} with {request.headers['api-key']}", request=request)

    async with _answering(handler, api_key=KEY) as store:
        with pytest.raises(ProviderError) as caught:
            await store.describe_collection("docs")
    assert caught.value.tag == "network"
    assert caught.value.__context__ is None
    assert KEY not in str(caught.value)


@pytest.mark.asyncio
async def test_a_redirect_is_not_followed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"Location": "https://elsewhere.example/"})

    async with _answering(handler, api_key=KEY) as store:
        with pytest.raises(ProviderError) as caught:
            await store.describe_collection("docs")
    assert (caught.value.status, caught.value.tag) == (307, "http_error")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "tag"), [(400, "bad_request"), (409, "conflict"), (429, "rate_limited"), (500, "server_error")]
)
async def test_an_error_body_becomes_a_tag_and_is_never_quoted(status: int, tag: str) -> None:
    secret = "chunk text a tenant wrote"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"status": {"error": f"Wrong input: {secret}"}})

    async with _answering(handler) as store:
        with pytest.raises(ProviderError) as caught:
            await store.count("docs")
    assert (caught.value.status, caught.value.tag) == (status, tag)
    assert secret not in str(caught.value)


@pytest.mark.asyncio
async def test_a_point_this_library_did_not_write_is_refused_without_quoting_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = {"_id": "x", "text": "t", "metadata": {"nested": {"secret": "tenant data"}}}
        point = {"id": point_id("x"), "score": 0.9, "payload": payload}
        return httpx.Response(200, json={"result": {"points": [point]}, "status": "ok"})

    async with _answering(handler, capabilities=[]) as store:
        with pytest.raises(ProviderError) as caught:
            await store.search("docs", [1.0], limit=1)
    assert caught.value.tag == "foreign_point"
    assert "tenant data" not in str(caught.value)
