"""The Qdrant adapter: the requests it sends, how it reads Qdrant's answers, and what its errors carry.

It runs against ``FakeQdrant``, whose shapes were checked against a Qdrant
1.20.3 server; the conformance suite runs the same calls against a real one.
"""

import json
import math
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
    DistanceMismatchError,
    MissingSettingError,
    NotFoundError,
    Point,
    ProviderError,
    ProviderTimeoutError,
    WriteNotConfirmedError,
    and_,
    eq,
    in_,
    or_,
)
from any_vector._http import USER_AGENT
from any_vector.providers import qdrant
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
        with pytest.raises(DistanceMismatchError) as caught:
            await store.create_collection("docs", dimension=2, distance=Distance.COSINE)
        with pytest.raises(DimensionMismatchError):
            await store.create_collection("docs", dimension=3, distance=Distance.COSINE)
    assert (caught.value.expected, caught.value.actual, caught.value.tag) == ("dot", "cosine", "distance_mismatch")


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


WRITES: list[tuple[str, Callable[[AnyVector], Any]]] = [
    ("upsert", lambda store: store.upsert("docs", [Point(id="a", vector=[1.0, 0.0])])),
    ("delete", lambda store: store.delete("docs", ["a"])),
    ("delete_where", lambda store: store.delete_where("docs", eq("file_id", "f1"))),
    ("index", lambda store: store.create_collection("docs", dimension=2, indexed_keys=["page"])),
    ("ensure_indexes", lambda store: store.ensure_indexes("docs", ["page"])),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "reported"),
    [
        ("acknowledged", "acknowledged"),
        ("wait_timeout", "wait_timeout"),
        ("x", None),
        (["completed"], None),
        ({"a": 1}, None),
    ],
)
@pytest.mark.parametrize(("call", "write"), WRITES, ids=[name for name, _ in WRITES])
async def test_a_write_the_server_did_not_confirm_is_an_error(
    call: str, write: Callable[[AnyVector], Any], state: str, reported: str | None
) -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2)
        server.write_status = state
        with pytest.raises(WriteNotConfirmedError) as caught:
            await write(store)
    # An unknown answer is not quoted back.
    assert (caught.value.tag, caught.value.state, caught.value.status) == ("write_not_confirmed", reported, 200)


def _answers(result: Any) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(200, json={"version": "1.20.3"})
        return httpx.Response(200, json={"status": "ok"} if result is ... else {"result": result})

    return handler


@pytest.mark.asyncio
async def test_an_answer_without_a_result_is_invalid_not_success() -> None:
    async with _answering(_answers(...), capabilities=list(Capability)) as store:
        for call in (
            store.drop_collection("docs"),
            store.delete("docs", ["a"]),
            store.upsert("docs", [Point(id="a", vector=[1.0])]),
            store.count("docs"),
        ):
            with pytest.raises(ProviderError) as caught:
                await call
            assert caught.value.tag == "invalid_response"


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, {}, "true", 1])
async def test_a_drop_answered_without_a_boolean_is_invalid_not_absent(result: Any) -> None:
    async with _answering(_answers(result), capabilities=list(Capability)) as store:
        with pytest.raises(ProviderError) as caught:
            await store.drop_collection("docs")
        assert caught.value.tag == "invalid_response"


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [10**400, "NaN", "Infinity"])
async def test_a_score_that_is_not_a_finite_number_is_an_unexpected_response(score: Any) -> None:
    point = '{"id": "x", "score": %s, "payload": {"_id": "a", "text": "", "metadata": {}}}' % score

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=('{"result": {"points": [%s]}}' % point).encode())

    async with _answering(handler) as store:
        with pytest.raises(ProviderError) as caught:
            await store.search("docs", [1.0, 0.0], limit=1)
    assert caught.value.tag == "unexpected_response"


@pytest.mark.asyncio
async def test_scores_out_of_order_for_any_distance_are_an_unexpected_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200, json={"result": {"config": {"params": {"vectors": {"size": 2, "distance": "Euclid"}}}}}
            )
        hits = [
            {"id": "x", "score": score, "payload": {"_id": id, "text": "", "metadata": {}}}
            for id, score in (("a", -1.0), ("b", 2.0))
        ]
        return httpx.Response(200, json={"result": {"points": hits}})

    async with _answering(handler) as store:
        # Negative, so not Euclidean distances, and rising, so not similarities: no conversion, no division.
        with pytest.raises(ProviderError) as caught:
            await store.search("docs", [1.0, 0.0], limit=2)
    assert caught.value.tag == "unexpected_response"


def test_metadata_holds_finite_numbers_only() -> None:
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            Point(id="a", vector=[1.0], metadata={"score": value})
    assert Point(id="a", vector=[1.0], metadata={"score": 0.5, "page": 1, "ok": True}).metadata == {
        "score": 0.5,
        "page": 1,
        "ok": True,
    }


@pytest.mark.asyncio
async def test_a_point_changed_after_it_was_built_is_checked_again_before_any_request() -> None:
    server = FakeQdrant()
    point = Point(id="a", vector=[1.0, 0.0])
    point.metadata["score"] = math.nan
    async with _store(server, capabilities=list(Capability)) as store:
        with pytest.raises(ValueError):
            await store.upsert("docs", [Point(id="b", vector=[0.0, 1.0]), point])
    assert server.requests == []


def _emptied_and() -> Any:
    filter = and_(eq("file_id", "f1"))
    filter.clauses.clear()
    return filter


def _in_with_a_boolean() -> Any:
    filter = in_("page", [1])
    filter.values.append(True)  # type: ignore[arg-type]
    return filter


def _nested_mixed_in() -> Any:
    filter = or_(eq("file_id", "f1"), and_(in_("page", [1])))
    filter.clauses[1].clauses[0].values.append("one")  # type: ignore[union-attr,arg-type]
    return filter


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [_emptied_and, _in_with_a_boolean, _nested_mixed_in])
async def test_a_filter_changed_after_it_was_built_is_refused_before_any_request(changed: Callable[[], Any]) -> None:
    server = FakeQdrant()
    async with _store(server, capabilities=list(Capability)) as store:
        with pytest.raises(ValueError):
            await store.delete_where("docs", changed())
        with pytest.raises(ValueError):
            await store.count("docs", changed())
        with pytest.raises(ValueError):
            await store.search("docs", [1.0, 0.0], limit=1, filter=changed())
    assert server.requests == []


@pytest.mark.asyncio
async def test_a_bad_argument_is_refused_before_the_capability_probe() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        with pytest.raises(ValueError):
            await store.keyword_search("docs", " ", limit=1)
        with pytest.raises(ValueError):
            await store.keyword_search("docs", "word", limit=0)
        with pytest.raises(ValueError):
            await store.keyword_search("docs", "word", limit=1, filter=_emptied_and())
        with pytest.raises(ValueError):
            await store.hybrid_search("docs", [math.nan], "word", limit=1)
        with pytest.raises(ValueError):
            await store.hybrid_search("no/slash", [1.0], "word", limit=1)
        with pytest.raises(ValueError):
            await store.count("docs", {"op": "and", "clauses": []})  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await store.delete_where("no/slash", eq("file_id", "f1"))
    assert server.requests == []


@pytest.mark.asyncio
async def test_a_kept_distance_is_read_again_once_its_lifetime_has_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(qdrant, "_clock", lambda: now[0])
    server = FakeQdrant()

    def reads() -> int:
        return sum(1 for r in server.requests if r.method == "GET" and r.url.path == "/collections/docs")

    async with _store(server) as store, _store(server) as other:
        await store.create_collection("docs", dimension=2, distance=Distance.EUCLIDEAN)
        await store.upsert("docs", [Point(id="a", vector=[2.0, 0.0])])
        # Another client makes it again as dot: one hit scoring 2, which a Euclidean distance could also be.
        await other.drop_collection("docs")
        await other.create_collection("docs", dimension=2, distance=Distance.DOT)
        await other.upsert("docs", [Point(id="a", vector=[2.0, 0.0])])
        before = reads()
        now[0] += qdrant.DISTANCE_LIFETIME - 1
        # Within the lifetime the kept distance is used, which is the documented limit.
        assert [hit.score for hit in await store.search("docs", [1.0, 0.0], limit=1)] == [pytest.approx(1 / 3)]
        assert reads() == before
        now[0] += 1
        assert [hit.score for hit in await store.search("docs", [1.0, 0.0], limit=1)] == [pytest.approx(2.0)]
        assert reads() == before + 1


@pytest.mark.asyncio
async def test_probe_forgets_the_kept_distances() -> None:
    server = FakeQdrant()
    async with _store(server) as store:
        await store.create_collection("docs", dimension=2, distance=Distance.DOT)
        await store.upsert("docs", [Point(id="a", vector=[2.0, 0.0])])
        await store.search("docs", [1.0, 0.0], limit=1)
        await store.probe()
        before = len(server.requests)
        await store.search("docs", [1.0, 0.0], limit=1)
    assert [r.url.path for r in server.requests[before:]] == ["/collections/docs/points/query", "/collections/docs"]


# Recorded from Qdrant v1.19.0 and v1.20.3, which answer alike: a points request on a missing collection.
_MISSING = {"status": {"error": "Not found: Collection `docs` doesn't exist!"}, "time": 0.000049457}


def _missing_or(other: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/collections/docs"):
            return other
        return FakeQdrant().handle(request)

    return handler


@pytest.mark.asyncio
async def test_only_qdrants_own_answer_for_the_collection_asked_about_is_not_found() -> None:
    async with _answering(_missing_or(httpx.Response(404, json=_MISSING))) as store:
        with pytest.raises(NotFoundError):
            await store.delete("docs", ["a"])
        with pytest.raises(NotFoundError):
            await store.delete_where("docs", eq("file_id", "f"))
        with pytest.raises(NotFoundError):
            await store.count("docs")


@pytest.mark.parametrize(
    "response",
    [
        # Recorded: Qdrant itself on a route it does not have, and what a proxy that cannot route sends.
        httpx.Response(404),
        httpx.Response(404, text="<html><body>404 Not Found</body></html>"),
        httpx.Response(404, json={"message": "no Route matched with those values"}),
        # Qdrant's shape, but about another collection than the one asked about.
        httpx.Response(404, json={"status": {"error": "Not found: Collection `other` doesn't exist!"}}),
    ],
)
@pytest.mark.asyncio
async def test_any_other_404_is_an_invalid_response_not_a_missing_collection(response: httpx.Response) -> None:
    async with _answering(_missing_or(response)) as store:
        for call in (
            store.delete("docs", ["a"]),
            store.delete_where("docs", eq("file_id", "f")),
            store.drop_collection("docs"),
        ):
            with pytest.raises(ProviderError) as caught:
                await call
            assert not isinstance(caught.value, NotFoundError)
            assert caught.value.tag == "invalid_response"


@pytest.mark.asyncio
async def test_dropping_a_missing_collection_answers_false_as_qdrant_does() -> None:
    # Recorded: v1.19.0 and v1.20.3 answer DELETE on a missing collection with 200 and false.
    answer = httpx.Response(200, json={"result": False, "status": "ok", "time": 0.000160037})
    async with _answering(_missing_or(answer)) as store:
        assert await store.drop_collection("docs") is False
