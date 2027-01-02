"""The Pinecone adapter: which index and host each call goes to, what it does at the service's limits, and what its
errors carry. It runs against ``FakePinecone``; the conformance suite runs the same calls against the real one.
"""

import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any, cast

import httpx
import pytest
from pinecone_fake import FakePinecone, _Namespace

from any_vector import (
    AnyVector,
    AuthenticationError,
    Capability,
    DimensionMismatchError,
    Distance,
    KeywordIndexError,
    MissingSettingError,
    NotFoundError,
    Point,
    ProviderError,
    and_,
    eq,
    in_,
    or_,
)
from any_vector.providers import pinecone
from any_vector.providers.pinecone import (
    break_long_words,
    index_name,
    join_long_words,
    keyword_query,
    point_id,
    to_pinecone_filter,
)

KEY = "sentinel-key-4b1e9c"


@pytest.fixture(autouse=True)
def slept(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[float]]:
    """The provider's waits, on a clock only they move."""
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(pinecone, "_sleep", sleep)
    monkeypatch.setattr(pinecone, "_clock", lambda: sum(waits))
    monkeypatch.setattr(pinecone, "_locations", pinecone._Locations())
    yield waits


@asynccontextmanager
async def _store(
    service: FakePinecone | Callable[[httpx.Request], httpx.Response], **kwargs: Any
) -> AsyncIterator[AnyVector]:
    transport = service.transport() if isinstance(service, FakePinecone) else httpx.MockTransport(service)
    async with httpx.AsyncClient(transport=transport) as client:
        async with AnyVector.create("pinecone", **{"api_key": KEY, "client": client, **kwargs}) as store:
            yield store


def _point(id: str = "a", text: str = "", **metadata: Any) -> Point:
    return Point(id=id, vector=[1.0, 0.0], text=text, metadata=metadata)


def test_the_address_is_pinecones_own_unless_named_and_the_key_is_required() -> None:
    metadata = AnyVector.get_provider_metadata("pinecone")
    assert (metadata.default_api_base, metadata.default_region) == ("https://api.pinecone.io", "aws/us-east-1")
    with pytest.raises(MissingSettingError):
        AnyVector.create("pinecone")
    assert KEY not in repr(AnyVector.create("pinecone", api_key=KEY))


@pytest.mark.parametrize("region", ["us-east-1", "aws/", "aws/us-east-1/x", "aws/US", "ibm/us-east-1", "aws/a\n"])
def test_a_region_is_a_cloud_and_a_region_of_it(region: str) -> None:
    with pytest.raises(ValueError):
        AnyVector.create("pinecone", api_key=KEY, region=region)


def test_a_provider_without_regions_refuses_one() -> None:
    with pytest.raises(ValueError):
        AnyVector.create("qdrant", api_base="http://qdrant.test", region="aws/us-east-1")


@pytest.mark.parametrize("label", ["", "Otari", "otari-", "a" * 17, "a--b"])
def test_a_label_can_start_an_index_name(label: str) -> None:
    with pytest.raises(ValueError):
        AnyVector.create("pinecone", api_key=KEY, label=label)


def test_index_names_differ_by_label_width_metric_and_region_within_the_length_allowed() -> None:
    assert index_name("otari", 1536, Distance.COSINE, "aws/us-east-1") == "otari-1536-cosine-aws-us-east-1"
    names = {
        index_name(label, dimension, distance, region)
        for label in ("otari", "a" * 16)
        for dimension in (3, 20_000)
        for distance in Distance
        for region in ("aws/us-east-1", "gcp/northamerica-northeast1", "gcp/northamerica-northeast2")
    }
    assert len(names) == 2 * 2 * 3 * 3
    assert all(len(name) <= 45 and not name.endswith("-") for name in names)


@pytest.mark.asyncio
async def test_each_width_gets_one_index_that_its_collections_share() -> None:
    service = FakePinecone()
    async with _store(service, label="otari") as store:
        await store.create_collection("one", dimension=2)
        await store.create_collection("two", dimension=2)
        await store.create_collection("wide", dimension=3)
        assert sorted(service.indexes) == ["otari-2-cosine-aws-us-east-1", "otari-3-cosine-aws-us-east-1"]
        assert service.namespaces("one") == service.namespaces("two") == ["otari-2-cosine-aws-us-east-1"]
        assert service.namespaces("wide") == ["otari-3-cosine-aws-us-east-1"]
        # The indexes stay when the last collection goes.
        for name in ("one", "two", "wide"):
            assert await store.drop_collection(name)
        assert len(service.indexes) == 2


@pytest.mark.asyncio
async def test_a_collection_is_found_without_being_told_its_index() -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("narrow", dimension=2)
        await store.create_collection("wide", dimension=3)
        await store.upsert("narrow", [_point("a")])
    pinecone._locations = pinecone._Locations()
    # Another region now: what was made before is still found, and new widths go to the new region.
    async with _store(service, region="aws/eu-west-1") as store:
        assert (await store.describe_collection("narrow")).dimension == 2
        await store.delete("narrow", ["a"])
        assert (await store.describe_collection("narrow")).count == 0
        assert await store.drop_collection("wide")
        with pytest.raises(ProviderError) as caught:
            await store.create_collection("elsewhere", dimension=2)
    assert caught.value.tag == "region_refused"


@pytest.mark.asyncio
async def test_a_search_after_the_first_asks_only_the_index() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [_point("a")])
        service.requests.clear()
        assert len(await store.search("docs", [1.0, 0.0], limit=1)) == 1
    assert [request.url.path for request in service.requests] == ["/namespaces/docs/documents/search"]


@pytest.mark.asyncio
async def test_a_remembered_index_is_dropped_when_the_collection_moved() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        [index] = service.indexes.values()
        del index.namespaces["docs"]
        with pytest.raises(NotFoundError):
            await store.search("docs", [1.0, 0.0], limit=1)
        # The index itself is deleted and made again, so its host is another.
        await store.create_collection("docs", dimension=2)
        service.indexes.clear()
        with pytest.raises(ProviderError) as caught:
            await store.describe_collection("docs")
        assert caught.value.tag == "network"
        with pytest.raises(NotFoundError):
            await store.describe_collection("docs")


@pytest.mark.asyncio
async def test_a_search_finds_a_collection_made_again_elsewhere_at_another_width() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        remembered = dict(pinecone._locations._found)
        await store.drop_collection("docs")
        await store.create_collection("docs", dimension=3)
        await store.upsert("docs", [Point(id="a", vector=[1.0, 0.0, 0.0])])
        # What a process that saw neither the drop nor the new collection remembers.
        pinecone._locations._found.update(remembered)
        with pytest.raises(DimensionMismatchError) as caught:
            await store.search("docs", [1.0], limit=1)
        assert (caught.value.expected, caught.value.actual) == (3, 1)
        pinecone._locations._found.update(remembered)
        assert [hit.id for hit in await store.search("docs", [1.0, 0.0, 0.0], limit=1)] == ["a"]


@pytest.mark.asyncio
async def test_locations_are_kept_apart_by_key_and_label() -> None:
    mine, theirs = FakePinecone(), FakePinecone()
    async with _store(mine) as store:
        await store.create_collection("docs", dimension=2)
    async with _store(theirs, api_key="another-key") as store:
        with pytest.raises(NotFoundError):
            await store.search("docs", [1.0, 0.0], limit=1)
    async with _store(mine, label="other") as store:
        with pytest.raises(NotFoundError):
            await store.describe_collection("docs")
        assert await store.drop_collection("docs") is False
    assert KEY not in repr(pinecone._locations._found)


@pytest.mark.asyncio
async def test_an_index_of_another_shape_is_never_used() -> None:
    service = FakePinecone()
    async with _store(service, label="otari") as store:
        await store.create_collection("docs", dimension=2)
        service.indexes["otari-2-cosine-aws-us-east-1"].model["schema"]["fields"]["embedding"]["dimension"] = 9
        with pytest.raises(ProviderError) as caught:
            await store.create_collection("other", dimension=2)
    assert caught.value.tag == "index_conflict"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "pinecone.io.evil.example",
        "evilpinecone.io",
        "x.pinecone.io@evil.example",
        "x.pinecone.io:8443",
        "evil.example/.pinecone.io",
        "evil.example#.pinecone.io",
        "169.254.169.254",
        "x.pinecone.io\n",
        "",
        None,
    ],
)
async def test_a_host_outside_pinecone_is_never_called(host: Any) -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        [index] = service.indexes.values()
        index.model["host"] = host
        pinecone._locations = pinecone._Locations()
        service.requests.clear()
        for call in (
            store.describe_collection("docs"),
            store.probe(),
            store.drop_collection("docs"),
            store.create_collection("other", dimension=2),
        ):
            with pytest.raises(ProviderError) as caught:
                await call
            assert caught.value.tag == "unexpected_host"
    assert {request.url.host for request in service.requests} == {"api.pinecone.io"}


@pytest.mark.asyncio
async def test_a_new_index_is_waited_for_and_the_wait_ends(slept: list[float]) -> None:
    service = FakePinecone(ready_after=5)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        assert 0 < sum(slept) < pinecone.READY_SECONDS
        service.ready_after = 10_000
        with pytest.raises(ProviderError) as caught:
            await store.create_collection("wide", dimension=3)
        assert caught.value.tag == "index_not_ready"
        assert sum(slept) <= 2 * pinecone.READY_SECONDS
        # The index stays, so trying again carries on rather than making a second one.
        service.ready_after = 0
        await store.create_collection("wide", dimension=3)
    assert len(service.indexes) == 2


@pytest.mark.asyncio
async def test_two_callers_making_the_same_index_both_get_it() -> None:
    service = FakePinecone()
    refused = False

    def racing(request: httpx.Request) -> httpx.Response:
        nonlocal refused
        if request.method == "POST" and request.url.path == "/indexes" and not refused:
            refused = True
            service.handle(request)
        return service.handle(request)

    async with _store(racing) as store:
        assert (await store.create_collection("docs", dimension=2)).dimension == 2
    assert refused and len(service.indexes) == 1


@pytest.mark.asyncio
async def test_the_plans_limits_have_tags_of_their_own() -> None:
    service = FakePinecone(max_indexes=1, max_namespaces=1)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        with pytest.raises(ProviderError) as namespaces:
            await store.create_collection("more", dimension=2)
        with pytest.raises(ProviderError) as indexes:
            await store.create_collection("wide", dimension=3)
    assert (namespaces.value.tag, indexes.value.tag) == ("namespace_limit_reached", "index_limit_reached")


@pytest.mark.asyncio
async def test_a_key_that_may_not_make_indexes_is_told_apart_from_a_refused_key() -> None:
    service = FakePinecone(api_key=KEY)

    def read_only(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/indexes":
            return httpx.Response(403, json={"error": {"code": "FORBIDDEN", "message": "no"}, "status": 403})
        return service.handle(request)

    async with _store(read_only) as store:
        with pytest.raises(ProviderError) as caught:
            await store.create_collection("docs", dimension=2)
    assert caught.value.tag == "index_creation_refused"
    async with _store(service, api_key="wrong") as store:
        with pytest.raises(AuthenticationError):
            await store.probe()


@pytest.mark.asyncio
async def test_an_index_that_cannot_be_asked_is_not_proof_a_collection_is_gone() -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        [index] = service.indexes.values()
        index.model["status"] = {"ready": False, "state": "Disabled"}
        pinecone._locations = pinecone._Locations()
        for call in (store.describe_collection("docs"), store.drop_collection("docs")):
            with pytest.raises(ProviderError) as caught:
                await call
            assert caught.value.tag == "index_not_ready"
        index.model["status"] = {"ready": False, "state": "Terminating"}
        assert await store.drop_collection("docs") is False


@pytest.mark.asyncio
async def test_a_dropped_collection_is_not_made_again_by_a_write() -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        [index] = service.indexes.values()
        # Dropped by another process, so this one still remembers where it was.
        del index.namespaces["docs"]
        with pytest.raises(NotFoundError):
            await store.upsert("docs", [_point()])
        assert service.namespaces("docs") == []


@pytest.mark.asyncio
async def test_a_drop_reaches_a_namespace_a_late_write_made_again() -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        assert await store.drop_collection("docs")
        [index] = service.indexes.values()
        index.namespaces["docs"] = _Namespace()
        assert await store.drop_collection("docs")
        assert service.namespaces("docs") == []
        assert await store.drop_collection("docs") is False


@pytest.mark.asyncio
async def test_a_write_is_searchable_once_searches_have_read_up_to_it() -> None:
    service = FakePinecone(lag=2)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        marker = await store.upsert("docs", [_point("a")])
        assert marker == "1"
        assert [await store.is_searchable("docs", marker) for _ in range(3)] == [False, False, True]
        later = await store.delete_where("docs", eq("file_id", "f1"))
        assert later == "2" and not await store.is_searchable("docs", later)


@pytest.mark.asyncio
async def test_pinecones_own_namespace_is_not_a_collection() -> None:
    async with _store(FakePinecone()) as store:
        with pytest.raises(ValueError):
            await store.create_collection("__default__", dimension=2)
        with pytest.raises(ValueError):
            await store.drop_collection("__default__")


@pytest.mark.asyncio
async def test_another_language_than_the_indexes_is_refused() -> None:
    async with _store(FakePinecone()) as store:
        with pytest.raises(KeywordIndexError):
            await store.create_collection("docs", dimension=2, keyword_language="french")


@pytest.mark.parametrize(
    "text",
    ["short", "a" * 1001, "漢" * 700, "é" * 600 + " b " + "c" * 5000, "😀" * 300, "x" * 999 + "é" * 10, "a\x00" * 900],
)
def test_long_words_are_broken_and_joined_back_exactly(text: str) -> None:
    broken, breaks = break_long_words(text)
    assert all(len(run.encode()) <= 1000 for run in broken.split(" "))
    assert join_long_words(broken, breaks) == text
    assert (broken == text) == (len(max(text.split(" "), key=lambda run: len(run.encode())).encode()) <= 1000)


def test_a_keyword_query_fits_what_pinecone_takes() -> None:
    query = keyword_query("漢" * 8000)
    assert len(query.encode()) <= 10_000
    assert all(len(word.encode()) <= 1000 for word in query.split(" "))


@pytest.mark.asyncio
async def test_a_text_with_a_word_pinecone_refuses_is_stored_and_read_back() -> None:
    text = "before " + "QUJD" * 1500 + " after"
    async with _store(FakePinecone(lag=0)) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [_point("a", text)])
        assert (await store.fetch("docs", ["a"]))[0].text == text
        assert (await store.search("docs", [1.0, 0.0], limit=1))[0].text == text
        assert [hit.id for hit in await store.keyword_search("docs", "after " + "z" * 3000, limit=1)] == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "point",
    [
        _point(text="word " * 20_001),
        _point(text="w " * 10_001),
        _point(big="x" * 41_000),
        Point(id="a", vector=[0.0, 0.0]),
    ],
    ids=["bytes", "words", "metadata", "zeros"],
)
async def test_what_pinecone_cannot_hold_is_refused_before_any_of_the_write_is_sent(point: Point) -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        service.requests.clear()
        with pytest.raises(ValueError):
            await store.upsert("docs", [_point("fine"), point])
    assert service.requests == []


@pytest.mark.asyncio
async def test_a_large_write_is_split_by_records_and_by_bytes() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        service.requests.clear()
        await store.upsert("docs", [_point(f"{n}", "abcdefghijklmnopqrs " * 4000) for n in range(60)])
        await store.upsert("docs", [_point(f"small-{n}") for n in range(2001)])
        assert await store.count("docs") == 2061
    sizes = [len(json.loads(r.content)["documents"]) for r in service.requests if r.url.path.endswith("/upsert")]
    assert sum(sizes[:-3]) == 60 and len(sizes) > 5
    assert sizes[-3:] == [1000, 1000, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", ["", "é" * 11_000], ids=["kept twice", "too large to keep twice"])
async def test_metadata_comes_back_as_written_without_the_vector(padding: str) -> None:
    metadata: dict[str, Any] = {
        "_hidden": "a",
        "hidden": "b",
        "text": "c",
        "embedding": "d",
        "id": "e",
        "breaks": "f",
        "record": "g",
        "page": 3,
        "ratio": 0.5,
        "public": True,
        "k" * 64: "h",
        "_" + "k" * 63: "i",
        **({"padding": padding} if padding else {}),
    }
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [Point(id="a", vector=[1.0, 0.0], text="words", metadata=metadata)])
        service.requests.clear()
        [hit] = await store.search("docs", [1.0, 0.0], limit=1)
        assert (hit.id, hit.text, hit.metadata) == ("a", "words", metadata)
        assert type(hit.metadata["page"]) is int and hit.metadata["public"] is True
        assert "embedding" not in json.loads(service.requests[0].content)["include_fields"]
        assert len(service.requests) == (2 if padding else 1)
        [record] = await store.fetch("docs", ["a"])
        assert (record.metadata, record.vector) == (metadata, [1.0, 0.0])
        for key in ("_hidden", "hidden", "text", "embedding", "id"):
            assert len(await store.search("docs", [1.0, 0.0], limit=1, filter=eq(key, metadata[key]))) == 1
            assert await store.search("docs", [1.0, 0.0], limit=1, filter=eq(key, "other")) == []


def test_filters_are_written_in_pinecones_terms() -> None:
    filter = and_(eq("file_id", "f"), or_(in_("page", [1, 2]), eq("_mine", True)), eq("text", "x"))
    assert to_pinecone_filter(filter) == {
        "$and": [
            {"file_id": {"$eq": "f"}},
            {"$or": [{"page": {"$in": [1, 2]}}, {"-mine": {"$eq": True}}]},
            {"text-": {"$eq": "x"}},
        ]
    }


@pytest.mark.asyncio
async def test_a_delete_by_filter_stays_in_its_own_namespace() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        for name in ("mine", "theirs"):
            await store.create_collection(name, dimension=2)
            await store.upsert(name, [_point("a", file_id="f1")])
        await store.delete_where("mine", eq("file_id", "f1"))
        assert (await store.count("mine"), await store.count("theirs")) == (0, 1)


@pytest.mark.asyncio
async def test_ids_go_out_in_groups_the_service_takes() -> None:
    service = FakePinecone(lag=0)
    ids = [f"é{n}" for n in range(1500)]
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [_point(id) for id in ids])
        assert [record.id for record in await store.fetch("docs", ids)] == ids
        await store.delete("docs", ids)
        assert await store.count("docs") == 0


@pytest.mark.asyncio
async def test_a_record_another_tool_wrote_is_reported_as_foreign() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        [index] = service.indexes.values()
        index.namespaces["docs"].applied["x"] = {"_id": "x", "embedding": [1.0, 0.0], "text": "theirs"}
        with pytest.raises(ProviderError) as caught:
            await store.search("docs", [1.0, 0.0], limit=1)
    assert caught.value.tag == "foreign_point"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "tag"),
    [
        (400, "bad_request"),
        (401, "authentication"),
        (402, "payment_required"),
        (403, "authentication"),
        (409, "conflict"),
        (413, "bad_request"),
        (429, "rate_limited"),
        (500, "server_error"),
        (503, "server_error"),
    ],
)
@pytest.mark.parametrize("plain", [True, False])
async def test_errors_are_tagged_and_quote_nothing(status: int, tag: str, plain: bool) -> None:
    service = FakePinecone()
    secret = f"Document 'payroll' {KEY} at https://x.pinecone.io"

    def failing(request: httpx.Request) -> httpx.Response:
        if "/documents/" not in request.url.path:
            return service.handle(request)
        if plain:
            return httpx.Response(status, text=secret)
        return httpx.Response(status, json={"error": {"code": "X", "message": secret}, "status": status})

    async with _store(failing) as store:
        await store.create_collection("docs", dimension=2)
        for call in (
            store.upsert("docs", [_point()]),
            store.search("docs", [1.0, 0.0], limit=1),
            store.delete_where("docs", eq("a", "b")),
            store.fetch("docs", ["a"]),
        ):
            with pytest.raises(ProviderError) as caught:
                await call
            assert caught.value.tag == tag
            for told in (str(caught.value), repr(caught.value), repr(caught.value.__context__)):
                assert not any(word in told for word in ("payroll", KEY, "pinecone.io"))


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["not json", "[]", "{}", '{"indexes": 3}'])
async def test_a_list_of_indexes_that_cannot_be_read_never_reads_as_none(answer: str) -> None:
    async with _store(lambda request: httpx.Response(200, text=answer)) as store:
        for call in (store.probe(), store.drop_collection("docs"), store.describe_collection("docs")):
            with pytest.raises(ProviderError) as caught:
                await call
            assert caught.value.tag == "invalid_response"


@pytest.mark.asyncio
async def test_a_vector_of_another_width_is_refused_before_it_is_sent() -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        with pytest.raises(DimensionMismatchError) as caught:
            await store.upsert("docs", [Point(id="a", vector=[1.0])])
        assert (caught.value.expected, caught.value.actual) == (2, 1)
    assert not any(request.url.path.endswith("/upsert") for request in service.requests)


@pytest.mark.asyncio
async def test_the_key_goes_in_its_header_and_nowhere_else() -> None:
    service = FakePinecone(api_key=KEY, lag=0)
    async with _store(service) as store:
        assert await store.probe() == frozenset(Capability) - {Capability.COUNT_BY_FILTER}
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [_point()])
        await store.probe()
    for request in service.requests:
        assert request.headers["Api-Key"] == KEY
        assert KEY not in str(request.url) and KEY.encode() not in request.content


def test_stored_ids_never_change() -> None:
    # Written into customers' indexes: another value here would lose every record already there.
    assert point_id("é") == "0057e968-4972-552c-8104-18833a3b8159"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["incompatible", "unknown metric"])
async def test_an_index_this_version_cannot_read_is_never_taken_for_empty(how: str) -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        [(name, index)] = service.indexes.items()

        def newer(request: httpx.Request) -> httpx.Response:
            answer = service.handle(request)
            if request.url.path != "/indexes":
                return answer
            body = answer.json()
            if how == "incompatible":
                return httpx.Response(200, json={"indexes": [], "incompatible_indexes": [{"name": name}]})
            body["indexes"][0]["schema"]["fields"]["embedding"]["metric"] = "manhattan"
            return httpx.Response(200, json=body)

        async with _store(newer) as other:
            for call in (other.drop_collection("docs"), other.delete_where("docs", eq("a", "b"))):
                with pytest.raises(ProviderError) as caught:
                    await call
                assert caught.value.tag == "index_unreadable"
        pinecone._locations = pinecone._Locations()
        async with _store(newer) as other:
            with pytest.raises(ProviderError) as caught:
                await other.describe_collection("docs")
            assert caught.value.tag == "index_unreadable"
    assert "docs" in index.namespaces


@pytest.mark.asyncio
async def test_a_customers_index_named_alike_is_left_alone() -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        [index] = service.indexes.values()
        service.indexes["any-vector-photos"] = type(index)(
            {**index.model, "name": "any-vector-photos", "host": "x.pinecone.io", "schema": {"fields": {}}}
        )
        service.requests.clear()
        assert await store.drop_collection("docs")
        assert await store.drop_collection("docs") is False
    assert "x.pinecone.io" not in {request.url.host for request in service.requests}


@pytest.mark.asyncio
async def test_an_index_that_never_got_ready_blocks_only_its_own_width() -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        await store.create_collection("wide", dimension=3)
        [_, wide] = service.indexes.values()
        wide.model["status"] = {"ready": False, "state": "InitializationFailed"}
        with pytest.raises(ProviderError) as caught:
            await store.create_collection("wider", dimension=3)
        assert caught.value.tag == "index_preparation_failed"
        assert await store.drop_collection("docs")


@pytest.mark.asyncio
async def test_a_collection_made_elsewhere_during_the_wait_is_used() -> None:
    service = FakePinecone()
    elsewhere = "any-vector-2-cosine-gcp-europe-west4"

    def racing(request: httpx.Request) -> httpx.Response:
        answer = service.handle(request)
        if request.method == "POST" and request.url.path == "/indexes":
            [index] = service.indexes.values()
            host = "elsewhere.svc.pinecone.io"
            model = {**index.model, "name": elsewhere, "host": host, "status": {"ready": True, "state": "Ready"}}
            service.indexes[elsewhere] = type(index)(model, {"docs": _Namespace()})
        return answer

    async with _store(racing) as store:
        await store.create_collection("docs", dimension=2)
    assert service.namespaces("docs") == [elsewhere]


@pytest.mark.asyncio
async def test_a_delete_reaches_a_collection_in_two_indexes() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [_point("a", file_id="f")])
        await store.create_collection("other", dimension=3)
        [first, second] = service.indexes.values()
        second.namespaces["docs"] = _Namespace(applied=dict(first.namespaces["docs"].applied))
        await store.delete_where("docs", eq("file_id", "f"))
    assert not first.namespaces["docs"].applied and not second.namespaces["docs"].applied


@pytest.mark.asyncio
async def test_a_full_plan_is_not_reported_as_a_refused_key() -> None:
    service = FakePinecone()

    def full(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/upsert"):
            message = "Request failed. You've reached the max storage allowed for project Default (2 GB)."
            return httpx.Response(403, json={"error": {"code": "FORBIDDEN", "message": message}, "status": 403})
        return service.handle(request)

    async with _store(full) as store:
        await store.create_collection("docs", dimension=2)
        with pytest.raises(ProviderError) as caught:
            await store.upsert("docs", [_point()])
    assert caught.value.tag == "quota_exceeded"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "match", [3, {"_score": 1.0}, {"_id": 4}, {"_id": "a", "_score": 10**400, "record-": "{}", "id-": "a"}]
)
async def test_a_match_that_cannot_be_read_is_an_error_of_the_library(match: Any) -> None:
    service = FakePinecone()

    def odd(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json={"matches": [match]})
        return service.handle(request)

    async with _store(odd) as store:
        await store.create_collection("docs", dimension=2)
        with pytest.raises(ProviderError) as caught:
            await store.search("docs", [1.0, 0.0], limit=1)
    assert caught.value.tag == "unexpected_response"


@pytest.mark.asyncio
async def test_a_text_at_the_limit_named_fits_whatever_its_words() -> None:
    async with _store(FakePinecone()) as store:
        await store.create_collection("docs", dimension=2)
        most = store.metadata.max_text_bytes
        assert most is not None
        await store.upsert("docs", [_point(text="漢" * (most // 3)), _point("b", "a" * most)])


@pytest.mark.asyncio
async def test_a_delete_clears_what_it_can_reach_and_still_fails_on_an_index_it_cannot_read() -> None:
    service = FakePinecone(lag=0)

    def newer(request: httpx.Request) -> httpx.Response:
        answer = service.handle(request)
        if request.url.path != "/indexes" or request.method != "GET":
            return answer
        apart = [{"name": "any-vector-9-cosine-aws-us-east-1"}]
        return httpx.Response(200, json={**answer.json(), "incompatible_indexes": apart})

    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [_point("a", file_id="f")])
    async with _store(newer) as store:
        with pytest.raises(ProviderError) as caught:
            await store.delete_where("docs", eq("file_id", "f"))
    assert caught.value.tag == "index_unreadable"
    [index] = service.indexes.values()
    assert not index.namespaces["docs"].applied


@pytest.mark.parametrize("name", ["any-vector-9-cosine-mine", "any-vector-9-cosine-aws", "any-vector-photos-2024"])
@pytest.mark.asyncio
async def test_an_index_otari_would_not_name_so_blocks_nothing(name: str) -> None:
    service = FakePinecone()

    def beside(request: httpx.Request) -> httpx.Response:
        answer = service.handle(request)
        if request.url.path != "/indexes" or request.method != "GET":
            return answer
        return httpx.Response(200, json={**answer.json(), "incompatible_indexes": [{"name": name}]})

    async with _store(beside) as store:
        await store.create_collection("docs", dimension=2)
        assert await store.drop_collection("docs")


@pytest.mark.asyncio
async def test_every_name_the_provider_gives_is_known_as_its_own() -> None:
    for label in ("otari", "a" * 16):
        async with AnyVector.create("pinecone", api_key="k", label=label) as store:
            for region in ("aws/us-east-1", "gcp/northamerica-northeast1", "azure/eastus2"):
                for dimension in (2, 1536, 20_000):
                    for distance in Distance:
                        name = pinecone.index_name(label, dimension, distance, region)
                        assert cast(pinecone.PineconeProvider, store)._ours.fullmatch(name), name


@pytest.mark.asyncio
async def test_a_short_limit_is_waited_out_and_a_used_up_plan_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    service, waits = FakePinecone(), []
    answers: list[tuple[str, str]] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    def limited(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/upsert") and answers:
            message, wait = answers.pop(0)
            body = {"error": {"code": "RESOURCE_EXHAUSTED", "message": message}, "status": 429}
            return httpx.Response(429, json=body, headers={"Retry-After": wait})
        return service.handle(request)

    async with _store(limited) as store:
        await store.create_collection("docs", dimension=2)
        monkeypatch.setattr(pinecone, "_sleep", sleep)
        busy = "You've reached the max write units per second."
        answers[:] = [(busy, "2"), (busy, "3")]
        await store.upsert("docs", [_point()])
        assert waits == [2, 3]
        for message, wait, tag in (
            (busy, "600", "rate_limited"),
            (busy, "soon", "rate_limited"),
            ("You've reached your write unit limit (2000000) for the current month.", "1", "quota_exceeded"),
        ):
            answers[:] = [(message, wait)]
            with pytest.raises(ProviderError) as caught:
                await store.upsert("docs", [_point()])
            assert caught.value.tag == tag
        assert waits == [2, 3]


@pytest.mark.asyncio
async def test_an_account_is_remembered_by_a_digest_only_this_process_can_make(monkeypatch: pytest.MonkeyPatch) -> None:
    async def account(key: str) -> str:
        async with AnyVector.create("pinecone", api_key=key) as store:
            return cast(pinecone.PineconeProvider, store)._account

    here = await account(KEY)
    assert await account(KEY) == here
    assert await account("another-key") != here
    monkeypatch.setattr(pinecone, "_ACCOUNT_SECRET", b"another process")
    assert await account(KEY) != here


@pytest.mark.asyncio
async def test_a_large_integer_is_kept_exactly_on_a_record_too_large_for_its_copy() -> None:
    metadata: dict[str, Any] = {"page": 9007199254740993, "low": -(2**63) + 1, "small": 7, "padding": "é" * 11_000}
    async with _store(FakePinecone(lag=0)) as store:
        await store.create_collection("docs", dimension=2)
        await store.upsert("docs", [Point(id="a", vector=[1.0, 0.0], text="words", metadata=metadata)])
        [record] = await store.fetch("docs", ["a"])
        [hit] = await store.search("docs", [1.0, 0.0], limit=1)
    assert record.metadata == hit.metadata == metadata


@pytest.mark.parametrize("state", ["Disabled", "incompatible"])
@pytest.mark.asyncio
async def test_a_collection_is_not_made_while_an_index_that_may_hold_it_cannot_be_asked(state: str) -> None:
    service = FakePinecone()
    async with _store(service) as store:
        await store.create_collection("docs", dimension=2)
    [(name, index)] = service.indexes.items()
    asked: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if state == "incompatible" and request.url.path == "/indexes" and request.method == "GET":
            return httpx.Response(200, json={"indexes": [], "incompatible_indexes": [{"name": name}]})
        return service.handle(request)

    if state != "incompatible":
        index.model["status"] = {"ready": False, "state": state}
    pinecone._locations = pinecone._Locations()
    async with _store(handle) as store:
        with pytest.raises(ProviderError) as caught:
            await store.create_collection("docs", dimension=3)
    assert caught.value.tag == ("index_unreadable" if state == "incompatible" else "index_not_ready")
    assert [request.method for request in asked] == ["GET"]


@pytest.mark.asyncio
async def test_a_search_finds_an_index_made_again_after_one_failure() -> None:
    service = FakePinecone(lag=0)
    async with _store(service) as store:
        for call in (
            lambda: store.search("docs", [1.0, 0.0], limit=1),
            lambda: store.is_searchable("docs", "1"),
        ):
            await store.create_collection("docs", dimension=2)
            await store.upsert("docs", [_point()])
            [index] = service.indexes.values()
            index.model["host"] = f"again-{index.model['host']}"
            with pytest.raises(ProviderError) as caught:
                await call()
            assert caught.value.tag == "network"
            assert await call()


@pytest.mark.asyncio
async def test_a_filter_never_matches_the_neighbor_of_a_large_integer() -> None:
    exact, between = 2**53, 2**53 + 1
    async with _store(FakePinecone(lag=0)) as store:
        await store.create_collection("docs", dimension=2)
        points = [
            Point(id=str(number), vector=[1.0, 0.0], text="words", metadata={"external_id": number})
            for number in (exact, between)
        ]
        await store.upsert("docs", points)
        for refused in (eq("external_id", between), in_("external_id", [1, between]), and_(eq("external_id", between))):
            with pytest.raises(ValueError, match="external_id"):
                await store.delete_where("docs", refused)
        await store.delete_where("docs", eq("external_id", exact))
        [left] = await store.fetch("docs", [str(exact), str(between)])
    assert (left.id, left.metadata) == (str(between), {"external_id": between})


@pytest.mark.parametrize("address", ["http://api.pinecone.io", "HTTP://api.pinecone.io"])
def test_the_key_is_never_sent_without_tls(address: str) -> None:
    with pytest.raises(ValueError, match="https only"):
        AnyVector.create("pinecone", api_key="k", api_base=address)
