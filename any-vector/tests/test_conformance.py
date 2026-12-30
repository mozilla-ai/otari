"""What every provider must do, checked over ``AnyVector.get_supported_providers()``.

A provider joins by adding to ``SCENARIOS`` a fake of its database that keeps
state across requests, or none where the database speaks SQL, which only the
database itself can answer; and ``test_every_provider_has_a_scenario`` fails until
it has. Each test runs against that fake, and also against a live server when
the scenario's environment variable names one:

    ANY_VECTOR_QDRANT_URL=http://localhost:6333 pytest any-vector/tests/test_conformance.py

so the fake and the real database are held to the same tests, which is what
keeps the fake honest. A live run creates and drops its own collections, named
``anyvector_conformance_<random>``.

The capabilities a provider declares decide which searches are checked; a
capability it does not declare must be refused before the call is sent.
"""

import asyncio
import math
import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import pinecone_live
import pytest
from pinecone_fake import FakePinecone
from qdrant_fake import FakeQdrant

from any_vector import (
    AnyVector,
    Capability,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    Distance,
    DistanceMismatchError,
    Filter,
    NotFoundError,
    Point,
    and_,
    eq,
    in_,
    or_,
)

PROVIDERS = AnyVector.get_supported_providers()


@dataclass(frozen=True)
class Scenario:
    # Builds a fresh fake of the database, as an httpx transport. None: the provider is tested live only.
    fake: Callable[[], httpx.AsyncBaseTransport] | None
    # The environment variables that name a live server and its key. The test runs live when the first is set, or
    # when the key is, for a hosted service with one address.
    live_url_env: str | None
    live_key_env: str
    settings: dict[str, Any] = field(default_factory=dict)
    live_settings: dict[str, Any] = field(default_factory=dict)
    # What a hybrid search scores the hits first and second on both sides.
    fused: tuple[float, float] = (1.0, 2 / 3)


SCENARIOS: dict[str, Scenario] = {
    "qdrant": Scenario(
        fake=lambda: FakeQdrant().transport(),
        live_url_env="ANY_VECTOR_QDRANT_URL",
        live_key_env="ANY_VECTOR_QDRANT_API_KEY",
        settings={"api_base": "http://qdrant.fake:6333"},
    ),
    "pgvector": Scenario(
        fake=None,
        live_url_env="ANY_VECTOR_PGVECTOR_URL",
        live_key_env="ANY_VECTOR_PGVECTOR_PASSWORD",
    ),
    "pinecone": Scenario(
        fake=lambda: FakePinecone(ready_after=0).transport(),
        live_url_env=None,
        live_key_env=pinecone_live.KEY_ENV,
        settings={"api_key": "fake-key"},
        live_settings={"label": pinecone_live.LABEL},
        fused=(1.0, 61 / 62),
    ),
}


def _fake(provider: str, target: str) -> httpx.AsyncBaseTransport | None:
    build = SCENARIOS[provider].fake
    return build() if build is not None and target == "fake" else None


TARGETS = [
    pytest.param(provider, target, id=f"{provider}-{target}")
    for provider in PROVIDERS
    for target in ("fake", "live")
    if provider in SCENARIOS and (target == "live" or SCENARIOS[provider].fake is not None)
]

DIMENSION = 4

# Three files, two chunks each, on vectors far enough apart that the nearest is never in doubt.
POINTS = [
    Point(
        id="f1:0",
        vector=[1.0, 0.0, 0.0, 0.0],
        text="the quarterly revenue report",
        metadata={"file_id": "f1", "page": 1, "public": True},
    ),
    Point(
        id="f1:1",
        vector=[0.9, 0.1, 0.0, 0.0],
        text="revenue grew in every region",
        metadata={"file_id": "f1", "page": 2, "public": True},
    ),
    Point(
        id="f2:0",
        vector=[0.0, 1.0, 0.0, 0.0],
        text="onboarding guide for new engineers",
        metadata={"file_id": "f2", "page": 1, "public": False},
    ),
    Point(
        id="f2:1",
        vector=[0.0, 0.9, 0.1, 0.0],
        text="how to request laptop access",
        metadata={"file_id": "f2", "page": 2, "public": False},
    ),
    Point(
        id="f3:0",
        vector=[0.0, 0.0, 1.0, 0.0],
        text="incident postmortem for the database outage",
        metadata={"file_id": "f3", "page": 1, "public": True},
    ),
    Point(
        id="f3:1",
        vector=[0.0, 0.0, 0.9, 0.1],
        text="timeline of the outage and its fix",
        metadata={"file_id": "f3", "page": 2, "public": False},
    ),
]


# Filled once a test opens the real Pinecone project, so a run on the fakes alone never calls it.
_opened_live: list[str] = []


@pytest.fixture(scope="module", autouse=True)
def pinecone_left_clean() -> Iterator[None]:
    yield
    if _opened_live:
        pinecone_live.delete_indexes()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_every_provider_has_a_scenario() -> None:
    assert sorted(SCENARIOS) == PROVIDERS


@pytest.mark.parametrize("provider", PROVIDERS)
def test_metadata_describes_the_provider(provider: str) -> None:
    metadata = AnyVector.get_provider_metadata(provider)
    assert metadata.name == provider
    assert metadata.description
    assert metadata.doc_url.startswith("https://")


@asynccontextmanager
async def _store(
    provider: str, target: str, *, fake: httpx.AsyncBaseTransport | None = None, **kwargs: Any
) -> AsyncIterator[AnyVector]:
    """A client of the target; on the fake, of ``fake`` when given, so two clients can share one database."""
    scenario = SCENARIOS[provider]
    async with AsyncExitStack() as stack:
        if target == "fake":
            settings = {**scenario.settings, **kwargs}
            transport = fake or _fake(provider, target)
            settings["client"] = await stack.enter_async_context(httpx.AsyncClient(transport=transport))
        else:
            named_by = scenario.live_url_env or scenario.live_key_env
            if not os.environ.get(named_by):
                pytest.skip(f"set {named_by} to run against a live {provider}")
            url = os.environ[scenario.live_url_env] if scenario.live_url_env else None
            settings = {"api_base": url, "api_key": os.environ.get(scenario.live_key_env) or None}
            settings |= {**scenario.live_settings, **kwargs}
            if provider == "pinecone":
                _opened_live.append(provider)
        yield await stack.enter_async_context(AnyVector.create(provider, **settings))


async def _seen(store: AnyVector, name: str, marker: str | None) -> None:
    """Returns once searches see the write."""
    if marker is None:
        return
    live = store._http._client is None
    for _ in range(240):
        if await store.is_searchable(name, marker):
            return
        await asyncio.sleep(0.25 if live else 0)
    raise AssertionError("the write never became searchable")


@asynccontextmanager
async def _collection(
    store: AnyVector, *, distance: Distance = Distance.COSINE, points: list[Point] = POINTS
) -> AsyncIterator[str]:
    """A fresh collection holding ``points``, dropped afterwards."""
    name = f"anyvector_conformance_{uuid.uuid4().hex[:12]}"
    try:
        await store.create_collection(name, dimension=DIMENSION, distance=distance, indexed_keys=["file_id"])
        await _seen(store, name, await store.upsert(name, points))
        yield name
    finally:
        await store.drop_collection(name)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_a_collection_reports_its_dimension_distance_and_count(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store, distance=Distance.DOT) as name:
        info = await store.describe_collection(name)
        assert (info.name, info.dimension, info.distance, info.count) == (name, DIMENSION, Distance.DOT, len(POINTS))
        # Creating it again with the same shape returns it rather than failing.
        again = await store.create_collection(name, dimension=DIMENSION, distance=Distance.DOT)
        assert again.count == len(POINTS)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_the_widest_collection_is_the_one_the_metadata_says(provider: str, target: str) -> None:
    async with _store(provider, target) as store:
        widest = store.metadata.max_dimension
        name = f"anyvector_conformance_{uuid.uuid4().hex[:12]}"
        try:
            assert (await store.create_collection(name, dimension=widest)).dimension == widest
        finally:
            await store.drop_collection(name)
        with pytest.raises(ValueError, match=str(widest)):
            await store.create_collection(name, dimension=widest + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_ensuring_indexes_needs_the_collection_and_never_makes_it(provider: str, target: str) -> None:
    missing = f"anyvector_conformance_{uuid.uuid4().hex[:12]}"
    async with _store(provider, target) as store, _collection(store) as name:
        # Twice, with one key the collection was made with: an index already there is no error.
        for _ in range(2):
            await store.ensure_indexes(name, ["file_id", "ingestion_id"])
        assert (await store.describe_collection(name)).count == len(POINTS)

        with pytest.raises(NotFoundError):
            await store.ensure_indexes(missing, ["file_id"])
        with pytest.raises(NotFoundError):
            await store.describe_collection(missing)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_round_trip_upsert_then_search(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store) as name:
        hits = await store.search(name, [0.0, 1.0, 0.0, 0.0], limit=2)
        assert [hit.id for hit in hits] == ["f2:0", "f2:1"]
        best = hits[0]
        assert best.text == "onboarding guide for new engineers"
        assert best.metadata == {"file_id": "f2", "page": 1, "public": False}
        assert isinstance(best.id, str)


@pytest.mark.asyncio
@pytest.mark.parametrize("distance", list(Distance))
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_a_higher_score_is_a_better_match_whatever_the_distance(
    provider: str, target: str, distance: Distance
) -> None:
    async with _store(provider, target) as store, _collection(store, distance=distance) as name:
        hits = await store.search(name, [1.0, 0.0, 0.0, 0.0], limit=len(POINTS))
        assert hits[0].id == "f1:0"
        scores = [hit.score for hit in hits]
        assert scores == sorted(scores, reverse=True)
        assert hits[0].score > hits[-1].score


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_filters_select_exactly_the_matching_records(provider: str, target: str) -> None:
    cases: list[tuple[Filter, set[str]]] = [
        (eq("file_id", "f1"), {"f1:0", "f1:1"}),
        (eq("page", 2), {"f1:1", "f2:1", "f3:1"}),
        (eq("public", False), {"f2:0", "f2:1", "f3:1"}),
        (in_("file_id", ["f1", "f3"]), {"f1:0", "f1:1", "f3:0", "f3:1"}),
        (in_("page", [1]), {"f1:0", "f2:0", "f3:0"}),
        (and_(eq("file_id", "f3"), eq("public", True)), {"f3:0"}),
        (or_(eq("file_id", "f2"), eq("page", 1)), {"f1:0", "f2:0", "f2:1", "f3:0"}),
        (and_(or_(eq("file_id", "f1"), eq("file_id", "f3")), eq("page", 2)), {"f1:1", "f3:1"}),
        (eq("file_id", "f9"), set()),
        # A value matches its own type only: a boolean is not 1, and an integer is not a boolean.
        (eq("page", True), set()),
        (eq("public", 1), set()),
    ]
    async with _store(provider, target) as store, _collection(store) as name:
        for filter, expected in cases:
            hits = await store.search(name, [0.5, 0.5, 0.5, 0.5], limit=len(POINTS), filter=filter)
            assert {hit.id for hit in hits} == expected, filter
            if Capability.COUNT_BY_FILTER in await store.capabilities():
                assert await store.count(name, filter) == len(expected), filter


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_delete_by_filter_leaves_nothing_of_the_file_behind(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store) as name:
        if Capability.DELETE_BY_FILTER not in await store.capabilities():
            pytest.skip(f"{provider} does not delete by filter")
        await _seen(store, name, await store.delete_where(name, eq("file_id", "f2")))
        if Capability.COUNT_BY_FILTER in await store.capabilities():
            assert await store.count(name, eq("file_id", "f2")) == 0
        assert await store.fetch(name, ["f2:0", "f2:1"]) == []
        hits = await store.search(name, [0.0, 1.0, 0.0, 0.0], limit=len(POINTS))
        assert "f2" not in {hit.metadata["file_id"] for hit in hits}
        assert await store.count(name) == len(POINTS) - 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_fetch_and_delete_by_id(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store) as name:
        records = await store.fetch(name, ["f3:1", "missing", "f1:0"])
        assert [record.id for record in records] == ["f3:1", "f1:0"]
        assert records[0].text == "timeline of the outage and its fix"
        # A cosine collection may store the vector scaled to unit length, so its direction is what must hold.
        stored, written = records[0].vector, POINTS[5].vector
        assert stored is not None
        assert _cosine(stored, written) == pytest.approx(1.0)
        await _seen(store, name, await store.delete(name, ["f3:1", "missing"]))
        assert await store.fetch(name, ["f3:1"]) == []
        assert await store.count(name) == len(POINTS) - 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_any_string_is_an_id_given_back_as_written(provider: str, target: str) -> None:
    ids = [str(uuid.uuid4()), str(uuid.uuid4()).upper(), "42", "file/with spaces:0", "é" * 10]
    points = [Point(id=id, vector=[1.0, float(n), 0.0, 0.0], text=id) for n, id in enumerate(ids)]
    async with _store(provider, target) as store, _collection(store, points=points) as name:
        assert [record.id for record in await store.fetch(name, ids)] == ids
        assert {hit.id for hit in await store.search(name, [1.0, 0.0, 0.0, 0.0], limit=10)} == set(ids)
        await _seen(store, name, await store.delete(name, ids[:1]))
        assert [record.id for record in await store.fetch(name, ids)] == ids[1:]


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_upsert_replaces_a_record_with_the_same_id(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store) as name:
        marker = await store.upsert(name, [Point(id="f1:0", vector=[0.0, 0.0, 0.0, 1.0], text="rewritten")])
        await _seen(store, name, marker)
        assert await store.count(name) == len(POINTS)
        hits = await store.search(name, [0.0, 0.0, 0.0, 1.0], limit=1)
        assert (hits[0].id, hits[0].text, hits[0].metadata) == ("f1:0", "rewritten", {})


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_a_wrong_dimension_is_a_typed_error(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store) as name:
        with pytest.raises(DimensionMismatchError):
            await store.upsert(name, [Point(id="short", vector=[1.0, 0.0])])
        with pytest.raises(DimensionMismatchError):
            await store.search(name, [1.0, 0.0], limit=1)
        with pytest.raises(DimensionMismatchError) as caught:
            await store.create_collection(name, dimension=DIMENSION + 1)
        assert (caught.value.expected, caught.value.actual) == (DIMENSION, DIMENSION + 1)
        with pytest.raises(DistanceMismatchError) as other:
            await store.create_collection(name, dimension=DIMENSION, distance=Distance.DOT)
        assert (other.value.expected, other.value.actual) == ("cosine", "dot")
        assert await store.count(name) == len(POINTS)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [Distance.EUCLIDEAN, Distance.DOT])
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_a_collection_made_again_with_another_distance_is_scored_by_the_new_one(
    provider: str, target: str, first: Distance
) -> None:
    then = Distance.DOT if first is Distance.EUCLIDEAN else Distance.EUCLIDEAN
    # Under dot, the query scores these -0.5 and -1; under Euclidean they are 1.5 and 2 away.
    points = [Point(id="near", vector=[-0.5, 0.0, 0.0, 0.0]), Point(id="far", vector=[-1.0, 0.0, 0.0, 0.0])]
    query = [1.0, 0.0, 0.0, 0.0]
    database = _fake(provider, target)
    async with (
        _store(provider, target, fake=database) as store,
        _store(provider, target, fake=database) as other,
        _collection(store, distance=first, points=points) as name,
    ):
        await store.search(name, query, limit=2)
        # Another client drops the collection and makes it again under the same name.
        await other.drop_collection(name)
        await other.create_collection(name, dimension=DIMENSION, distance=then)
        await _seen(other, name, await other.upsert(name, points))
        for limit in (2, 1):
            hits = await store.search(name, query, limit=limit)
            expected = {Distance.DOT: [-0.5, -1.0], Distance.EUCLIDEAN: [1 / 2.5, 1 / 3]}[then][:limit]
            assert [hit.score for hit in hits] == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_a_search_with_no_match_is_an_empty_list(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store) as name:
        assert await store.search(name, [1.0, 0.0, 0.0, 0.0], limit=3, filter=eq("file_id", "none")) == []
        declared = await store.capabilities()
        if Capability.KEYWORD_SEARCH in declared:
            assert await store.keyword_search(name, "xylophone", limit=3) == []
        if Capability.HYBRID_SEARCH in declared:
            hits = await store.hybrid_search(name, [1.0, 0.0, 0.0, 0.0], "revenue", limit=3, filter=eq("page", 9))
            assert hits == []
    async with _store(provider, target) as store, _collection(store, points=[]) as empty:
        assert await store.search(empty, [1.0, 0.0, 0.0, 0.0], limit=3) == []
        assert await store.count(empty) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_keyword_and_hybrid_search_where_declared(provider: str, target: str) -> None:
    async with _store(provider, target) as store, _collection(store) as name:
        declared = await store.capabilities()
        if Capability.KEYWORD_SEARCH not in declared:
            pytest.skip(f"{provider} does not declare keyword search here")
        hits = await store.keyword_search(name, "outage", limit=5)
        assert {hit.id for hit in hits} == {"f3:0", "f3:1"}
        assert all(hit.score > 0 for hit in hits)
        filtered = await store.keyword_search(name, "outage", limit=5, filter=eq("public", True))
        assert [hit.id for hit in filtered] == ["f3:0"]
        if Capability.HYBRID_SEARCH in declared:
            # The vector points at f1, the words at f3: fusion returns both, and the filter holds.
            fused = await store.hybrid_search(name, [1.0, 0.0, 0.0, 0.0], "outage", limit=6)
            ids = {hit.id for hit in fused}
            assert {"f1:0", "f3:0"} <= ids
            scores = [hit.score for hit in fused]
            assert scores == sorted(scores, reverse=True)
            # f1:0 is first on both sides and f1:1 second on both.
            both = await store.hybrid_search(name, [1.0, 0.0, 0.0, 0.0], "revenue", limit=2)
            assert [hit.id for hit in both] == ["f1:0", "f1:1"]
            assert [hit.score for hit in both] == pytest.approx(list(SCENARIOS[provider].fused), abs=1e-4)
            only_f3 = await store.hybrid_search(
                name, [1.0, 0.0, 0.0, 0.0], "outage", limit=6, filter=eq("file_id", "f3")
            )
            assert {hit.id for hit in only_f3} == {"f3:0", "f3:1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_an_undeclared_capability_is_refused_before_any_request(provider: str, target: str) -> None:
    database = _fake(provider, target)
    async with _store(provider, target, fake=database) as setup, _collection(setup) as name:
        async with _store(provider, target, fake=database, capabilities=[]) as store:
            with pytest.raises(CapabilityNotSupportedError):
                await store.keyword_search(name, "revenue", limit=3)
            with pytest.raises(CapabilityNotSupportedError):
                await store.hybrid_search(name, [1.0, 0.0, 0.0, 0.0], "revenue", limit=3)
            with pytest.raises(CapabilityNotSupportedError):
                await store.delete_where(name, eq("file_id", "f1"))
            with pytest.raises(CapabilityNotSupportedError):
                await store.count(name, eq("file_id", "f1"))
            # The calls every provider serves still work.
            assert await store.count(name) == len(POINTS)
        if Capability.COUNT_BY_FILTER in await setup.capabilities():
            assert await setup.count(name, eq("file_id", "f1")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_a_missing_collection_is_not_found(provider: str, target: str) -> None:
    name = f"anyvector_conformance_missing_{uuid.uuid4().hex[:12]}"
    async with _store(provider, target) as store:
        with pytest.raises(NotFoundError):
            await store.describe_collection(name)
        with pytest.raises(NotFoundError):
            await store.search(name, [1.0, 0.0, 0.0, 0.0], limit=1)
        with pytest.raises(NotFoundError):
            await store.upsert(name, POINTS[:1])
        assert await store.drop_collection(name) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "target"), TARGETS)
async def test_probe_answers_with_capabilities_the_metadata_allows(provider: str, target: str) -> None:
    async with _store(provider, target) as store:
        declared = await store.probe()
        assert declared <= AnyVector.get_provider_metadata(provider).capabilities
