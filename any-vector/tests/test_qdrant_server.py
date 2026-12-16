"""Qdrant behaviors that depend on the server's version or on what another client left in a collection.

Each test runs against the fake at 1.20.3 and at 1.19.0, and against a live
server when ``ANY_VECTOR_QDRANT_URL`` names one; a test that needs keyword
scoring, or its absence, skips on a server that does not match. Collections are
named ``anyvector_server_<random>`` and dropped afterwards.
"""

import os
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
import pytest
from qdrant_fake import FakeQdrant

from any_vector import AnyVector, Capability, KeywordIndexError, NotFoundError, Point, ProviderError, and_, eq, in_
from any_vector.providers.qdrant import point_id

FAKE_BASE = "http://qdrant.fake:6333"
TARGETS = ["fake-1.20.3", "fake-1.19.0", "live"]


class Target:
    """Clients of one server, sharing it, plus a raw client to do what another tool would."""

    def __init__(self, stack: AsyncExitStack, transport: httpx.AsyncBaseTransport | None, base: str, key: str | None):
        self._stack, self._transport, self.base, self._key = stack, transport, base, key

    async def store(self, **kwargs: Any) -> AnyVector:
        client = await self._stack.enter_async_context(httpx.AsyncClient(transport=self._transport))
        store = AnyVector.create("qdrant", api_base=self.base, api_key=self._key, client=client, **kwargs)
        return await self._stack.enter_async_context(store)

    async def raw(self, method: str, path: str, body: Any) -> httpx.Response:
        headers = {"api-key": self._key} if self._key else {}
        async with httpx.AsyncClient(transport=self._transport) as client:
            return await client.request(
                method, f"{self.base}{path}", json=body, headers=headers, params={"wait": "true"}
            )


@asynccontextmanager
async def _target(name: str) -> AsyncIterator[Target]:
    async with AsyncExitStack() as stack:
        if name == "live":
            url = os.environ.get("ANY_VECTOR_QDRANT_URL")
            if not url:
                pytest.skip("set ANY_VECTOR_QDRANT_URL to run against a live Qdrant")
            yield Target(stack, None, url, os.environ.get("ANY_VECTOR_QDRANT_API_KEY") or None)
        else:
            yield Target(stack, FakeQdrant(version=name.removeprefix("fake-")).transport(), FAKE_BASE, None)


@asynccontextmanager
async def _collection(target: Target) -> AsyncIterator[str]:
    name = f"anyvector_server_{uuid.uuid4().hex[:12]}"
    try:
        yield name
    finally:
        await (await target.store()).drop_collection(name)


async def _scores_text(target: Target) -> bool:
    return Capability.KEYWORD_SEARCH in await (await target.store()).probe()


async def _text_index_params(target: Target, name: str) -> dict[str, Any]:
    info = await target.raw("GET", f"/collections/{name}", None)
    params: dict[str, Any] = info.json()["result"]["payload_schema"]["text"]["params"]
    return params


POINTS = [
    Point(id="a", vector=[1.0, 0.0], text="the outage report"),
    Point(id="b", vector=[0.0, 1.0], text="a holiday schedule"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_a_collection_without_a_keyword_index_says_so_and_is_repaired_when_ensured(target_name: str) -> None:
    async with _target(target_name) as target, _collection(target) as name:
        if not await _scores_text(target):
            pytest.skip("the server does not score keywords")
        # A client told it has no keyword search builds no index, as another tool would not.
        await (await target.store(capabilities=[])).create_collection(name, dimension=2)
        store = await target.store()
        await store.upsert(name, POINTS)
        with pytest.raises(KeywordIndexError) as caught:
            await store.keyword_search(name, "outage", limit=2)
        assert (caught.value.status, caught.value.tag) == (400, "keyword_index_missing")
        with pytest.raises(KeywordIndexError):
            await store.hybrid_search(name, [1.0, 0.0], "outage", limit=2)
        await store.create_collection(name, dimension=2)
        assert [hit.id for hit in await store.keyword_search(name, "outage", limit=2)] == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_a_key_indexed_later_can_be_deleted_by_on_a_strict_collection(target_name: str) -> None:
    """Strict mode refuses a filter on a key the collection was created without; indexing the key later allows it."""
    async with _target(target_name) as target, _collection(target) as name:
        store = await target.store()
        await store.create_collection(name, dimension=2, indexed_keys=["file_id"])
        strict = {"enabled": True, "unindexed_filtering_update": False}
        assert (await target.raw("PATCH", f"/collections/{name}", {"strict_mode_config": strict})).status_code == 200
        points = [
            Point(id=mark, vector=[1.0, 0.0], metadata={"file_id": "f1", "ingestion_id": mark}) for mark in ("g1", "g2")
        ]
        await store.upsert(name, points)
        gone = and_(eq("file_id", "f1"), in_("ingestion_id", ["g1"]))
        with pytest.raises(ProviderError) as caught:
            await store.delete_where(name, gone)
        assert caught.value.status in (400, 403)

        await store.ensure_indexes(name, ["file_id", "ingestion_id"])
        await store.delete_where(name, gone)
        assert [record.id for record in await store.fetch(name, ["g1", "g2"])] == ["g2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_ensuring_indexes_never_creates_the_collection(target_name: str) -> None:
    async with _target(target_name) as target, _collection(target) as name:
        store = await target.store()
        for _ in range(2):
            with pytest.raises(NotFoundError):
                await store.ensure_indexes(name, ["file_id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_an_index_that_does_not_score_is_repaired_when_ensured(target_name: str) -> None:
    async with _target(target_name) as target, _collection(target) as name:
        if not await _scores_text(target):
            pytest.skip("the server does not score keywords")
        await (await target.store(capabilities=[])).create_collection(name, dimension=2)
        unscored = {"field_name": "text", "field_schema": {"type": "text", "tokenizer": "word", "lowercase": True}}
        assert (await target.raw("PUT", f"/collections/{name}/index", unscored)).status_code == 200
        store = await target.store()
        await store.upsert(name, POINTS)
        with pytest.raises(KeywordIndexError) as caught:
            await store.keyword_search(name, "outage", limit=2)
        assert caught.value.tag == "keyword_index_missing"
        await store.create_collection(name, dimension=2, keyword_language="english")
        assert [hit.id for hit in await store.keyword_search(name, "outage", limit=2)] == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_repairing_an_index_that_does_not_score_keeps_its_language(target_name: str) -> None:
    async with _target(target_name) as target, _collection(target) as name:
        if not await _scores_text(target):
            pytest.skip("the server does not score keywords")
        await (await target.store(capabilities=[])).create_collection(name, dimension=2)
        stemmed = {
            "field_name": "text",
            "field_schema": {
                "type": "text",
                "tokenizer": "word",
                "lowercase": True,
                "stemmer": {"type": "snowball", "language": "english"},
            },
        }
        assert (await target.raw("PUT", f"/collections/{name}/index", stemmed)).status_code == 200
        store = await target.store()
        # Forgetting the language does not rebuild the index without its stemmer.
        with pytest.raises(KeywordIndexError) as caught:
            await store.create_collection(name, dimension=2)
        assert (caught.value.tag, caught.value.found, caught.value.asked) == (
            "keyword_language_mismatch",
            "english",
            None,
        )
        params = await _text_index_params(target, name)
        assert (params["stemmer"]["language"], params.get("scoring")) == ("english", None)
        await store.create_collection(name, dimension=2, keyword_language="english")
        params = await _text_index_params(target, name)
        assert params["stemmer"]["language"] == "english" and params["scoring"]
        await store.upsert(name, POINTS)
        assert [hit.id for hit in await store.keyword_search(name, "outage", limit=2)] == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_an_index_for_another_language_is_refused_not_rebuilt(target_name: str) -> None:
    async with _target(target_name) as target, _collection(target) as name:
        if not await _scores_text(target):
            pytest.skip("the server does not score keywords")
        store = await target.store()
        await store.create_collection(name, dimension=2, keyword_language="english")
        for asked in ("french", None):
            with pytest.raises(KeywordIndexError) as caught:
                await store.create_collection(name, dimension=2, keyword_language=asked)
            assert (caught.value.tag, caught.value.found, caught.value.asked) == (
                "keyword_language_mismatch",
                "english",
                asked,
            )
        # The same language, however it is spelled, is the same index.
        await store.create_collection(name, dimension=2, keyword_language="English")


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_a_server_that_drops_scoring_is_caught_when_the_index_is_built(target_name: str) -> None:
    async with _target(target_name) as target, _collection(target) as name:
        if await _scores_text(target):
            pytest.skip("the server scores keywords")
        # Told the server scores keywords when it does not, as a stale connection test could.
        store = await target.store(capabilities=list(Capability))
        with pytest.raises(KeywordIndexError) as caught:
            await store.create_collection(name, dimension=2)
        assert caught.value.tag == "keyword_index_unscored"


@pytest.mark.asyncio
@pytest.mark.parametrize("target_name", TARGETS)
async def test_the_point_id_of_one_record_used_as_an_id_is_another_record(target_name: str) -> None:
    async with _target(target_name) as target, _collection(target) as name:
        store = await target.store()
        await store.create_collection(name, dimension=2)
        await store.upsert(name, POINTS)
        stored_as = point_id("a")
        await store.delete(name, [stored_as])
        await store.upsert(name, [Point(id=stored_as, vector=[0.0, 1.0], text="impostor")])
        assert [record.text for record in await store.fetch(name, ["a", stored_as])] == [
            "the outage report",
            "impostor",
        ]


@pytest.mark.parametrize("target_name", TARGETS)
@pytest.mark.asyncio
async def test_a_missing_collection_is_not_found_and_dropping_it_is_false(target_name: str) -> None:
    async with _target(target_name) as target:
        store = await target.store()
        missing = f"anyvector_server_{uuid.uuid4().hex[:12]}"
        with pytest.raises(NotFoundError):
            await store.delete(missing, ["a"])
        with pytest.raises(NotFoundError):
            await store.delete_where(missing, eq("file_id", "f"))
        with pytest.raises(NotFoundError):
            await store.count(missing)
        assert await store.drop_collection(missing) is False
