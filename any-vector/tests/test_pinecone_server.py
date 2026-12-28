"""What the Pinecone adapter relies on that only the real service can show. Runs when ``ANY_VECTOR_PINECONE_API_KEY``
is set, and deletes the indexes it makes.
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pinecone_live
import pytest

from any_vector import AnyVector, AuthenticationError, Point, ProviderError, and_, eq, in_

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not os.environ.get(pinecone_live.KEY_ENV), reason=f"set {pinecone_live.KEY_ENV} to run against Pinecone"
    ),
]


@pytest.fixture(scope="module", autouse=True)
def left_clean() -> Iterator[None]:
    yield
    pinecone_live.delete_indexes()


@asynccontextmanager
async def _docs(**kwargs: Any) -> AsyncIterator[tuple[AnyVector, str]]:
    settings = {"api_key": os.environ[pinecone_live.KEY_ENV], "label": pinecone_live.LABEL, **kwargs}
    async with AnyVector.create("pinecone", **settings) as store:
        name = f"anyvector_server_{uuid.uuid4().hex[:12]}"
        await store.create_collection(name, dimension=2)
        try:
            yield store, name
        finally:
            await store.drop_collection(name)


async def _seen(store: AnyVector, name: str, marker: str | None) -> None:
    assert marker is not None, "the service no longer says where a write is in its log"
    async with asyncio.timeout(60):
        while not await store.is_searchable(name, marker):
            await asyncio.sleep(0.25)


async def test_the_most_the_adapter_lets_through_is_taken() -> None:
    # Each is at one of the adapter's own limits, so the service refusing one means a limit moved.
    texts = {
        "bytes": "é" * 499 + " " + "abcdefghi " * 9_900,
        "words": "ab " * 9_999,
        "unbroken": "QUJD" * 6_000,
        "wide": "漢" * 8_000,
    }
    points = [Point(id=id, vector=[1.0, 0.5], text=text) for id, text in texts.items()]
    points.append(Point(id="metadata", vector=[1.0, 0.5], metadata={"kept_once": "é" * 20_000, "page": 2**53 + 1}))
    points.append(Point(id="twice", vector=[1.0, 0.5], metadata={"kept_twice": "é" * 10_000}))
    async with _docs() as (store, name):
        await _seen(store, name, await store.upsert(name, points))
        hits = {hit.id: hit for hit in await store.search(name, [1.0, 0.5], limit=10)}
        assert {hit.id: (hit.text, hit.metadata) for hit in hits.values()} == {
            point.id: (point.text, point.metadata) for point in points
        }
        assert await store.keyword_search(name, "漢" * 8_000, limit=1)


async def test_a_large_write_goes_through_in_parts() -> None:
    points = [Point(id=str(n), vector=[1.0, n / 100], text="abcdefghijklmnopqrs " * 4_000) for n in range(60)]
    async with _docs() as (store, name):
        await _seen(store, name, await store.upsert(name, points))
        assert len(await store.search(name, [1.0, 0.0], limit=100)) == 60


async def test_a_delete_by_filter_sees_what_was_written_just_before() -> None:
    async with _docs() as (store, name):
        for n in range(5):
            await store.upsert(
                name,
                [Point(id=f"{n}:{m}", vector=[1.0, m], metadata={"file_id": "f", "run": f"r{n}"}) for m in range(200)],
            )
            marker = await store.delete_where(name, and_(eq("file_id", "f"), in_("run", [f"r{n}"])))
        await _seen(store, name, marker)
        assert await store.search(name, [1.0, 0.0], limit=100) == []


async def test_a_region_the_plan_or_pinecone_does_not_have_is_named_as_the_reason() -> None:
    async with AnyVector.create(
        "pinecone", api_key=os.environ[pinecone_live.KEY_ENV], label=pinecone_live.LABEL, region="aws/nowhere-1"
    ) as store:
        with pytest.raises(ProviderError) as caught:
            await store.create_collection("docs", dimension=2)
    assert caught.value.tag == "region_refused"


async def test_a_refused_key() -> None:
    async with AnyVector.create("pinecone", api_key="not-a-key") as store:
        with pytest.raises(AuthenticationError):
            await store.probe()
