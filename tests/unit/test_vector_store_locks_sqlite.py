"""The vector store row locks hold on SQLite, the OSS edition's default engine.

SQLite has no row locks, so ``FOR UPDATE`` is dropped there and two
transactions could both read a connection and decide on it. The locked reads
write first, which takes the engine's one write lock, so the second waits for
the first to commit and then reads what it wrote. Every integration test runs
on PostgreSQL, so this is the only place the SQLite side is exercised.
"""

import asyncio
import uuid
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorDatabaseConnection, VectorStore
from gateway.repositories.vector_stores.vector_database_connection_repository import (
    VectorDatabaseConnectionRepository,
)
from gateway.repositories.vector_stores.vector_store_repository import VectorStoreRepository


async def _second_waits_for_the_first(tmp_path: Path, scenario: str) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'locks.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        workspace_id = uuid.uuid4()
        async with sessions() as seed:
            seed.add(VectorDatabaseConnection(workspace_id=workspace_id, provider="qdrant", api_base="https://a"))
            seed.add(
                VectorStore(id="vs_1", workspace_id=workspace_id, name="n", collection_name="c", embedding_model="m")
            )
            await seed.commit()

        async def read(uow: UnitOfWork) -> str | None:
            if scenario == "connection":
                connection = await VectorDatabaseConnectionRepository(uow).for_workspace_locked(workspace_id)
                return None if connection is None else connection.api_base
            store = await VectorStoreRepository(uow).managed_locked("vs_1", workspace_id)
            return None if store is None else store.name

        async def second_reads(uow: UnitOfWork) -> str | None:
            async with uow:
                return await read(uow)

        async with sessions() as first_session, sessions() as second_session:
            first = UnitOfWork(first_session)
            async with first:
                assert await read(first) is not None
                waiting = asyncio.create_task(second_reads(UnitOfWork(second_session)))
                await asyncio.sleep(0.3)
                # A connection move, or a forget, still deciding: the other must not have read yet.
                assert not waiting.done()
                if scenario == "connection":
                    connection = await VectorDatabaseConnectionRepository(first).for_workspace_locked(workspace_id)
                    assert connection is not None
                    connection.api_base = "https://b"
                else:
                    store = await VectorStoreRepository(first).managed_locked("vs_1", workspace_id)
                    assert store is not None
                    store.name = "renamed"
            # It reads what the first committed, not what it would have read before.
            assert await asyncio.wait_for(waiting, 5) == ("https://b" if scenario == "connection" else "renamed")
    finally:
        await engine.dispose()


def test_a_second_connection_lock_waits_for_the_first_and_reads_its_change(tmp_path: Path) -> None:
    asyncio.run(_second_waits_for_the_first(tmp_path, "connection"))


def test_a_second_store_lock_waits_for_the_first_and_reads_its_change(tmp_path: Path) -> None:
    asyncio.run(_second_waits_for_the_first(tmp_path, "store"))


async def _two_workers_and_a_key_change(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'names.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        connection_id = uuid.uuid4()
        async with sessions() as seed:
            seed.add(
                VectorStore(
                    id="vs_1",
                    workspace_id=uuid.uuid4(),
                    connection_id=connection_id,
                    name="n",
                    collection_name="otari_vs_1_v1",
                    embedding_model="m",
                )
            )
            await seed.commit()

        async def settled(revision: int) -> tuple[str, str | None]:
            async with sessions() as session, UnitOfWork(session) as uow:
                store, given_up = await VectorStoreRepository(uow).settle_collection(
                    "vs_1", revision=revision, region="aws/us-east-1"
                )
                assert store is not None
                return store.collection_name, given_up

        async def recorded(name: str) -> bool:
            async with sessions() as session, UnitOfWork(session) as uow:
                return await VectorStoreRepository(uow).record_collection("vs_1", name, 8)

        async def abandoned(uow: UnitOfWork) -> list[str]:
            async with uow:
                return [name for _, name in await VectorStoreRepository(uow).abandon_unrecorded(connection_id)]

        first, _ = await settled(0)
        second, given_up = await settled(2)
        assert (given_up, second != first) == (first, True)
        # The first worker is back from making the collection the store moved off.
        assert await recorded(first) is False

        async with sessions() as one, sessions() as other:
            holding = UnitOfWork(one)
            async with holding:
                assert await VectorStoreRepository(holding).record_collection("vs_1", second, 8) is True
                waiting = asyncio.create_task(abandoned(UnitOfWork(other)))
                await asyncio.sleep(0.3)
                assert not waiting.done()
            # Recorded meanwhile, so the store keeps it.
            assert await asyncio.wait_for(waiting, 5) == []
    finally:
        await engine.dispose()


def test_a_collection_is_recorded_only_under_the_name_its_store_has_and_then_kept(tmp_path: Path) -> None:
    asyncio.run(_two_workers_and_a_key_change(tmp_path))
