"""At startup, the stores recorded by the configured operator database's address move to its name."""

import asyncio
import logging
import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger as gateway_logger
from gateway.models.vector_stores import VectorStore
from gateway.services.vector_stores import adopt_operator_database_name
from gateway.services.vector_stores._database import operator_identity

_URL = "http://qdrant.internal:6333"


async def _adopted(name: str | None) -> dict[str, str | None]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        workspace_id = uuid.uuid4()
        async with sessions() as seed:
            for store_id, recorded in (
                ("vs_here", operator_identity("qdrant", _URL)),
                ("vs_also", operator_identity("qdrant", _URL)),
                ("vs_elsewhere", operator_identity("qdrant", "http://other:6333")),
            ):
                seed.add(
                    VectorStore(
                        id=store_id,
                        workspace_id=workspace_id,
                        name=store_id,
                        collection_name=f"otari_{store_id}_v1",
                        embedding_model="m",
                        operator_database=recorded,
                    )
                )
            await seed.commit()
        config = GatewayConfig(
            vector_store_database_provider="qdrant", vector_store_database_url=_URL, vector_store_database_name=name
        )
        async with sessions() as session:
            await adopt_operator_database_name(UnitOfWork(session), config)
        async with sessions() as session:
            rows = (await session.execute(select(VectorStore.id, VectorStore.operator_database))).all()
            return {store_id: recorded for store_id, recorded in rows}
    finally:
        await engine.dispose()


def test_startup_moves_every_store_recorded_by_the_configured_address_to_the_name() -> None:
    recorded = asyncio.run(_adopted("shared-qdrant"))
    assert recorded["vs_here"] == recorded["vs_also"] == "qdrant:name=shared-qdrant"
    assert recorded["vs_elsewhere"] == operator_identity("qdrant", "http://other:6333")


def test_startup_changes_nothing_without_a_name() -> None:
    recorded = asyncio.run(_adopted(None))
    assert recorded["vs_here"] == operator_identity("qdrant", _URL)


async def _a_store_recorded_between_two_starts() -> tuple[str | None, int]:
    """A rolling restart: a named start adopts, an unnamed instance then records a store, a second start runs."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        named = GatewayConfig(
            vector_store_database_provider="qdrant",
            vector_store_database_url=_URL,
            vector_store_database_name="shared-qdrant",
        )
        async with sessions() as session:
            await adopt_operator_database_name(UnitOfWork(session), named)
        async with sessions() as seed:
            seed.add(
                VectorStore(
                    id="vs_late",
                    workspace_id=uuid.uuid4(),
                    name="late",
                    collection_name="otari_vs_late_v1",
                    embedding_model="m",
                    operator_database=operator_identity("qdrant", _URL),
                )
            )
            await seed.commit()
        async with sessions() as session:
            await adopt_operator_database_name(UnitOfWork(session), named)
        async with sessions() as session:
            recorded = (await session.execute(select(VectorStore.operator_database))).scalar_one()
            left = len(
                (
                    await session.execute(
                        select(VectorStore.id).where(VectorStore.operator_database == operator_identity("qdrant", _URL))
                    )
                ).all()
            )
        return recorded, left
    finally:
        await engine.dispose()


def test_a_store_recorded_by_the_url_after_adoption_is_moved_by_the_next_start(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger=gateway_logger.name):
            recorded, left = asyncio.run(_a_store_recorded_between_two_starts())
    finally:
        gateway_logger.removeHandler(caplog.handler)
    assert left == 0
    # Recorded by name, so it is found on the new URL once the URL changes: nothing is left behind.
    assert recorded == operator_identity("qdrant", "https://vectors.example.net", "shared-qdrant")
    # The first start found nothing to move, the second the store recorded in between.
    assert [line[-1] for line in caplog.messages if "at startup" in line] == ["0", "1"]
