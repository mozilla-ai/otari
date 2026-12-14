"""At startup, the stores recorded by the configured operator database's address move to its name."""

import asyncio
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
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
