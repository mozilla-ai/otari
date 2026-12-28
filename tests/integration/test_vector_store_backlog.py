import asyncio
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert
from sqlalchemy.orm import Session

from gateway.core.config import GatewayConfig
from gateway.metrics import REGISTRY
from gateway.models.vector_stores import VectorStoreLeftover
from gateway.services.vector_stores._backlog import Backlog, VectorStoreBacklog

from .conftest import build_test_client, declared_test_providers


@pytest.fixture
def api_only(
    postgres_url: str, clean_database: None, test_db: Session, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, asyncio.Event]]:
    """An instance with metrics on and ingestion off, on a database where one removal waits."""
    test_db.execute(
        insert(VectorStoreLeftover).values(
            workspace_id=uuid.uuid4(),
            vector_store_id="vs_1",
            collection_names=[],
            run_after=datetime.now(UTC) - timedelta(minutes=5),
        )
    )
    test_db.commit()
    counted = asyncio.Event()
    read = VectorStoreBacklog.read

    async def and_say_so(self: VectorStoreBacklog) -> Backlog:
        backlog = await read(self)
        asyncio.get_running_loop().call_soon(counted.set)
        return backlog

    monkeypatch.setattr(VectorStoreBacklog, "read", and_say_so)
    config = GatewayConfig(
        providers=declared_test_providers(),
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        enable_metrics=True,
        vector_store_ingestion_enabled=False,
    )
    for client in build_test_client(config):
        yield client, counted


def test_an_instance_that_ingests_nothing_reports_what_waits(api_only: tuple[TestClient, asyncio.Event]) -> None:
    client, counted = api_only
    assert client.portal is not None
    client.portal.call(asyncio.wait_for, counted.wait(), 30)

    lines = client.get("/metrics").text.splitlines()

    assert "gateway_vector_store_removals_waiting 1.0" in lines
    assert "gateway_vector_store_ingestion_waiting 0.0" in lines
    assert "gateway_vector_store_ingestion_running 0.0" in lines
    oldest = REGISTRY.get_sample_value("gateway_vector_store_removals_oldest_waiting_seconds")
    assert oldest is not None and oldest >= 300
