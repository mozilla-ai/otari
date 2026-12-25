"""Admitting an API key never needs a second pooled connection while the request holds its first.

The ``last_used_at`` write used to wait for a connection of its own, so a burst of cold-key
requests each held one connection while waiting for another and the pool deadlocked until its
timeout. The pool here holds one connection, so any request that needs two cannot finish.
"""

import asyncio
import logging
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.api.deps import auth as auth_deps
from gateway.api.deps.auth import _bump_last_used_at, _verify_and_update_api_key
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import create_session, dispose_db, get_db, init_db
from gateway.models.api_keys import APIKey
from gateway.repositories.api_keys import ApiKeyRepository

from .conftest import build_test_client

KEY_FORMAT = DefaultApiKeyFormatAdapter(None)
POOL_TIMEOUT_SECONDS = 3.0


def _mint_keys(config: GatewayConfig, master_key_header: dict[str, str], count: int) -> list[dict[str, str]]:
    """Keys that have never been used, minted on an app that is shut down before the caller continues."""
    with contextmanager(build_test_client)(config) as client:
        return [
            client.post(f"{API_ROOT}/keys", json={"key_name": f"cold-{i}"}, headers=master_key_header).json()
            for i in range(count)
        ]


def _last_used(db_session: Session, key_ids: list[str]) -> list[datetime | None]:
    db_session.expire_all()
    rows = db_session.execute(select(APIKey.id, APIKey.last_used_at).where(APIKey.id.in_(key_ids))).all()
    by_id = dict(rows)
    return [by_id[key_id] for key_id in key_ids]


async def _admit(token: str) -> None:
    """One request's share of the work: a session from the request pool, held until it ends."""
    requests = get_db()
    session = await anext(requests)
    try:
        await _verify_and_update_api_key(session, token, KEY_FORMAT)
    finally:
        await requests.aclose()


def _single_connection(config: GatewayConfig) -> GatewayConfig:
    return config.model_copy(update={"db_pool_size": 1, "db_max_overflow": 0, "db_pool_timeout": POOL_TIMEOUT_SECONDS})


def test_cold_key_requests_on_a_one_connection_pool_never_wait_for_a_second_connection(
    test_config: GatewayConfig,
    clean_database: None,
    master_key_header: dict[str, str],
    db_session: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    keys = _mint_keys(test_config, master_key_header, 6)
    tokens = [key["key"] for key in keys]

    async def burst() -> float:
        init_db(_single_connection(test_config))
        try:
            started = time.monotonic()
            await asyncio.gather(*(_admit(token) for token in tokens))
            elapsed = time.monotonic() - started
            await asyncio.gather(*auth_deps._bump_tasks)
            return elapsed
        finally:
            await dispose_db()

    with caplog.at_level(logging.WARNING, logger="gateway"):
        elapsed = asyncio.run(burst())

    assert elapsed < POOL_TIMEOUT_SECONDS / 2, "a request waited on the pool's timeout for a second connection"
    assert not [record for record in caplog.records if "last_used_at" in record.getMessage()]
    assert all(used is not None for used in _last_used(db_session, [key["id"] for key in keys]))


def test_a_burst_on_one_cold_key_writes_last_used_at_once(
    test_config: GatewayConfig,
    clean_database: None,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    keys = _mint_keys(test_config, master_key_header, 1)
    key = keys[0]
    writes: list[str] = []

    async def counted(api_key_id: str, key_hash: str, now: datetime) -> None:
        writes.append(api_key_id)
        await _bump_last_used_at(api_key_id, key_hash, now)

    async def burst() -> None:
        init_db(_single_connection(test_config))
        try:
            await asyncio.gather(*(_admit(key["key"]) for _ in range(20)))
            await asyncio.gather(*auth_deps._bump_tasks)
        finally:
            await dispose_db()

    with patch.object(auth_deps, "_bump_last_used_at", counted):
        asyncio.run(burst())

    assert writes == [key["id"]]
    assert _last_used(db_session, [key["id"]])[0] is not None


@pytest.mark.asyncio
async def test_a_bump_canceled_before_it_starts_does_not_block_the_next_one() -> None:
    api_key = APIKey(id="sk-cancel", key_hash="hash-cancel")
    started = asyncio.Event()

    async def never_runs(*_: object) -> None:
        started.set()

    with patch.object(auth_deps, "_bump_last_used_at", never_runs):
        auth_deps._schedule_last_used_bump(api_key, datetime.now(UTC))
        (task,) = auth_deps._bump_tasks
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert not started.is_set()
    assert "sk-cancel" not in auth_deps._bumps_in_flight
    assert not auth_deps._bump_tasks


def test_a_bump_that_lands_after_a_rotation_does_not_mark_the_new_secret_used(
    test_config: GatewayConfig,
    clean_database: None,
    master_key_header: dict[str, str],
    db_session: Session,
) -> None:
    keys = _mint_keys(test_config, master_key_header, 1)
    key_id = keys[0]["id"]
    db_session.execute(update(APIKey).where(APIKey.id == key_id).values(key_hash="rotated"))
    db_session.commit()

    async def late_bump() -> None:
        init_db(test_config)
        try:
            async with create_session() as session:
                await ApiKeyRepository(session).touch_last_used(key_id, "the-old-hash", datetime.now(UTC))
                await session.commit()
        finally:
            await dispose_db()

    asyncio.run(late_bump())

    assert _last_used(db_session, [key_id]) == [None]
