"""Unit tests for module-level state reset helpers."""

from types import SimpleNamespace
from typing import cast

import pytest
from fastapi import Request

from gateway.api.deps import get_config, reset_config, set_config
from gateway.core.config import GatewayConfig
from gateway.core.database import init_db, reset_db


def _request_without_app_config() -> Request:
    """Build a minimal request whose app state has no config attached.

    Forces ``get_config`` down its legacy module-level fallback path so the
    compatibility shim (``set_config`` / ``reset_config``) can be exercised in
    isolation from ``app.state``.
    """
    return cast(Request, SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace())))


@pytest.mark.asyncio
async def test_reset_config_clears_state() -> None:
    config = GatewayConfig(
        database_url="postgresql://localhost/test",
        master_key="test",
    )
    request = _request_without_app_config()

    set_config(config)
    assert await get_config(request) is config

    reset_config()

    with pytest.raises(RuntimeError, match="Config not initialized"):
        await get_config(request)


def test_two_apps_hold_independent_configs() -> None:
    """Two apps in one process must not share a single config instance."""
    from gateway.main import create_app

    config_a = GatewayConfig(database_url="sqlite:///./a.db", master_key="key-a", auto_migrate=False)
    config_b = GatewayConfig(database_url="sqlite:///./b.db", master_key="key-b", auto_migrate=False)

    app_a = create_app(config_a)
    app_b = create_app(config_b)

    assert app_a.state.config is config_a
    assert app_b.state.config is config_b
    assert app_a.state.config is not app_b.state.config
    assert app_a.state.config.master_key == "key-a"
    assert app_b.state.config.master_key == "key-b"

    reset_config()


def test_reset_db_allows_reinit() -> None:
    from gateway.core import database

    # Only PostgreSQL has a second engine. Nothing connects.
    config = GatewayConfig(database_url="postgresql+asyncpg://u:p@localhost:5432/db", auto_migrate=False)
    init_db(config)
    first = database._engine
    assert first is not None
    assert database._log_engine is not None

    reset_db()

    assert database._engine is None
    assert database._SessionLocal is None
    # The metering pool is a second engine and has to be reset with the first,
    # or a re-init leaves the usage-log writer bound to a disposed one.
    assert database._log_engine is None
    assert database._LogSessionLocal is None

    init_db(config)
    assert database._engine is not None
    assert database._engine is not first
    reset_db()
