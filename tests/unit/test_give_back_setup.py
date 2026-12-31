"""A request that will not be dispatched gives back its hold and each container claim once."""

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from gateway.api.routes import _pipeline_tools
from gateway.services.code_execution.containers import ContainerLease


@pytest.fixture
def released() -> Iterator[AsyncMock]:
    with patch.object(_pipeline_tools, "release_reservation", AsyncMock()) as release:
        yield release


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [asyncio.CancelledError(), HTTPException(status_code=402), RuntimeError()], ids=type)
async def test_candidates_sharing_a_container_give_it_back_once(released: AsyncMock, error: BaseException) -> None:
    release = AsyncMock()
    lease = ContainerLease(
        container_id="cntr_held",
        provider="local",
        provider_session_id="session",
        expires_at=datetime.now(UTC),
        hard_expires_at=datetime.now(UTC),
    )
    code: Any = SimpleNamespace(container_lease=lease, containers=SimpleNamespace(release=release))
    refusal = HTTPException(status_code=400)
    web: Any = SimpleNamespace()
    claims: list[Any] = [
        _pipeline_tools._DeclaredClaims(code, web),
        _pipeline_tools._DeclaredClaims(code, web),
        _pipeline_tools._ToolRefusal(refusal, admitted=code),
        _pipeline_tools._ToolRefusal(refusal),
    ]
    ctx: Any = SimpleNamespace(uow=SimpleNamespace(abandon=AsyncMock()))

    await _pipeline_tools._give_back_setup(ctx, claims, error)

    release.assert_awaited_once_with(lease)
    released.assert_awaited_once_with(ctx)
    assert ctx.uow.abandon.await_count == (0 if isinstance(error, HTTPException) else 1)
