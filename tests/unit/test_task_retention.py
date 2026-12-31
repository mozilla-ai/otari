"""The task context retention loop outlives whatever one sweep raises."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import pytest

from gateway.services.usage_and_telemetry import _task_retention
from gateway.services.usage_and_telemetry._task_retention import TaskContextRetention


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionRefusedError(), RuntimeError("defect")], ids=type)
async def test_a_sweep_that_fails_leaves_the_loop_running(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    @asynccontextmanager
    async def unit_of_work() -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(_task_retention, "create_unit_of_work", unit_of_work)
    service: Any = AsyncMock()
    service.expire_task_contexts.side_effect = error

    await TaskContextRetention(lambda _: service, max_age_days=1, interval=1).sweep()

    service.expire_task_contexts.assert_awaited_once()
