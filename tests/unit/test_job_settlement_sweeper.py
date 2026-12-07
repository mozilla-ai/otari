"""The worker that settles deferred jobs survives a failed sweep and logs it without leaking what failed."""

import asyncio
import logging
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.exc import OperationalError

from gateway.api.routes import _job_settlement
from gateway.log_config import logger as gateway_logger

MODULE = "gateway.api.routes._job_settlement"


@pytest.fixture
def gateway_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """The gateway logger does not propagate, so caplog sees it only with its handler attached."""
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        yield caplog
    finally:
        gateway_logger.removeHandler(caplog.handler)


async def _run_two_ticks(videos: AsyncMock, batches: AsyncMock) -> None:
    with patch(f"{MODULE}.sweep_unsettled_videos", new=videos), patch(f"{MODULE}.sweep_unsettled_batches", new=batches):
        worker = asyncio.create_task(_job_settlement.run_job_settlement_sweeper(0.001, AsyncMock(), AsyncMock()))
        while videos.await_count < 2:
            await asyncio.sleep(0.001)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker


@pytest.mark.asyncio
async def test_a_database_error_is_logged_by_its_kind_and_the_sweep_is_retried(
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    failure = OperationalError("SELECT * FROM batches WHERE secret = 'sk-leak'", {}, Exception("sk-leak"))
    videos = AsyncMock(side_effect=failure)

    await _run_two_ticks(videos, AsyncMock(return_value=0))

    records = [record for record in gateway_logs.records if "video jobs failed" in record.getMessage()]
    assert records
    assert all("OperationalError" in record.getMessage() for record in records)
    assert all("sk-leak" not in record.getMessage() and record.exc_info is None for record in records)


@pytest.mark.asyncio
async def test_any_other_error_is_logged_and_the_sweep_is_retried(gateway_logs: pytest.LogCaptureFixture) -> None:
    videos = AsyncMock(side_effect=RuntimeError("provider down"))

    await _run_two_ticks(videos, AsyncMock(return_value=0))

    assert any("video jobs failed" in record.getMessage() for record in gateway_logs.records)
