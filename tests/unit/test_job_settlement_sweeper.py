"""The worker that settles deferred jobs: it survives a failed sweep, and what each sweep relies on."""

import asyncio
import logging
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.batch_request_counts import BatchRequestCounts
from sqlalchemy import create_engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from gateway.api.routes import _batch_settlement, _job_settlement, _video_settlement
from gateway.api.routes._settlement_sweep import settle_each
from gateway.api.routes.batches import BATCH_HOLD
from gateway.api.routes.videos import VIDEO_HOLD
from gateway.log_config import logger as gateway_logger
from gateway.models.base import Base
from gateway.models.inference import BatchRecord, VideoJobRecord
from gateway.models.users import User
from gateway.services.inference import DeferredChargeError, deferred_charge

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


def test_the_sweeps_give_up_only_once_the_billing_port_has_released_the_hold() -> None:
    """``_give_up`` releases nothing, which is sound only because every hold has lapsed by then."""
    assert _batch_settlement.GIVE_UP_AFTER > BATCH_HOLD
    assert _video_settlement.GIVE_UP_AFTER > VIDEO_HOLD


@pytest.mark.parametrize("model", [BatchRecord, VideoJobRecord])
def test_the_creation_time_the_sweeps_compare_reads_back_aware_on_sqlite(
    model: type[BatchRecord] | type[VideoJobRecord],
) -> None:
    """A naive value would raise against the sweep's aware ``now`` and end the pass."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    try:
        with Session(engine) as db:
            db.add(User(user_id="owner"))
            db.add(model(id="job-1", provider="openai", model="m", user_id="owner"))
            db.commit()
        with Session(engine) as db:
            created_at = db.scalars(select(model.created_at)).one()
    finally:
        engine.dispose()

    assert created_at.tzinfo is not None
    assert created_at <= datetime.now(UTC)


@pytest.mark.asyncio
async def test_a_deferred_charge_that_fails_raises_and_logs_no_detail(gateway_logs: pytest.LogCaptureFixture) -> None:
    billing = AsyncMock()
    billing.charge.side_effect = OperationalError("UPDATE ledger SET secret = 'sk-leak'", {}, Exception("sk-leak"))
    charge = deferred_charge(
        billing,
        organization_id=uuid.uuid4(),
        api_key_id=None,
        creator_user_id=None,
        provider="openai",
        model="gpt-4o",
    )

    with pytest.raises(DeferredChargeError):
        await charge.charge_owed(
            Decimal("1"), model="gpt-4o", description="openai:gpt-4o", expects_cost=True, key="batch:b1"
        )

    records = [record for record in gateway_logs.records if "deferred" in record.getMessage()]
    assert records
    assert all("sk-leak" not in record.getMessage() and record.exc_info is None for record in records)


def test_a_stopped_batchs_share_rounds_half_up_to_the_micro_dollar() -> None:
    share = _batch_settlement._finished_share(Decimal("0.000005"), BatchRequestCounts(total=2, completed=1, failed=0))

    assert share == Decimal("0.000003")


@pytest.mark.parametrize(
    ("total", "completed"), [(0, 0), (4, 0)], ids=["no lines counted", "none of its lines finished"]
)
def test_a_stopped_batch_whose_provider_counts_no_finished_line_comes_to_nothing(total: int, completed: int) -> None:
    counts = BatchRequestCounts(total=total, completed=completed, failed=total)

    assert _batch_settlement._finished_share(Decimal("2"), counts) == Decimal("0")


def test_a_stopped_batch_whose_provider_gives_no_counts_has_no_share_yet() -> None:
    assert _batch_settlement._finished_share(Decimal("2"), None) is None


def _due(record_id: str, *, age: timedelta) -> SimpleNamespace:
    return SimpleNamespace(id=record_id, provider="openai", created_at=datetime(2026, 1, 8, tzinfo=UTC) - age)


@pytest.mark.asyncio
async def test_a_record_that_fails_is_ended_only_once_past_its_give_up(gateway_logs: pytest.LogCaptureFixture) -> None:
    now = datetime(2026, 1, 8, tzinfo=UTC)
    young, old = _due("job_young", age=timedelta(days=1)), _due("job_old", age=timedelta(days=8))
    end_uncharged = AsyncMock(return_value=True)

    finished = await settle_each(
        [young, old],
        noun="video job",
        settle=AsyncMock(side_effect=RuntimeError("provider down")),
        end_uncharged=end_uncharged,
        now=now,
        give_up_after=timedelta(days=7),
    )

    assert finished == 1
    end_uncharged.assert_awaited_once_with(old)
    messages = [record.getMessage() for record in gateway_logs.records]
    assert any(m.startswith("Could not settle video job job_young on openai (RuntimeError)") for m in messages)
    assert any(m.startswith("Video job job_old on openai could not be settled within") for m in messages)


@pytest.mark.asyncio
async def test_a_give_up_whose_end_cannot_be_written_is_counted_unfinished(
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    failure = OperationalError("UPDATE batches", {}, Exception("down"))

    finished = await settle_each(
        [_due("batch_old", age=timedelta(days=8))],
        noun="batch",
        settle=AsyncMock(return_value=False),
        end_uncharged=AsyncMock(side_effect=failure),
        now=datetime(2026, 1, 8, tzinfo=UTC),
        give_up_after=timedelta(days=7),
    )

    assert finished == 0
    assert any(record.getMessage().startswith("Could not end batch batch_old") for record in gateway_logs.records)
