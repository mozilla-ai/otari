from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from typing import cast
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.inference import BatchRecord
from gateway.models.usage import UsageLog
from gateway.services.budgets import record_external_spend
from gateway.services.inference import BatchResultsService, DeferredChargeError, DeploymentCharge, StoppedBatchCharge


def _usage_row() -> UsageLog:
    return UsageLog(id="batch-row", model="test-model", endpoint="/v1/batches/results", status="success")


@dataclass
class _BatchClaim:
    claim_accounting: AsyncMock
    take_hold: AsyncMock = field(default_factory=lambda: AsyncMock(return_value=None))
    end: AsyncMock = field(default_factory=lambda: AsyncMock(return_value=True))
    unsettled: AsyncMock = field(default_factory=lambda: AsyncMock(return_value=[]))
    mark_attempted: AsyncMock = field(default_factory=AsyncMock)


def _service() -> tuple[BatchResultsService, AsyncSession, _BatchClaim, AsyncMock, AsyncMock, AsyncMock]:
    session = AsyncMock(spec=AsyncSession)
    uow = UnitOfWork(session)
    claim = _BatchClaim(AsyncMock(return_value=True))
    usage_logs = AsyncMock()
    budgets = AsyncMock()
    writer = AsyncMock()
    return BatchResultsService(uow, claim, usage_logs, budgets), session, claim, usage_logs, budgets, writer


async def _account(service: BatchResultsService, writer: AsyncMock) -> bool:
    accounted = await service.account(
        batch_id="batch-1",
        recorded=True,
        logs=[_usage_row()],
        writer=writer,
        cost=Decimal("1.25"),
        total_tokens=10,
        user_id="user-1",
        batch_exempt=False,
        charge=None,
        model="test-model",
        description="openai:test-model",
    )
    return bool(accounted)


@pytest.mark.asyncio
async def test_batch_accounting_commits_once_and_notifies_after_commit() -> None:
    service, session, claim, usage_logs, budgets, writer = _service()
    events: list[str] = []
    cast(AsyncMock, usage_logs.add_many).side_effect = lambda _rows: events.append("usage")
    cast(AsyncMock, session.commit).side_effect = lambda: events.append("commit")
    cast(AsyncMock, writer.after_commit).side_effect = lambda _rows: events.append("after_commit")

    assert await _account(service, writer) is True

    claim.claim_accounting.assert_awaited_once_with("batch-1")
    cast(AsyncMock, usage_logs.add_many).assert_awaited_once()
    budgets.assert_awaited_once_with("user-1", Decimal("1.25"))
    cast(AsyncMock, session.commit).assert_awaited_once()
    cast(AsyncMock, writer.after_commit).assert_awaited_once()
    assert events == ["usage", "commit", "after_commit"]


@pytest.mark.asyncio
async def test_duplicate_batch_claim_skips_writes_and_after_commit() -> None:
    service, session, claim, usage_logs, budgets, writer = _service()
    claim.claim_accounting.return_value = False

    assert await _account(service, writer) is False

    claim.claim_accounting.assert_awaited_once_with("batch-1")
    cast(AsyncMock, usage_logs.add_many).assert_not_awaited()
    budgets.assert_not_awaited()
    cast(AsyncMock, session.commit).assert_awaited_once()
    cast(AsyncMock, writer.after_commit).assert_not_awaited()


@pytest.mark.asyncio
async def test_usage_write_failure_rolls_back_claim_and_skips_settlement() -> None:
    service, session, claim, usage_logs, budgets, writer = _service()
    failure = RuntimeError("usage write failed")
    cast(AsyncMock, usage_logs.add_many).side_effect = failure

    with pytest.raises(RuntimeError, match="usage write failed"):
        await _account(service, writer)

    claim.claim_accounting.assert_awaited_once_with("batch-1")
    cast(AsyncMock, session.commit).assert_not_awaited()
    cast(AsyncMock, session.rollback).assert_awaited_once()
    budgets.assert_not_awaited()
    cast(AsyncMock, writer.after_commit).assert_not_awaited()


def _charge() -> AsyncMock:
    return AsyncMock(spec=DeploymentCharge)


def _stopped(charge: AsyncMock, writer: AsyncMock, *, exempt: bool = False) -> StoppedBatchCharge:
    return StoppedBatchCharge(
        charge=charge,
        amount=Decimal("0.5"),
        description="openai:test-model",
        log=_usage_row(),
        writer=writer,
        user_id="user-1",
        batch_exempt=exempt,
    )


@pytest.mark.asyncio
async def test_a_stopped_batch_is_charged_its_amount_with_no_hold_to_release() -> None:
    """A plan-funded batch holds nothing, and its finished lines are still charged, recorded and folded."""
    service, session, claim, usage_logs, budgets, writer = _service()
    charge = _charge()
    release = AsyncMock()

    ended = await service.end("batch-1", release_hold=release, stopped=_stopped(charge, writer))

    assert ended is True
    release.assert_not_awaited()
    charge.charge.assert_awaited_once()
    assert charge.charge.await_args.args == (Decimal("0.5"),)
    cast(AsyncMock, usage_logs.add_many).assert_awaited_once()
    budgets.assert_awaited_once_with("user-1", Decimal("0.5"))
    cast(AsyncMock, session.commit).assert_awaited_once()
    cast(AsyncMock, writer.after_commit).assert_awaited_once()


@pytest.mark.asyncio
async def test_a_stopped_batchs_charge_and_spend_commit_once_before_the_row_is_told_of() -> None:
    """The spend fold stages in the end's transaction, so one commit lands the end, the charge and the spend."""
    session = AsyncMock(spec=AsyncSession)
    claim = _BatchClaim(AsyncMock(return_value=True))
    writer = AsyncMock()
    service = BatchResultsService(UnitOfWork(session), claim, AsyncMock(), partial(record_external_spend, session))
    events: list[str] = []
    cast(AsyncMock, session.commit).side_effect = lambda: events.append("commit")
    cast(AsyncMock, writer.after_commit).side_effect = lambda _rows: events.append("after_commit")

    assert await service.end("batch-1", release_hold=None, stopped=_stopped(_charge(), writer)) is True

    cast(AsyncMock, session.execute).assert_awaited()
    assert events == ["commit", "after_commit"]


@pytest.mark.asyncio
async def test_a_stopped_batch_of_an_exempt_key_is_recorded_without_folding_spend() -> None:
    service, _, _, usage_logs, budgets, writer = _service()

    await service.end("batch-1", release_hold=None, stopped=_stopped(_charge(), writer, exempt=True))

    cast(AsyncMock, usage_logs.add_many).assert_awaited_once()
    budgets.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_stopped_batch_whose_charge_fails_is_not_ended() -> None:
    """The end, the hold's release, the row and the spend roll back with the charge, so the next sweep tries again."""
    service, session, claim, usage_logs, budgets, writer = _service()
    claim.take_hold.return_value = (Decimal("2"), "hold-1")
    charge = _charge()
    charge.charge.side_effect = RuntimeError("ledger down")
    release = AsyncMock()

    with pytest.raises(RuntimeError, match="ledger down"):
        await service.end("batch-1", release_hold=release, stopped=_stopped(charge, writer))

    claim.end.assert_awaited_once_with("batch-1")
    release.assert_awaited_once_with(Decimal("2"), "hold-1")
    cast(AsyncMock, usage_logs.add_many).assert_not_awaited()
    budgets.assert_not_awaited()
    cast(AsyncMock, session.commit).assert_not_awaited()
    cast(AsyncMock, session.rollback).assert_awaited_once()
    cast(AsyncMock, writer.after_commit).assert_not_awaited()


@pytest.mark.asyncio
async def test_a_completed_batch_whose_charge_fails_is_left_unaccounted() -> None:
    """The claim, rows and hold release roll back with the charge, so a later read or sweep charges the batch."""
    service, session, claim, _, budgets, writer = _service()
    claim.take_hold.return_value = (Decimal("2"), "hold-1")
    charge = _charge()
    charge.charge_owed.side_effect = DeferredChargeError()
    release = AsyncMock()

    with pytest.raises(DeferredChargeError):
        await service.account(
            batch_id="batch-1",
            recorded=True,
            logs=[_usage_row()],
            writer=writer,
            cost=Decimal("1.25"),
            total_tokens=10,
            user_id="user-1",
            batch_exempt=False,
            charge=charge,
            model="test-model",
            description="openai:test-model",
            release_hold=release,
        )

    release.assert_awaited_once_with(Decimal("2"), "hold-1")
    budgets.assert_not_awaited()
    cast(AsyncMock, session.commit).assert_not_awaited()
    cast(AsyncMock, session.rollback).assert_awaited_once()
    cast(AsyncMock, writer.after_commit).assert_not_awaited()


@pytest.mark.asyncio
async def test_the_batches_due_for_settlement_are_marked_tried_in_the_same_commit() -> None:
    service, session, claim, _, _, _ = _service()
    records = [BatchRecord(id="batch-1"), BatchRecord(id="batch-2")]
    claim.unsettled.return_value = records
    before = now = datetime.now(UTC)

    due = await service.due_for_settlement(created_before=before, limit=2, now=now)

    assert due == records
    claim.unsettled.assert_awaited_once_with(created_before=before, limit=2)
    claim.mark_attempted.assert_awaited_once_with(["batch-1", "batch-2"], at=now)
    cast(AsyncMock, session.commit).assert_awaited_once()
