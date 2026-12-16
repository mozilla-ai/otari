"""Account completed batch results as one transactional business step."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.inference import BatchRecord
from gateway.models.usage import UsageLog
from gateway.ports.billing_port import NO_TOOLS
from gateway.services.inference._deployment_funding import DeploymentCharge, batch_charge_key


class _BatchUsageWriter(Protocol):
    async def put(self, log: UsageLog) -> bool: ...

    async def after_commit(self, logs: list[UsageLog]) -> None: ...


class _BatchClaim(Protocol):
    async def claim_accounting(self, batch_id: str) -> bool: ...

    async def take_hold(self, batch_id: str) -> tuple[Decimal, str] | None: ...

    async def end(self, batch_id: str) -> bool: ...

    async def unsettled(self, *, created_before: datetime, limit: int) -> list[BatchRecord]: ...

    async def mark_attempted(self, batch_ids: list[str], *, at: datetime) -> None: ...


class _UsageLogRepository(Protocol):
    async def add_many(self, rows: list[UsageLog]) -> None: ...


@dataclass(frozen=True)
class StoppedBatchCharge:
    """What a batch its provider stopped part way is charged, and how the charge is recorded.

    ``amount`` is what its finished lines come to, which no results report.
    ``log`` is the usage row recording it, and ``user_id`` the owner whose
    spend it folds into, unless ``batch_exempt``.
    """

    charge: DeploymentCharge
    amount: Decimal
    description: str
    log: UsageLog
    writer: _BatchUsageWriter
    user_id: str | None
    batch_exempt: bool


class BatchResultsService:
    """Claim, write, settle and publish completed batch usage."""

    def __init__(
        self,
        uow: UnitOfWork,
        batches: _BatchClaim,
        usage_logs: _UsageLogRepository,
        fold_spend: Callable[[str, Decimal], Awaitable[None]],
    ) -> None:
        self._uow = uow
        self._batches = batches
        self._usage_logs = usage_logs
        self._fold_spend = fold_spend

    async def account(
        self,
        *,
        batch_id: str,
        recorded: bool,
        logs: list[UsageLog],
        writer: _BatchUsageWriter,
        cost: Decimal | None,
        total_tokens: int,
        user_id: str | None,
        batch_exempt: bool,
        charge: DeploymentCharge | None,
        model: str,
        description: str,
        release_hold: Callable[[Decimal, str], Awaitable[None]] | None = None,
    ) -> bool:
        """Account a batch once, keeping claim, rows and settlement in one UoW block.

        ``release_hold`` ends the hold the batch's creation claimed, before its
        charge. A batch already accounted or ended is not accounted again.

        Raises:
            DeferredChargeError: If the charge fails; the claim, rows and hold
                release roll back with it, so a later read or sweep charges the batch.

        """
        if not recorded:
            for log in logs:
                await writer.put(log)
            return bool(logs)

        async with self._uow:
            if not await self._batches.claim_accounting(batch_id):
                return False
            if release_hold is not None and (taken := await self._batches.take_hold(batch_id)) is not None:
                await release_hold(*taken)
            await self._usage_logs.add_many(logs)
            if charge is not None:
                await charge.charge_owed(
                    cost,
                    model=model,
                    description=description,
                    expects_cost=bool(total_tokens),
                    key=batch_charge_key(batch_id),
                )
            if cost and user_id and not batch_exempt:
                await self._fold_spend(user_id, cost)

        await writer.after_commit(logs)
        return True

    async def end(
        self,
        batch_id: str,
        *,
        release_hold: Callable[[Decimal, str], Awaitable[None]] | None,
        stopped: StoppedBatchCharge | None = None,
    ) -> bool:
        """End a batch with no results to account, once, and the hold its creation claimed.

        A batch the provider stopped part way is charged as ``stopped`` says,
        in the same transaction. A charge that fails rolls the end back with
        it, so the next sweep tries the batch again.
        """
        due = stopped if stopped is not None and stopped.amount > 0 else None
        async with self._uow:
            if not await self._batches.end(batch_id):
                return False
            if release_hold is not None and (taken := await self._batches.take_hold(batch_id)) is not None:
                await release_hold(*taken)
            if due is not None:
                await due.charge.charge(
                    due.amount, tools=NO_TOOLS, description=due.description, key=batch_charge_key(batch_id)
                )
                await self._usage_logs.add_many([due.log])
                if due.user_id and not due.batch_exempt:
                    await self._fold_spend(due.user_id, due.amount)
        if due is not None:
            await due.writer.after_commit([due.log])
        return True

    async def due_for_settlement(self, *, created_before: datetime, limit: int, now: datetime) -> list[BatchRecord]:
        """The batches the settlement sweep asks about next, marked as tried at ``now`` in the same commit."""
        async with self._uow:
            records = await self._batches.unsettled(created_before=created_before, limit=limit)
            await self._batches.mark_attempted([record.id for record in records], at=now)
        return records
