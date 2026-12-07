"""Account completed batch results as one transactional business step."""

from collections.abc import Awaitable, Callable
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.inference import BatchRecord
from gateway.models.usage import UsageLog
from gateway.ports.billing_port import NO_TOOLS
from gateway.services.inference._deployment_funding import DeploymentCharge


class _BatchUsageWriter(Protocol):
    async def put(self, log: UsageLog) -> bool: ...

    async def after_commit(self, logs: list[UsageLog]) -> None: ...


class _BatchClaim(Protocol):
    async def claim_accounting(self, batch_id: str) -> bool: ...

    async def take_hold(self, batch_id: str) -> Decimal | None: ...

    async def end(self, batch_id: str) -> bool: ...

    async def unsettled(self, *, created_before: datetime, limit: int) -> list[BatchRecord]: ...

    async def mark_attempted(self, batch_ids: list[str], *, at: datetime) -> None: ...


class _UsageLogRepository(Protocol):
    async def add_many(self, rows: list[UsageLog]) -> None: ...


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
        release_hold: Callable[[Decimal], Awaitable[None]] | None = None,
    ) -> bool:
        """Account a batch once, keeping claim, rows and settlement in one UoW block.

        ``release_hold`` ends the hold the batch's creation claimed, before its charge.
        """
        if not recorded:
            for log in logs:
                await writer.put(log)
            return bool(logs)

        async with self._uow:
            if not await self._batches.claim_accounting(batch_id):
                return False
            if release_hold is not None and (held := await self._batches.take_hold(batch_id)) is not None:
                await release_hold(held)
            await self._usage_logs.add_many(logs)
            if charge is not None:
                await charge.settle(
                    cost,
                    tools=NO_TOOLS,
                    model=model,
                    description=description,
                    expects_cost=bool(total_tokens),
                    savepoint=self._uow.savepoint,
                )
            if cost and user_id and not batch_exempt:
                await self._fold_spend(user_id, cost)

        await writer.after_commit(logs)
        return True

    async def end(
        self,
        batch_id: str,
        *,
        release_hold: Callable[[Decimal], Awaitable[None]] | None,
        charge: DeploymentCharge | None = None,
        amount: Decimal | None = None,
        description: str = "",
    ) -> bool:
        """End a batch with no results to account, once, and the hold its creation claimed.

        A batch the provider stopped part way (cancelled or expired) still
        billed the lines it finished, which no results report; ``amount`` is
        what they come to, charged through ``charge``. A charge that fails
        rolls the end back with it, so the next sweep tries the batch again.
        """
        async with self._uow:
            if not await self._batches.end(batch_id):
                return False
            if release_hold is not None and (held := await self._batches.take_hold(batch_id)) is not None:
                await release_hold(held)
            if charge is not None and amount is not None and amount > 0:
                await charge.charge(amount, tools=NO_TOOLS, description=description)
        return True

    async def due_for_settlement(self, *, created_before: datetime, limit: int, now: datetime) -> list[BatchRecord]:
        """The batches the settlement sweep asks about next, marked as tried at ``now`` in the same commit."""
        async with self._uow:
            records = await self._batches.unsettled(created_before=created_before, limit=limit)
            await self._batches.mark_attempted([record.id for record in records], at=now)
        return records
