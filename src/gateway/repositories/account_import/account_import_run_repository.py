"""Data access for account import runs. Flushes, never commits."""

import uuid
from datetime import datetime, timedelta
from typing import Any, Never

from sqlalchemy import delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.account_import import RUN_APPLYING, RUN_FAILED, RUN_PLANNED, AccountImportRun, RunStatus
from gateway.repositories.base_repository import BaseRepository

# A run in one of these may be applied, and is deleted once it expires or newer plans crowd it out.
_OPEN = (RUN_PLANNED, RUN_FAILED)
# How long past its expiry an applying run is left, longer than any apply runs: one still applying then never ends.
_STUCK_AFTER = timedelta(hours=1)


class AccountImportRunRepository(BaseRepository[AccountImportRun, Never, Never]):
    """Repository for ``account_import_runs`` rows."""

    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, AccountImportRun)

    async def add_plan(
        self,
        *,
        run_id: uuid.UUID,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID,
        source: str,
        token_sha256: str,
        plan: dict[str, Any],
        created_by: uuid.UUID | None,
        created_at: datetime,
        expires_at: datetime,
    ) -> None:
        """Stage a planned run."""
        self.db.add(
            AccountImportRun(
                id=run_id,
                organization_id=organization_id,
                workspace_id=workspace_id,
                source=source,
                token_sha256=token_sha256,
                plan=plan,
                status=RUN_PLANNED,
                created_by=created_by,
                created_at=created_at,
                expires_at=expires_at,
            )
        )
        await self.db.flush()

    async def get_for_org(self, run_id: uuid.UUID, organization_id: uuid.UUID) -> AccountImportRun | None:
        """The run with this id in this organization, or None."""
        result = await self.db.execute(
            select(AccountImportRun).where(
                AccountImportRun.id == run_id, AccountImportRun.organization_id == organization_id
            )
        )
        return result.scalar_one_or_none()

    async def claim_for_apply(self, run_id: uuid.UUID, organization_id: uuid.UUID, now: datetime) -> bool:
        """Move a planned or failed, unexpired run to applying; False when another apply claimed it or it is gone.

        One conditional update, so of two concurrent applies exactly one sees a row change.
        """
        result = await self.db.execute(
            update(AccountImportRun)
            .where(
                AccountImportRun.id == run_id,
                AccountImportRun.organization_id == organization_id,
                AccountImportRun.status.in_(_OPEN),
                AccountImportRun.expires_at > now,
            )
            .values(status=RUN_APPLYING)
        )
        return bool(getattr(result, "rowcount", 0))

    async def finish(self, run_id: uuid.UUID, organization_id: uuid.UUID, status: RunStatus, now: datetime) -> None:
        """Record how an applying run ended, and drop its plan, which nothing applies again."""
        await self.db.execute(
            update(AccountImportRun)
            .where(
                AccountImportRun.id == run_id,
                AccountImportRun.organization_id == organization_id,
                AccountImportRun.status == RUN_APPLYING,
            )
            .values(status=status, applied_at=now, plan=None)
        )

    async def release(self, run_id: uuid.UUID, organization_id: uuid.UUID) -> None:
        """Mark an applying run failed, so its plan may be applied again until it expires."""
        await self.db.execute(
            update(AccountImportRun)
            .where(
                AccountImportRun.id == run_id,
                AccountImportRun.organization_id == organization_id,
                AccountImportRun.status == RUN_APPLYING,
            )
            .values(status=RUN_FAILED)
        )

    async def delete_stale_plans(self, now: datetime, organization_id: uuid.UUID, *, keep: int) -> None:
        """Delete every organization's expired open plans, and this organization's open ones past its newest ``keep``.

        Also every run an apply claimed and never finished, once it is long past its expiry. What an import
        created is kept: its ledger rows outlive the run.
        """
        newest = (
            select(AccountImportRun.id)
            .where(AccountImportRun.organization_id == organization_id, AccountImportRun.status.in_(_OPEN))
            .order_by(AccountImportRun.created_at.desc(), AccountImportRun.id.desc())
            .limit(keep)
        )
        await self.db.execute(
            delete(AccountImportRun).where(
                or_(
                    AccountImportRun.status.in_(_OPEN)
                    & or_(
                        AccountImportRun.expires_at <= now,
                        (AccountImportRun.organization_id == organization_id) & AccountImportRun.id.not_in(newest),
                    ),
                    (AccountImportRun.status == RUN_APPLYING) & (AccountImportRun.expires_at <= now - _STUCK_AFTER),
                )
            )
        )
