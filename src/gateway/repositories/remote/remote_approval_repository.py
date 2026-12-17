from datetime import datetime
from typing import Never

from sqlalchemy import select, update

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.remote import ApprovalDecision, ApprovalOutcome, RemoteApproval
from gateway.repositories.base_repository import BaseRepository


class RemoteApprovalRepository(BaseRepository[RemoteApproval, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, RemoteApproval)

    async def exists(self, session_id: str, approval_id: str) -> bool:
        found = await self.db.scalar(
            select(RemoteApproval.approval_id).where(
                RemoteApproval.session_id == session_id, RemoteApproval.approval_id == approval_id
            )
        )
        return found is not None

    async def add(
        self,
        *,
        session_id: str,
        approval_id: str,
        turn_id: str,
        tool: str,
        requested_at: datetime,
        expires_at: datetime,
    ) -> None:
        self.db.add(
            RemoteApproval(
                session_id=session_id,
                approval_id=approval_id,
                turn_id=turn_id,
                tool=tool,
                requested_at=requested_at,
                expires_at=expires_at,
            )
        )
        await self.db.flush()

    async def decide(
        self,
        session_id: str,
        approval_id: str,
        *,
        decision: ApprovalDecision,
        user_id: str,
        command_id: str,
        now: datetime,
    ) -> bool:
        """Takes the decision only if none was taken, the runner has not resolved the approval, and it
        has not expired, in one conditional update: of two decisions at once, one wins.
        """
        result = await self.db.execute(
            update(RemoteApproval)
            .where(
                RemoteApproval.session_id == session_id,
                RemoteApproval.approval_id == approval_id,
                RemoteApproval.decision.is_(None),
                RemoteApproval.outcome.is_(None),
                RemoteApproval.expires_at > now,
            )
            .values(decision=decision, decided_by=user_id, decided_at=now, command_id=command_id)
            .execution_options(synchronize_session=False)
        )
        return int(getattr(result, "rowcount", 0) or 0) == 1

    async def resolve(self, session_id: str, approval_id: str, outcome: ApprovalOutcome, *, now: datetime) -> None:
        await self.db.execute(
            update(RemoteApproval)
            .where(
                RemoteApproval.session_id == session_id,
                RemoteApproval.approval_id == approval_id,
                RemoteApproval.outcome.is_(None),
            )
            .values(outcome=outcome, resolved_at=now)
            .execution_options(synchronize_session=False)
        )

    async def expire_open(self, session_id: str, *, now: datetime) -> None:
        """Every approval of the session the runner has not resolved: none can be answered any more."""
        await self.db.execute(
            update(RemoteApproval)
            .where(RemoteApproval.session_id == session_id, RemoteApproval.outcome.is_(None))
            .values(outcome=ApprovalOutcome.EXPIRED, resolved_at=now)
            .execution_options(synchronize_session=False)
        )
