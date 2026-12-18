import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Never, cast

from sqlalchemy import ColumnElement, CursorResult, and_, case, delete, exists, func, literal, null, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.addresses import stored_address
from gateway.core.sql import dialect_name, insert_ignoring_duplicates
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.organizations import OrganizationInvitation, WorkspaceAssignment
from gateway.models.tenancy import MANAGEMENT_ROLES, OrganizationMemberRole
from gateway.repositories.base_repository import BaseRepository

# NOTE: Two writers that each hold a row the other wants fail fast instead of waiting.
_ADD_LOCK_TIMEOUT_MS = 2000


@dataclass(frozen=True, kw_only=True)
class DueInvitation:
    attempt: int
    declined_at: datetime | None
    email: str
    expires_at: datetime
    id: uuid.UUID
    invited_by_user_id: uuid.UUID | None
    organization_id: uuid.UUID
    role: OrganizationMemberRole
    workspace_assignments: Sequence[WorkspaceAssignment]


@dataclass(frozen=True, kw_only=True)
class InvitationFilter:
    """``workspace_id`` keeps the invitations whose invitee will be in that workspace once they join:
    those that offer it, and those that offer an organization role that is a member of every
    workspace. ``emails`` keeps those to one of these addresses, compared in their stored form.
    """

    emails: Collection[str] | None = None
    workspace_id: uuid.UUID | None = None


@dataclass(frozen=True, kw_only=True)
class NewInvitation:
    created_at: datetime
    email: str
    expires_at: datetime
    invited_by_user_id: uuid.UUID | None
    next_send_at: datetime | None
    organization_id: uuid.UUID
    role: OrganizationMemberRole
    token_hash: str
    workspace_assignments: Sequence[WorkspaceAssignment]


@dataclass(frozen=True, kw_only=True)
class SendRequest:
    expires_at: datetime
    invited_by_user_id: uuid.UUID | None
    next_send_at: datetime | None
    requested_at: datetime
    token_hash: str


@dataclass(frozen=True, kw_only=True)
class SendResult:
    invitation: OrganizationInvitation | None
    sent: bool


def _in_organization(invitation_id: uuid.UUID, organization_id: uuid.UUID) -> tuple[ColumnElement[bool], ...]:
    return (OrganizationInvitation.id == invitation_id, OrganizationInvitation.organization_id == organization_id)


class OrganizationInvitationRepository(BaseRepository[OrganizationInvitation, Never, Never]):
    """Every address is stored and matched in its normalized form."""

    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, OrganizationInvitation)

    async def add(self, new: NewInvitation) -> OrganizationInvitation | None:
        email = stored_address(new.email)
        if email is None:
            msg = "An invitation needs an email address that can be stored."
            raise ValueError(msg)
        invitation = OrganizationInvitation(
            created_at=new.created_at,
            email=email,
            expires_at=new.expires_at,
            invited_by_user_id=new.invited_by_user_id,
            last_send_requested_at=new.created_at,
            next_send_at=new.next_send_at,
            organization_id=new.organization_id,
            role=new.role,
            send_count=1,
            token_hash=new.token_hash,
            workspace_assignments=list(new.workspace_assignments),
        )
        rows = await insert_ignoring_duplicates(
            self.db,
            [invitation],
            conflict=[OrganizationInvitation.organization_id, OrganizationInvitation.email],
            returning=OrganizationInvitation,
            lock_timeout_ms=_ADD_LOCK_TIMEOUT_MS,
        )
        return rows[0] if rows else None

    async def add_many(self, news: Sequence[NewInvitation]) -> list[OrganizationInvitation]:
        """Rows are inserted in address order, so calls sharing addresses wait on each other and
        never deadlock.
        """
        if not news:
            return []
        validated: list[tuple[str, NewInvitation]] = []
        for new in news:
            email = stored_address(new.email)
            if email is None:
                msg = "An invitation needs an email address that can be stored."
                raise ValueError(msg)
            validated.append((email, new))
        validated.sort(key=lambda item: item[0])
        invitations = [
            OrganizationInvitation(
                created_at=new.created_at,
                email=email,
                expires_at=new.expires_at,
                invited_by_user_id=new.invited_by_user_id,
                last_send_requested_at=new.created_at,
                next_send_at=new.next_send_at,
                organization_id=new.organization_id,
                role=new.role,
                send_count=1,
                token_hash=new.token_hash,
                workspace_assignments=list(new.workspace_assignments),
            )
            for email, new in validated
        ]
        return await insert_ignoring_duplicates(
            self.db,
            invitations,
            conflict=[OrganizationInvitation.organization_id, OrganizationInvitation.email],
            returning=OrganizationInvitation,
        )

    async def claim_due_send(
        self, *, now: datetime, held_until: datetime, max_attempts: int, token_hash: str
    ) -> DueInvitation | None:
        if held_until <= now:
            msg = "A claimed invitation must be held until a time later than now."
            raise ValueError(msg)
        is_due: ColumnElement[bool] = OrganizationInvitation.next_send_at <= now
        attempt = OrganizationInvitation.delivery_attempts + 1
        due_longest = (
            select(OrganizationInvitation.id)
            .where(is_due)
            .order_by(OrganizationInvitation.next_send_at, OrganizationInvitation.id)
            .limit(1)
            .scalar_subquery()
        )
        result = await self.db.execute(
            update(OrganizationInvitation)
            # The due test repeats here: without it, a claim that waits for a concurrent claim takes
            # the same invitation.
            .where(OrganizationInvitation.id == due_longest, is_due)
            .values(
                delivery_attempts=attempt,
                next_send_at=case(
                    (attempt >= max_attempts, null()),
                    else_=literal(held_until, OrganizationInvitation.next_send_at.type),
                ),
                token_hash=token_hash,
            )
            .returning(OrganizationInvitation)
            .execution_options(populate_existing=True, synchronize_session=False)
        )
        row = result.scalar_one_or_none()
        if row is None:
            return None
        return DueInvitation(
            attempt=row.delivery_attempts,
            declined_at=row.declined_at,
            email=row.email,
            expires_at=row.expires_at,
            id=row.id,
            invited_by_user_id=row.invited_by_user_id,
            organization_id=row.organization_id,
            role=row.role,
            workspace_assignments=row.workspace_assignments,
        )

    async def delete_expired_before(self, cutoff: datetime, *, limit: int) -> int:
        """A caller must not look up one of these by id again on the same transaction; the lookup
        can still return it.
        """
        candidates = await self.db.execute(
            select(OrganizationInvitation.id)
            .where(OrganizationInvitation.expires_at < cutoff)
            .order_by(OrganizationInvitation.expires_at)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        invitation_ids = list(candidates.scalars().all())
        if not invitation_ids:
            return 0
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                delete(OrganizationInvitation)
                # Repeats the predicate: SQLite has no FOR UPDATE, so a row renewed since the select
                # must not be deleted.
                .where(OrganizationInvitation.id.in_(invitation_ids), OrganizationInvitation.expires_at < cutoff)
                .execution_options(synchronize_session=False)
            ),
        )
        return result.rowcount

    async def delete_in_organization(self, invitation_id: uuid.UUID, organization_id: uuid.UUID) -> bool:
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                delete(OrganizationInvitation)
                .where(*_in_organization(invitation_id, organization_id))
                .execution_options(synchronize_session="fetch")
            ),
        )
        return result.rowcount == 1

    async def delete_all_in_organizations(self, organization_ids: Collection[uuid.UUID]) -> None:
        if not organization_ids:
            return
        await self.db.execute(
            delete(OrganizationInvitation)
            .where(OrganizationInvitation.organization_id.in_(list(organization_ids)))
            .execution_options(synchronize_session=False)
        )

    async def delete_addressed_to(self, email: str) -> None:
        address = stored_address(email)
        if address is None:
            return
        await self.db.execute(
            delete(OrganizationInvitation)
            .where(OrganizationInvitation.email == address)
            .execution_options(synchronize_session=False)
        )

    async def delete_by_token_hash(self, token_hash: str) -> OrganizationInvitation | None:
        """The returned row belongs to no session, so a later lookup of the same invitation answers
        that it is gone.
        """
        result = await self.db.execute(
            delete(OrganizationInvitation)
            .where(
                OrganizationInvitation.token_hash == token_hash,
                OrganizationInvitation.declined_at.is_(None),
            )
            .returning(OrganizationInvitation)
            .execution_options(synchronize_session="fetch")
        )
        removed = result.scalar_one_or_none()
        if removed is not None:
            self.db.expunge(removed)
        return removed

    async def decline_by_token_hash(self, token_hash: str, *, at: datetime) -> datetime | None:
        """A decline that follows another keeps the first one's time, so two at once settle on one
        answer.
        """
        result = await self.db.execute(
            update(OrganizationInvitation)
            .where(OrganizationInvitation.token_hash == token_hash)
            .values(declined_at=func.coalesce(OrganizationInvitation.declined_at, at))
            .returning(OrganizationInvitation.declined_at)
            .execution_options(synchronize_session=False)
        )
        return result.scalar_one_or_none()

    async def delete_expired_in_organization(
        self, invitation_ids: Collection[uuid.UUID], organization_id: uuid.UUID, *, expired_by: datetime
    ) -> int:
        """A caller must not look up one of these by id again on the same transaction; the lookup
        can still return it.
        """
        if not invitation_ids:
            return 0
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                delete(OrganizationInvitation)
                .where(
                    OrganizationInvitation.id.in_(invitation_ids),
                    OrganizationInvitation.organization_id == organization_id,
                    OrganizationInvitation.expires_at <= expired_by,
                )
                .execution_options(synchronize_session=False)
            ),
        )
        return result.rowcount

    async def finish_send(self, invitation_id: uuid.UUID, *, token_hash: str) -> bool:
        return await self._set_next_send_at(invitation_id, token_hash=token_hash, next_send_at=None)

    async def get_by_organization_and_emails(
        self, organization_id: uuid.UUID, emails: Collection[str]
    ) -> list[OrganizationInvitation]:
        addresses = {address for email in emails if (address := stored_address(email)) is not None}
        if not addresses:
            return []
        result = await self.db.execute(
            select(OrganizationInvitation).where(
                OrganizationInvitation.organization_id == organization_id,
                OrganizationInvitation.email.in_(addresses),
            )
        )
        return list(result.scalars().all())

    async def get_by_token_hash(self, token_hash: str, *, lock: bool = False) -> OrganizationInvitation | None:
        """The lock applies on PostgreSQL only, because SQLite has no row locks."""
        statement = (
            select(OrganizationInvitation)
            .where(OrganizationInvitation.token_hash == token_hash)
            .execution_options(populate_existing=True)
        )
        if lock:
            statement = statement.with_for_update()
        result = await self.db.execute(statement)
        return result.scalar_one_or_none()

    async def get_in_organization(
        self, invitation_id: uuid.UUID, organization_id: uuid.UUID
    ) -> OrganizationInvitation | None:
        result = await self.db.execute(
            select(OrganizationInvitation).where(*_in_organization(invitation_id, organization_id))
        )
        return result.scalar_one_or_none()

    async def list_for_organization(
        self, organization_id: uuid.UUID, *, skip: int, limit: int, where: InvitationFilter | None = None
    ) -> tuple[list[OrganizationInvitation], int]:
        """Read through the ``(organization_id, email)`` index, so a filter costs what one organization
        holds and never what the table holds.
        """
        scope: ColumnElement[bool] = and_(
            OrganizationInvitation.organization_id == organization_id,
            *self._filtered(where or InvitationFilter()),
        )
        rows = await self.db.execute(
            select(OrganizationInvitation)
            .where(scope)
            .order_by(OrganizationInvitation.created_at, OrganizationInvitation.id)
            .offset(skip)
            .limit(limit)
        )
        total = await self.db.execute(select(func.count()).select_from(OrganizationInvitation).where(scope))
        return list(rows.scalars().all()), total.scalar_one()

    def _filtered(self, where: InvitationFilter) -> list[ColumnElement[bool]]:
        conditions: list[ColumnElement[bool]] = []
        if where.emails is not None:
            addresses = {address for email in where.emails if (address := stored_address(email)) is not None}
            conditions.append(OrganizationInvitation.email.in_(addresses))
        if where.workspace_id is not None:
            conditions.append(
                or_(
                    OrganizationInvitation.role.in_(MANAGEMENT_ROLES),
                    self._offers_workspace(where.workspace_id),
                )
            )
        return conditions

    def _offers_workspace(self, workspace_id: uuid.UUID) -> ColumnElement[bool]:
        """``workspace_assignments`` is plain JSON, which neither dialect indexes, so its elements are
        read row by row within the organization the caller already narrowed to.
        """
        if dialect_name(self.db) == "postgresql":
            elements = func.json_array_elements(OrganizationInvitation.workspace_assignments).table_valued("value")
            offered = func.json_extract_path_text(elements.c.value, "workspace_id")
        else:
            elements = func.json_each(OrganizationInvitation.workspace_assignments).table_valued("value")
            offered = func.json_extract(elements.c.value, "$.workspace_id")
        return exists(select(literal(1)).select_from(elements).where(offered == str(workspace_id)))

    async def lock_live_addressed_to(self, email: str, *, now: datetime) -> bool:
        """Lock one invitation to this address that can still be accepted, in any organization.

        Returns whether there is one. An accepted or canceled invitation has no row and a declined one
        is stamped, so holding the row until the caller's transaction ends makes either write wait
        behind what this answer admits.

        A row another writer already holds is passed over rather than waited for, so a caller holding
        the identity's own lock cannot wait here. An invite reader and an acceptance both take the
        invitation before the identity, and waiting in the other order deadlocks against them. Passing
        over the only live invitation answers False, which refuses rather than admits.

        NOTE: The lock applies on PostgreSQL only, because SQLite has no row locks.
        """
        address = stored_address(email)
        if address is None:
            return False
        result = await self.db.execute(
            select(OrganizationInvitation.id)
            .where(
                OrganizationInvitation.email == address,
                OrganizationInvitation.declined_at.is_(None),
                OrganizationInvitation.expires_at >= now,
            )
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        return result.first() is not None

    async def request_send(
        self,
        invitation_id: uuid.UUID,
        organization_id: uuid.UUID,
        request: SendRequest,
        *,
        expected_send_count: int,
    ) -> SendResult:
        """Renew the invitation on a fresh token, so it can be accepted again.

        Replaces the token hash, so a send already in flight records nothing. A decline is cleared,
        because it answered the token this one replaces.
        """
        result = await self.db.execute(
            update(OrganizationInvitation)
            .where(
                OrganizationInvitation.id == invitation_id,
                OrganizationInvitation.organization_id == organization_id,
                OrganizationInvitation.send_count == expected_send_count,
            )
            .values(
                declined_at=None,
                delivery_attempts=0,
                expires_at=request.expires_at,
                invited_by_user_id=request.invited_by_user_id,
                last_send_requested_at=request.requested_at,
                next_send_at=request.next_send_at,
                send_count=expected_send_count + 1,
                token_hash=request.token_hash,
            )
            .returning(OrganizationInvitation)
            .execution_options(populate_existing=True, synchronize_session=False)
        )
        row = result.scalar_one_or_none()
        if row is not None:
            return SendResult(invitation=row, sent=True)
        current = await self.db.execute(
            select(OrganizationInvitation)
            .where(
                OrganizationInvitation.id == invitation_id,
                OrganizationInvitation.organization_id == organization_id,
            )
            .execution_options(populate_existing=True)
        )
        return SendResult(invitation=current.scalar_one_or_none(), sent=False)

    async def retry_send(self, invitation_id: uuid.UUID, *, token_hash: str, next_send_at: datetime) -> bool:
        return await self._set_next_send_at(invitation_id, token_hash=token_hash, next_send_at=next_send_at)

    async def _set_next_send_at(
        self, invitation_id: uuid.UUID, *, token_hash: str, next_send_at: datetime | None
    ) -> bool:
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                update(OrganizationInvitation)
                .where(OrganizationInvitation.id == invitation_id, OrganizationInvitation.token_hash == token_hash)
                .values(next_send_at=next_send_at)
                .execution_options(synchronize_session="fetch")
            ),
        )
        return result.rowcount == 1
