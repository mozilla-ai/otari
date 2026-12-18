import uuid
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from gateway.core.addresses import stored_address
from gateway.core.email_domains import email_domain, is_public_email_domain
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.identity_exceptions import BlockedEmailError, InvalidEmailError
from gateway.exceptions.organizations_exceptions import (
    AddressAlreadyInvitedError,
    DuplicateInvitationAddressError,
    InvitationLimitCeiling,
    InvitationLimitError,
    InvitationNotFoundError,
    InvitationRequestTooLargeError,
    InvitationResendLimitError,
    InvitationResendTooSoonError,
    InvitationsNeedSsoError,
    MembershipUpdateError,
    NotAuthorizedError,
    OrganizationMemberAlreadyExistsError,
    WorkspaceNotFoundError,
)
from gateway.models.organizations import OrganizationInvitation, WorkspaceAssignment
from gateway.models.tenancy import (
    MANAGEMENT_ROLES,
    MAX_BULK_INVITATIONS,
    MAX_WORKSPACE_ASSIGNMENTS,
    OWNER_ROLE,
    OrganizationMemberRole,
    WorkspaceMemberRole,
)
from gateway.ports.rate_limit_store_port import RateLimitStorePort
from gateway.repositories.organizations import (
    InvitationFilter,
    NewInvitation,
    OrganizationRepositories,
    SendRequest,
)
from gateway.services.mail import Mailer
from gateway.services.organizations._blocked_addresses import BlockedAddresses
from gateway.services.organizations._claimed_domains import ClaimedDomain, proven_domains
from gateway.services.organizations._invitation_limits import Admission, InvitationLimits
from gateway.services.organizations._send_token import Mint, mint_send
from gateway.services.organizations._workspace_assignments import workspace_id_of
from gateway.types.invitation_entry import InvitationState, ResendRefusal

# NOTE: A page asked for more rows than this is answered, with this many.
MAX_INVITATION_PAGE_SIZE = 200


@dataclass(frozen=True, kw_only=True)
class ActingMember:
    """Callers must set ``organization_id`` to the organization the caller acts in."""

    organization_id: uuid.UUID
    user_id: uuid.UUID


@dataclass(frozen=True, kw_only=True)
class InvitationPolicy:
    """Canceling an invitation and inviting the address again resets ``send_count``, ``declined_at``
    and the resend budget.

    ``per_address_everywhere_per_day`` is absent where the deployment sets no bound spanning its
    organizations. Every other field must be positive.
    """

    expires_after: timedelta
    per_address_everywhere_per_day: int | None
    per_address_per_day: int
    per_day: int
    resend_limit: int
    resend_wait: timedelta

    def __post_init__(self) -> None:
        for name, duration in (("expires_after", self.expires_after), ("resend_wait", self.resend_wait)):
            if duration <= timedelta(0):
                msg = f"{name} must be positive"
                raise ValueError(msg)
        for name, count in (
            ("per_address_everywhere_per_day", self.per_address_everywhere_per_day),
            ("per_address_per_day", self.per_address_per_day),
            ("per_day", self.per_day),
            ("resend_limit", self.resend_limit),
        ):
            if count is not None and count < 1:
                msg = f"{name} must be positive"
                raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class OfferedWorkspace:
    role: WorkspaceMemberRole
    workspace_id: uuid.UUID


@dataclass(frozen=True, kw_only=True)
class InvitationOffer:
    role: OrganizationMemberRole
    workspaces: Sequence[OfferedWorkspace]


@dataclass(frozen=True, kw_only=True)
class ResendOffer:
    """Whether the admin who asked may resend an invitation, and what stops them where they may not.

    ``refusal`` is absent exactly where a resend is offered.

    NOTE: ``available_at`` accompanies ``TOO_SOON`` alone, because waiting ends no other refusal.
    """

    available_at: datetime | None
    refusal: ResendRefusal | None


@dataclass(frozen=True, kw_only=True)
class InvitationSender:
    email: str | None
    full_name: str | None
    user_id: uuid.UUID


@dataclass(frozen=True, kw_only=True)
class InvitationEntry:
    """``invited_by`` is whoever last sent it, and is absent once their account is gone."""

    created_at: datetime
    email: str
    expires_at: datetime
    id: uuid.UUID
    invited_by: InvitationSender | None
    resend: ResendOffer
    role: OrganizationMemberRole
    state: InvitationState
    workspaces: tuple[OfferedWorkspace, ...]


@dataclass(frozen=True, kw_only=True)
class IssuedInvitation:
    """``accept_link`` is present only when this deployment cannot email the invitee."""

    accept_link: str | None
    email: str
    invitation: InvitationEntry


@dataclass(frozen=True, kw_only=True)
class RefusedAddress:
    email: str
    refusal: TenancyError


@dataclass(frozen=True, kw_only=True)
class BulkInvitations:
    issued: list[IssuedInvitation]
    refused: list[RefusedAddress]


class OwnClaimedDomains(Protocol):
    """Deliberately narrow: it cannot ask which organization proved a domain, so a caller cannot
    answer that even by mistake.
    """

    async def for_organization(self, organization_id: uuid.UUID) -> list[ClaimedDomain]: ...


class WorkspaceManagers(Protocol):
    """Answers on the session the service's Unit of Work holds, so the answer and the read it admits
    share one transaction.
    """

    async def manages_workspace(self, *, user_id: uuid.UUID, workspace_id: uuid.UUID) -> bool: ...


@dataclass(frozen=True, kw_only=True)
class _Reader:
    """Who reads a list of invitations, and how much of each they may see.

    ``only_workspace`` is set for a reader who manages that workspace and not the organization: they
    see that workspace's placement alone, and no invitation offers them a resend.
    """

    role: OrganizationMemberRole | None
    only_workspace: uuid.UUID | None = None


@dataclass(frozen=True, kw_only=True)
class AddressNote:
    domain: str
    email: str


@dataclass
class _Candidate:
    """``replaces`` holds the id of an expired invitation for the same address, to delete before
    writing this one.
    """

    typed_email: str
    address: str | None = None
    admission: Admission | None = None
    mint: Mint | None = None
    replaces: uuid.UUID | None = None
    outcome: IssuedInvitation | TenancyError | None = None


def _still_open(candidates: Iterable[_Candidate]) -> list[tuple[str, _Candidate]]:
    """Each candidate still waiting on an answer, with the address it is for."""
    return [(c.address, c) for c in candidates if c.address is not None and c.outcome is None]


class Invitations:
    """A refusal must never name another organization or say whether an address holds an account
    anywhere.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: OrganizationRepositories,
        *,
        blocked: BlockedAddresses,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        domains: OwnClaimedDomains,
        mailer: Mailer,
        policy: InvitationPolicy,
        store: RateLimitStorePort,
        workspace_managers: WorkspaceManagers,
    ) -> None:
        self._uow = uow
        self._identities = repositories.identities
        self._invitations = repositories.invitations
        self._members = repositories.members
        self._organizations = repositories.organizations
        self._workspaces = repositories.workspaces
        self._blocked = blocked
        self._clock = clock
        self._domains = domains
        self._mailer = mailer
        self._policy = policy
        self._workspace_managers = workspace_managers
        self._limits = InvitationLimits(
            store,
            per_day=policy.per_day,
            per_address_per_day=policy.per_address_per_day,
            per_address_everywhere_per_day=policy.per_address_everywhere_per_day,
        )

    async def invite(self, by: ActingMember, email: str, offer: InvitationOffer) -> IssuedInvitation:
        """Callers must not call this from inside an already-open Unit of Work block."""
        result = await self.invite_many(by, [email], offer)
        if result.refused:
            raise result.refused[0].refusal
        return result.issued[0]

    async def invite_many(self, by: ActingMember, emails: Sequence[str], offer: InvitationOffer) -> BulkInvitations:
        """Callers must not call this from inside an already-open Unit of Work block."""
        if len(emails) > MAX_BULK_INVITATIONS:
            raise InvitationRequestTooLargeError.too_many_addresses(MAX_BULK_INVITATIONS)
        self._check_offer_shape(offer)

        candidates = [_Candidate(typed_email=email) for email in emails]
        seen: set[str] = set()
        for candidate in candidates:
            address = stored_address(candidate.typed_email)
            if address is None:
                candidate.outcome = InvalidEmailError(candidate.typed_email)
            elif address in seen:
                candidate.outcome = DuplicateInvitationAddressError(candidate.typed_email)
            else:
                seen.add(address)
                candidate.address = address

        now = self._clock()
        # Read-only and before any counting, so an address this organization's state already refuses
        # is never paid for.
        async with self._uow:
            role = await self._require_inviter(by, offer)
            await self._check_workspaces(by.organization_id, offer.workspaces)
            await self._refuse_blocked_addresses(candidates)
            await self._refuse_existing_members_and_invitations(candidates, by=by, now=now)

        async with AsyncExitStack() as stack:
            # No transaction is open across the store's round trips; a caller holding one open is
            # refused.
            await self._uow.release()
            for address, candidate in _still_open(candidates):
                admission = await self._limits.admit(
                    account_id=by.user_id, email=address, organization_id=by.organization_id
                )
                if isinstance(admission, InvitationLimitCeiling):
                    candidate.outcome = InvitationLimitError(admission)
                    continue
                candidate.admission = await stack.enter_async_context(admission)

            async with self._uow:
                # A role change takes ``organizations.lock`` ``FOR UPDATE``, which conflicts with
                # this call's ``FOR NO KEY UPDATE`` on the same row.
                await self._organizations.lock_settings(by.organization_id)
                await self._require_inviter(by, offer)
                await self._issue_admitted(candidates, by=by, offer=offer, now=now, role=role)

            # Counted only after the commit: a failure before it rolls every row back and must roll
            # every count back with it.
            for candidate in candidates:
                if isinstance(candidate.outcome, IssuedInvitation) and candidate.admission is not None:
                    candidate.admission.keep()

        return BulkInvitations(
            issued=[candidate.outcome for candidate in candidates if isinstance(candidate.outcome, IssuedInvitation)],
            refused=[
                RefusedAddress(email=candidate.typed_email, refusal=candidate.outcome)
                for candidate in candidates
                if isinstance(candidate.outcome, TenancyError)
            ],
        )

    async def page(
        self,
        by: ActingMember,
        *,
        skip: int,
        limit: int,
        workspace_id: uuid.UUID | None = None,
        emails: Sequence[str] | None = None,
    ) -> tuple[list[InvitationEntry], int]:
        """An organization owner or admin reads every invitation. A manager of ``workspace_id`` who
        does not manage the organization reads those to that workspace, and only that workspace's
        placement in each.

        Raises a bare ``ValueError`` for a negative ``skip``, so a caller must validate it or
        that error reaches a client unhandled.
        """
        if skip < 0:
            msg = "skip must not be negative"
            raise ValueError(msg)
        if emails is not None and len(emails) > MAX_BULK_INVITATIONS:
            raise InvitationRequestTooLargeError.too_many_addresses(MAX_BULK_INVITATIONS)
        limit = max(1, min(limit, MAX_INVITATION_PAGE_SIZE))
        now = self._clock()
        async with self._uow:
            reader = await self._require_reader(by, workspace_id)
            sso_enforced = await self._organizations.is_sso_enforced(by.organization_id)
            rows, total = await self._invitations.list_for_organization(
                by.organization_id,
                skip=skip,
                limit=limit,
                where=InvitationFilter(emails=emails, workspace_id=workspace_id),
            )
            senders = await self._senders(
                {row.invited_by_user_id for row in rows if row.invited_by_user_id is not None}
            )
        return [
            self._entry(
                row,
                now=now,
                reader=reader,
                sender=senders.get(row.invited_by_user_id) if row.invited_by_user_id is not None else None,
                sso_enforced=sso_enforced,
            )
            for row in rows
        ], total

    async def cancel(self, by: ActingMember, invitation_id: uuid.UUID) -> None:
        async with self._uow:
            role = await self._require_management(by)
            await self._require_invitation(by, invitation_id, role=role)
            if not await self._invitations.delete_in_organization(invitation_id, by.organization_id):
                raise InvitationNotFoundError(invitation_id)

    async def resend(self, by: ActingMember, invitation_id: uuid.UUID) -> IssuedInvitation:
        """Renew the invitation on a fresh link and send it.

        NOTE: A declined invitation is renewed like any other, so the new link reaches someone who
        already refused.
        """
        now = self._clock()
        async with AsyncExitStack() as stack:
            async with self._uow:
                role = await self._require_management(by)
                row = await self._require_invitation(by, invitation_id, role=role)
                if await self._organizations.is_sso_enforced(by.organization_id):
                    raise InvitationsNeedSsoError()
                if row.send_count > self._policy.resend_limit:
                    raise InvitationResendLimitError()
                available_at = row.last_send_requested_at + self._policy.resend_wait
                if now < available_at:
                    raise InvitationResendTooSoonError(available_at)
                address, send_count = row.email, row.send_count

            await self._uow.release()
            admission = await self._limits.admit(
                account_id=by.user_id, email=address, organization_id=by.organization_id
            )
            if isinstance(admission, InvitationLimitCeiling):
                raise InvitationLimitError(admission)
            await stack.enter_async_context(admission)

            async with self._uow:
                await self._organizations.lock_settings(by.organization_id)
                # Re-decided under the lock because a role change or SSO toggle can commit while the
                # admission waits.
                role = await self._require_management(by)
                # NOTE: The result is discarded.
                await self._require_invitation(by, invitation_id, role=role)
                if await self._organizations.is_sso_enforced(by.organization_id):
                    raise InvitationsNeedSsoError()

                mint = mint_send(self._mailer, now)
                request = SendRequest(
                    expires_at=now + self._policy.expires_after,
                    invited_by_user_id=by.user_id,
                    next_send_at=mint.next_send_at,
                    requested_at=now,
                    token_hash=mint.token_hash,
                )
                result = await self._invitations.request_send(
                    invitation_id, by.organization_id, request, expected_send_count=send_count
                )
                invitation = result.invitation
                if invitation is None:
                    raise InvitationNotFoundError(invitation_id)
                if not result.sent:
                    if invitation.send_count > self._policy.resend_limit:
                        raise InvitationResendLimitError()
                    raise InvitationResendTooSoonError(invitation.last_send_requested_at + self._policy.resend_wait)
                senders = await self._senders([by.user_id])

            # Kept only after the commit: a failure during it must give the count back.
            admission.keep()

        return IssuedInvitation(
            accept_link=mint.accept_link,
            email=invitation.email,
            invitation=self._entry(
                invitation,
                now=now,
                reader=_Reader(role=role),
                sender=senders.get(by.user_id),
                sso_enforced=False,
            ),
        )

    async def address_notes(self, by: ActingMember, emails: Sequence[str]) -> list[AddressNote]:
        if len(emails) > MAX_BULK_INVITATIONS:
            raise InvitationRequestTooLargeError.too_many_addresses(MAX_BULK_INVITATIONS)
        now = self._clock()
        async with self._uow:
            await self._require_management(by)
            claims = await self._domains.for_organization(by.organization_id)
        proven = proven_domains(claims, now=now)

        notes: list[AddressNote] = []
        for email in emails:
            address = stored_address(email)
            if address is None:
                continue
            domain = email_domain(address)
            if domain is None or domain in proven or is_public_email_domain(domain):
                continue
            notes.append(AddressNote(domain=domain, email=email))
        return notes

    async def _refuse_blocked_addresses(self, candidates: list[_Candidate]) -> None:
        """Refuse each candidate whose address the deployment's operator has blocked.

        Asked when the invitation is written as well as when it is opened, so an admin is told at
        once rather than left with a pending invitation nobody can accept.
        """
        open_candidates = _still_open(candidates)
        if not open_candidates:
            return
        blocked = await self._blocked.blocked_among({address for address, _ in open_candidates})
        for address, candidate in open_candidates:
            if address in blocked:
                candidate.outcome = BlockedEmailError(candidate.typed_email)

    async def _refuse_existing_members_and_invitations(
        self, candidates: list[_Candidate], *, by: ActingMember, now: datetime
    ) -> None:
        # NOTE: Leaves ``replaces`` set where the organization holds an expired invitation for the
        # address, so the write below deletes that row before writing a fresh one.
        open_candidates = _still_open(candidates)
        if not open_candidates:
            return
        active = await self._members.active_member_addresses(
            by.organization_id, [address for address, _ in open_candidates]
        )
        for address, candidate in open_candidates:
            if address in active:
                candidate.outcome = OrganizationMemberAlreadyExistsError(candidate.typed_email)

        still_open = _still_open(candidate for _, candidate in open_candidates)
        existing = await self._invitations.get_by_organization_and_emails(
            by.organization_id, [address for address, _ in still_open]
        )
        existing_by_address = {row.email: row for row in existing}
        for address, candidate in still_open:
            row = existing_by_address.get(address)
            if row is None:
                continue
            if row.expires_at > now:
                candidate.outcome = AddressAlreadyInvitedError(candidate.typed_email)
            else:
                candidate.replaces = row.id

    async def _issue_admitted(
        self,
        candidates: list[_Candidate],
        *,
        by: ActingMember,
        offer: InvitationOffer,
        now: datetime,
        role: OrganizationMemberRole,
    ) -> None:
        to_write = _still_open(candidates)
        if not to_write:
            return
        replaced_ids = [candidate.replaces for _, candidate in to_write if candidate.replaces is not None]
        if replaced_ids:
            # The result is unchecked: a renewed row makes the insert conflict, and a row already
            # gone simply gets its new invitation.
            await self._invitations.delete_expired_in_organization(replaced_ids, by.organization_id, expired_by=now)

        news: list[NewInvitation] = []
        for address, candidate in to_write:
            mint = mint_send(self._mailer, now)
            candidate.mint = mint
            news.append(
                NewInvitation(
                    created_at=now,
                    email=address,
                    expires_at=now + self._policy.expires_after,
                    invited_by_user_id=by.user_id,
                    next_send_at=mint.next_send_at,
                    organization_id=by.organization_id,
                    role=offer.role,
                    token_hash=mint.token_hash,
                    workspace_assignments=[
                        WorkspaceAssignment(workspace_id=str(workspace.workspace_id), role=workspace.role)
                        for workspace in offer.workspaces
                    ],
                )
            )
        rows = await self._invitations.add_many(news)
        sender = (await self._senders([by.user_id])).get(by.user_id)
        issued_by_address = {row.email: row for row in rows}
        for address, candidate in to_write:
            row = issued_by_address.get(address)
            if row is None or candidate.mint is None:
                candidate.outcome = AddressAlreadyInvitedError(candidate.typed_email)
                continue
            candidate.outcome = IssuedInvitation(
                accept_link=candidate.mint.accept_link,
                email=candidate.typed_email,
                invitation=self._entry(row, now=now, reader=_Reader(role=role), sender=sender, sso_enforced=False),
            )

    async def _require_management(self, by: ActingMember) -> OrganizationMemberRole:
        role = await self._members.active_role(by.organization_id, by.user_id)
        if role is None or role not in MANAGEMENT_ROLES:
            raise NotAuthorizedError()
        return role

    async def _senders(self, user_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, InvitationSender]:
        """An account since deleted is absent."""
        return {
            user.id: InvitationSender(email=user.email, full_name=user.full_name, user_id=user.id)
            for user in await self._identities.get_by_ids(user_ids)
        }

    async def _require_reader(self, by: ActingMember, workspace_id: uuid.UUID | None) -> _Reader:
        role = await self._members.active_role(by.organization_id, by.user_id)
        if role is None:
            raise NotAuthorizedError()
        if workspace_id is not None and not await self._workspaces.get_by_organization_and_ids(
            by.organization_id, [workspace_id]
        ):
            raise WorkspaceNotFoundError(workspace_id)
        if role in MANAGEMENT_ROLES:
            return _Reader(role=role)
        if workspace_id is not None and await self._workspace_managers.manages_workspace(
            user_id=by.user_id, workspace_id=workspace_id
        ):
            return _Reader(role=None, only_workspace=workspace_id)
        raise NotAuthorizedError()

    async def _require_inviter(self, by: ActingMember, offer: InvitationOffer) -> OrganizationMemberRole:
        role = await self._require_management(by)
        if offer.role == OWNER_ROLE and role != OWNER_ROLE:
            raise MembershipUpdateError("Only organization owners can grant the owner role")
        if await self._organizations.is_sso_enforced(by.organization_id):
            raise InvitationsNeedSsoError()
        return role

    async def _require_invitation(
        self, by: ActingMember, invitation_id: uuid.UUID, *, role: OrganizationMemberRole
    ) -> OrganizationInvitation:
        """Only an owner may act on an invitation that offers the owner role."""
        row = await self._invitations.get_in_organization(invitation_id, by.organization_id)
        if row is None:
            raise InvitationNotFoundError(invitation_id)
        if row.role == OWNER_ROLE and role != OWNER_ROLE:
            msg = "Only organization owners can cancel or resend an invitation for the owner role"
            raise MembershipUpdateError(msg)
        return row

    def _check_offer_shape(self, offer: InvitationOffer) -> None:
        if len(offer.workspaces) > MAX_WORKSPACE_ASSIGNMENTS:
            raise InvitationRequestTooLargeError.too_many_workspaces(MAX_WORKSPACE_ASSIGNMENTS)
        seen: set[uuid.UUID] = set()
        for workspace in offer.workspaces:
            if workspace.workspace_id in seen:
                raise InvitationRequestTooLargeError.duplicate_workspace(workspace.workspace_id)
            seen.add(workspace.workspace_id)

    async def _check_workspaces(self, organization_id: uuid.UUID, workspaces: Sequence[OfferedWorkspace]) -> None:
        if not workspaces:
            return
        rows = await self._workspaces.get_by_organization_and_ids(
            organization_id, [workspace.workspace_id for workspace in workspaces]
        )
        found = {row.id for row in rows}
        for workspace in workspaces:
            if workspace.workspace_id not in found:
                raise WorkspaceNotFoundError(workspace.workspace_id)

    def _resend_offer(
        self,
        row: OrganizationInvitation,
        *,
        now: datetime,
        reader: _Reader,
        sso_enforced: bool,
    ) -> ResendOffer:
        """What a resend of ``row`` would answer ``reader``, from the state read here.

        The refusals are read in the order ``resend`` itself raises them, so the one reported is
        the one that caller would meet.
        """
        if reader.role not in MANAGEMENT_ROLES:
            return ResendOffer(available_at=None, refusal=ResendRefusal.ORGANIZATION_ADMINS_ONLY)
        if row.role == OWNER_ROLE and reader.role != OWNER_ROLE:
            return ResendOffer(available_at=None, refusal=ResendRefusal.OWNER_ROLE)
        if sso_enforced:
            return ResendOffer(available_at=None, refusal=ResendRefusal.SSO_ENFORCED)
        if row.send_count > self._policy.resend_limit:
            return ResendOffer(available_at=None, refusal=ResendRefusal.LIMIT_SPENT)
        available_at = row.last_send_requested_at + self._policy.resend_wait
        if now < available_at:
            return ResendOffer(available_at=available_at, refusal=ResendRefusal.TOO_SOON)
        return ResendOffer(available_at=None, refusal=None)

    def _entry(
        self,
        row: OrganizationInvitation,
        *,
        now: datetime,
        reader: _Reader,
        sender: InvitationSender | None,
        sso_enforced: bool,
    ) -> InvitationEntry:
        # ``state`` ignores ``declined_at`` on purpose: a decline is recorded quietly, so a declined
        # invitation reads like one nobody answered.
        state = InvitationState.EXPIRED if row.expires_at <= now else InvitationState.PENDING
        resend = self._resend_offer(row, now=now, reader=reader, sso_enforced=sso_enforced)
        workspaces = tuple(
            OfferedWorkspace(role=assignment["role"], workspace_id=workspace_id)
            for assignment in row.workspace_assignments
            if (workspace_id := workspace_id_of(assignment)) is not None
            and reader.only_workspace in (None, workspace_id)
        )
        return InvitationEntry(
            created_at=row.created_at,
            email=row.email,
            expires_at=row.expires_at,
            id=row.id,
            invited_by=sender,
            resend=resend,
            role=row.role,
            state=state,
            workspaces=workspaces,
        )
