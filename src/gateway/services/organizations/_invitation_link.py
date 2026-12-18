from collections.abc import Callable
from datetime import UTC, datetime

from gateway.core.addresses import same_address
from gateway.core.tokens import hash_token, is_shared_token
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.organizations import OrganizationInvitation
from gateway.ports.signup_invite_port import SignupInvitePort
from gateway.repositories.organizations import OrganizationRepositories
from gateway.services.mail import Mailer
from gateway.services.organizations._blocked_addresses import BlockedAddresses
from gateway.services.organizations._delivery_rule import DeliveryRule


class InvitationLink(SignupInvitePort):
    def __init__(
        self,
        uow: UnitOfWork,
        repositories: OrganizationRepositories,
        *,
        blocked: BlockedAddresses,
        delivery: DeliveryRule,
        mailer: Mailer,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._uow = uow
        self._invitations = repositories.invitations
        self._organizations = repositories.organizations
        self._blocked = blocked
        self._delivery = delivery
        self._mailer = mailer
        self._clock = clock

    async def open(self, token: str, *, lock: bool = False) -> OrganizationInvitation | None:
        """``lock`` holds the invitation until the caller's transaction ends, so a cancellation or
        decline waits.
        """
        invitation = await self._invitations.get_by_token_hash(hash_token(token), lock=lock)
        # The clock is read after the lookup, which waits when another transaction holds the row.
        now = self._clock()
        if invitation is None or now >= invitation.expires_at or invitation.declined_at is not None:
            return None
        if await self._refuses_the_address(invitation, hand_carried=is_shared_token(token), now=now):
            return None
        return invitation

    async def allows_an_account(self, token: str, *, claimed_address: str) -> bool:
        """A link carried by hand was sent to no mailbox, so it allows no account."""
        if is_shared_token(token):
            return False
        async with self._uow:
            invitation = await self.open(token)
            if invitation is None or not same_address(invitation.email, claimed_address):
                return False
            # The lock comes before the read, because turning the requirement on takes the same
            # lock.
            await self._organizations.lock_settings(invitation.organization_id)
            settings = await self._organizations.sso_settings(invitation.organization_id)
            # The organization lock comes first because every writer of these rows takes them in
            # that order.
            if await self.open(token, lock=True) is None:
                return False
        # The account does not exist yet, so it holds no link to the connection and claims no
        # exemption.
        return settings is None or not settings.required

    async def _refuses_the_address(
        self, invitation: OrganizationInvitation, *, hand_carried: bool, now: datetime
    ) -> bool:
        """A link is minted as hand-carried only where nobody could deliver it, so the kind carries
        that fact however the deployment is configured later.
        """
        if hand_carried:
            return not await self._delivery.allows(invitation.email, invitation.organization_id, now=now)
        return bool(await self._blocked.blocked_among([invitation.email]))
