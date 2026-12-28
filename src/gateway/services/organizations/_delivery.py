from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from gateway.core.tokens import generate_token, hash_token
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger
from gateway.repositories.organizations import DueInvitation, OrganizationRepositories
from gateway.services.mail import Mailer
from gateway.services.organizations._accept_link import accept_link
from gateway.services.organizations._delivery_rule import DeliveryRule
from gateway.services.organizations._invitation_email import render_invitation_email
from gateway.services.organizations._invitation_facts import InvitationFacts, InvitationFactsReader
from gateway.services.organizations._poll import poll as background_poll

RETRY_WAITS = (timedelta(minutes=5), timedelta(minutes=10))
MAX_ATTEMPTS = len(RETRY_WAITS) + 1
# Must be longer than one send can take, or the worker claims the same invitation again before the
# first result is recorded.
CLAIM_HOLD = timedelta(minutes=10)
POLL_SECONDS = 30.0


class InvitationDelivery:
    def __init__(
        self,
        uow: UnitOfWork,
        repositories: OrganizationRepositories,
        *,
        rule: DeliveryRule,
        facts: InvitationFactsReader,
        mailer: Mailer,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._uow = uow
        self._invitations = repositories.invitations
        self._rule = rule
        self._facts = facts
        self._mailer = mailer
        self._clock = clock

    async def send_due(self) -> bool:
        """Each email carries a new accept link, so the link in an earlier email of the same
        invitation stops working.
        """
        if not self._mailer.can_deliver_links:
            return False
        now = self._clock()
        token = generate_token()
        token_hash = hash_token(token)
        async with self._uow:
            due = await self._invitations.claim_due_send(
                now=now, held_until=now + CLAIM_HOLD, max_attempts=MAX_ATTEMPTS, token_hash=token_hash
            )
        if due is None:
            return False
        if due.attempt > MAX_ATTEMPTS:
            # An invitation made due again without a reset of its attempts gets no email.
            return True

        async with self._uow:
            facts = await self._facts_to_send(due, now)
            if facts is None:
                await self._invitations.finish_send(due.id, token_hash=token_hash)
                return True

        message = render_invitation_email(
            facts,
            accept_link=accept_link(self._mailer, token),
            expires_at=due.expires_at,
            asset_root=self._mailer.asset_root,
        )
        delivery = await self._mailer.send(to=due.email, message=message)

        if due.attempt == MAX_ATTEMPTS:
            # The claim of the last attempt left no email due, so there is no result to record.
            if not delivery.delivered:
                logger.warning(
                    "Invitation email not delivered after %s attempts (invitation %s, organization %s)",
                    MAX_ATTEMPTS,
                    due.id,
                    due.organization_id,
                )
            return True
        async with self._uow:
            if delivery.delivered:
                await self._invitations.finish_send(due.id, token_hash=token_hash)
            else:
                await self._invitations.retry_send(
                    due.id, token_hash=token_hash, next_send_at=now + RETRY_WAITS[due.attempt - 1]
                )
        return True

    async def _facts_to_send(self, due: DueInvitation, now: datetime) -> InvitationFacts | None:
        if due.expires_at <= now or due.declined_at is not None:
            return None
        if not await self._rule.allows(due.email, due.organization_id, now=now):
            return None
        return await self._facts.read(due, now=now)

    @staticmethod
    async def poll(build: Callable[[UnitOfWork], "InvitationDelivery"], interval: float = POLL_SECONDS) -> None:
        await background_poll(lambda uow: build(uow).send_due(), interval=interval, name="Invitation email")
