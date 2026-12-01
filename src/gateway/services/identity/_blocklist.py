"""Which addresses the deployment's email blocklist matches."""

import uuid
from collections.abc import Collection

from gateway.core.email_domains import blocklist_keys
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.identity import BlockedEmailRepository
from gateway.repositories.tenancy import UserRepository


class EmailBlocklist:
    """Answers which addresses the deployment's email blocklist matches."""

    def __init__(self, uow: UnitOfWork, blocked_emails: BlockedEmailRepository) -> None:
        self._uow = uow
        self._blocked_emails = blocked_emails

    async def blocked_among(self, emails: Collection[str]) -> set[str]:
        """Return the members of ``emails`` that the blocklist matches, spelled as they were given.

        When this is called inside a caller's Unit of Work block,
        no entry is added to the blocklist until that block commits.
        """
        keys = {email: blocklist_keys(email) for email in emails}
        wanted = {key for email_keys in keys.values() for key in email_keys}
        if not wanted:
            return set()
        async with self._uow:
            await self._blocked_emails.lock_shared()
            found = await self._blocked_emails.patterns_among(wanted)
        return {email for email, email_keys in keys.items() if found.intersection(email_keys)}


def _account_id_of(owner_id: str | None) -> uuid.UUID | None:
    """The sign-in identity an API key's ``user_id`` names, or None where it names none.

    A member's key is owned by the string form of their identity's id; a service user or one the API
    created is named by any other string, which no identity carries.
    """
    if not owner_id:
        return None
    try:
        return uuid.UUID(owner_id)
    except ValueError:
        return None


class KeyOwnerBlocklist:
    """Answers whether the email blocklist matches the account that owns an API key.

    Asked on every request a key authenticates, so it reads on whatever session its repositories
    hold, without a block or the blocklist lock: a block committing meanwhile stops the next request.
    """

    def __init__(self, users: UserRepository, blocked_emails: BlockedEmailRepository) -> None:
        self._users = users
        self._blocked_emails = blocked_emails

    async def blocks(self, owner_id: str | None) -> bool:
        """Whether the blocklist matches the address of the identity ``owner_id`` names.

        An owner that names no identity, or one with no address, is never matched.
        """
        account_id = _account_id_of(owner_id)
        if account_id is None:
            return False
        email = await self._users.email_of(account_id)
        if not email:
            return False
        return bool(await self._blocked_emails.patterns_among(blocklist_keys(email)))
