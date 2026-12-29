import uuid
from collections.abc import Collection

from gateway.core.email_domains import blocklist_keys
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.identity import BlockedEmailRepository, IdentityRepositories


class EmailBlocklist:
    def __init__(self, uow: UnitOfWork, blocked_emails: BlockedEmailRepository) -> None:
        self._uow = uow
        self._blocked_emails = blocked_emails

    async def blocked_among(self, emails: Collection[str]) -> set[str]:
        """Inside a caller's Unit of Work block, no entry is added to the blocklist until that block
        commits.
        """
        keys = {email: blocklist_keys(email) for email in emails}
        wanted = {key for email_keys in keys.values() for key in email_keys}
        if not wanted:
            return set()
        async with self._uow:
            await self._blocked_emails.lock_shared()
            found = await self._blocked_emails.patterns_among(wanted)
        return {email for email, email_keys in keys.items() if found.intersection(email_keys)}

    async def hold(self) -> None:
        """Taken before a caller reads the addresses it checks, so no entry is added between that read
        and the caller's commit.
        """
        async with self._uow:
            await self._blocked_emails.lock_shared()


def _account_id_of(owner_id: str | None) -> uuid.UUID | None:
    """A member's key is owned by the string form of their identity's id; any other user id names no
    identity.
    """
    if not owner_id:
        return None
    try:
        return uuid.UUID(owner_id)
    except ValueError:
        return None


class KeyOwnerBlocklist:
    """Asked on every authenticated request, so it reads without the blocklist lock; a block
    committing meanwhile stops the next request.
    """

    def __init__(self, uow: UnitOfWork, repositories: IdentityRepositories) -> None:
        self._uow = uow
        self._users = repositories.users
        self._links = repositories.links
        self._blocked_emails = repositories.blocked_emails

    async def blocks(self, owner_id: str | None) -> bool:
        """An identity holds an address of its own or one a provider asserted; a match on either
        blocks it.
        """
        account_id = _account_id_of(owner_id)
        if account_id is None:
            return False
        async with self._uow:
            email = await self._users.email_of(account_id)
            asserted = await self._links.asserted_addresses_of(account_id)
            keys = {key for address in (email, *asserted) if address for key in blocklist_keys(address)}
            if not keys:
                return False
            return bool(await self._blocked_emails.patterns_among(keys))
