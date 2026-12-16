"""Which addresses the deployment's email blocklist matches."""

import uuid
from collections.abc import Collection

from gateway.core.email_domains import blocklist_keys
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.identity import BlockedEmailRepository, IdentityRepositories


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

    Asked on every request a key authenticates, so it reads without the blocklist lock: a block
    committing meanwhile stops the next request.
    """

    def __init__(self, uow: UnitOfWork, repositories: IdentityRepositories) -> None:
        self._uow = uow
        self._users = repositories.users
        self._links = repositories.links
        self._blocked_emails = repositories.blocked_emails

    async def blocks(self, owner_id: str | None) -> bool:
        """Whether the blocklist matches an address of the identity ``owner_id`` names.

        An identity holds an address of its own or was reached through a provider that asserted one, as
        an account an organization's own connection admits is; a match on either blocks it.
        An owner that names no identity, or one with no address either way, is never matched.
        """
        account_id = _account_id_of(owner_id)
        if account_id is None:
            return False
        async with self._uow:
            # One read for the account's own address and one for its provider identities' asserted addresses.
            email = await self._users.email_of(account_id)
            asserted = await self._links.asserted_addresses_of(account_id)
            keys = {key for address in (email, *asserted) if address for key in blocklist_keys(address)}
            if not keys:
                return False
            return bool(await self._blocked_emails.patterns_among(keys))
