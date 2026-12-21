"""Current email addresses for accounts named by another domain's records."""

import uuid
from collections.abc import Collection, Sequence

from gateway.models.tenancy import User
from gateway.repositories.identity import IdentityRepositories


class IdentityPeople:
    """Reads accounts in the caller's open Unit of Work block."""

    def __init__(self, repositories: IdentityRepositories) -> None:
        self._users = repositories.users

    async def get_by_ids(self, user_ids: Collection[uuid.UUID]) -> Sequence[User]:
        return await self._users.get_by_ids(user_ids)
