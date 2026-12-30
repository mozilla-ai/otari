from collections.abc import Collection

from gateway.repositories.organizations import OrganizationRepositories
from gateway.repositories.users_repository import AccessLists, BudgetUse


class UserAccess:
    def __init__(self, repositories: OrganizationRepositories) -> None:
        self._users = repositories.users

    async def ensure_app_key_owner(self, user_id: str, alias: str) -> bool:
        return await self._users.ensure_app_key_owner(user_id, alias)

    async def lists(self, user_id: str) -> AccessLists | None:
        return await self._users.access_lists(user_id)

    async def live_lists(self) -> dict[str, AccessLists]:
        return await self._users.live_access_lists()

    async def usable_lists(self, user_ids: Collection[str]) -> dict[str, AccessLists]:
        """The lists of those of these users who may make requests."""
        return await self._users.usable_access_lists(user_ids)

    async def budget_use(self, user_id: str) -> BudgetUse | None:
        return await self._users.budget_use(user_id)

    async def aliases(self, user_ids: Collection[str]) -> dict[str, str | None]:
        return await self._users.aliases(user_ids)

    async def lock_with_end_users(self, user_id: str) -> list[str]:
        return await self._users.lock_with_end_users(user_id)

    async def add_tombstone(self) -> str:
        """The id is new and recorded nowhere else, so nothing links the kept rows to the users they
        came from.
        """
        return await self._users.add_tombstone()

    async def remove(self, user_ids: Collection[str]) -> None:
        await self._users.remove_all(user_ids)
