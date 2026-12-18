import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from gateway.exceptions.budget_exceptions import (
    EndUserBudgetNotAllowedError,
    EndUserBudgetNotFoundError,
    EndUserDefaultNotListedError,
    EndUserIdInvalidError,
    EndUserLimitReachedError,
    EndUserNotFoundError,
    EndUserOwnerUnavailableError,
    EndUserPathInvalidError,
    NotAServiceKeyError,
)
from gateway.models.api_keys import APIKey
from gateway.models.budgets import Budget
from gateway.models.users import User
from gateway.repositories.budgets import BudgetRepositories
from gateway.schemas.budgets import EndUserBudgetPublic, EndUserPublic, KeyEndUsersPublic
from gateway.services.budgets._periods import budget_window

MAX_EXTERNAL_ID_LENGTH = 256

# Generated ids carry a prefix that does not parse as a UUID, so an end user is
# never mistaken for a tenancy member's attribution row (see
# ``_scoped_enforcement.identity_uuid``).
END_USER_ID_PREFIX = "eu_"


@dataclass(frozen=True)
class ResolvedEndUser:
    user_id: str
    budget_id: str | None


class _EndUsers:
    def __init__(self, repositories: BudgetRepositories) -> None:
        self._repositories = repositories

    async def require_assignable_budgets(self, budget_ids: list[str], organization_id: uuid.UUID | None) -> None:
        for budget_id in budget_ids:
            budget = await self._repositories.budgets.get(budget_id)
            if budget is None or budget.organization_id != organization_id:
                raise EndUserBudgetNotFoundError(budget_id)

    async def resolve(self, api_key: APIKey, external_id: str, requested_budget_id: str | None) -> ResolvedEndUser:
        _check_external_id(external_id)
        requested = await self._listed_budget(api_key, requested_budget_id) if requested_budget_id else None
        owner_user_id = await self._available_owner(api_key)
        existing = await self._repositories.end_users.find(owner_user_id, external_id)
        if existing is None or existing.deleted_at is not None:
            existing = await self._admitted(api_key, owner_user_id, external_id, existing)
        if existing is not None:
            existing.deleted_at = None
            return ResolvedEndUser(existing.user_id, existing.budget_id)

        budget = requested
        if budget is None and api_key.end_user_budget_id:
            budget = await self._repositories.budgets.get(api_key.end_user_budget_id)
        user = _new_end_user(owner_user_id, external_id, budget)
        if await self._repositories.end_users.add(user):
            return ResolvedEndUser(user.user_id, user.budget_id)
        winner = await self._lost_insert(owner_user_id, external_id)
        return ResolvedEndUser(winner.user_id, winner.budget_id)

    async def get(self, api_key: APIKey, external_id: str) -> EndUserPublic:
        return EndUserPublic.from_model(await self._existing(api_key, external_id))

    async def has(self, api_key: APIKey, user_id: str) -> bool:
        _require_service_key(api_key)
        return await self._repositories.end_users.owns(str(api_key.user_id), user_id)

    async def put(self, api_key: APIKey, external_id: str, budget_id: str) -> tuple[EndUserPublic, bool]:
        """An end user already on the budget keeps its period, so repeating the call changes
        nothing.
        """
        _require_service_key(api_key)
        _check_external_id(external_id)
        budget = await self._listed_budget(api_key, budget_id)
        owner_user_id = await self._available_owner(api_key)
        user = await self._repositories.end_users.find(owner_user_id, external_id)
        if user is None or user.deleted_at is not None:
            user = await self._admitted(api_key, owner_user_id, external_id, user)
        elif user.budget_id != budget.budget_id:
            await self._admit_move(api_key, owner_user_id, user)
        if user is None:
            user = _new_end_user(owner_user_id, external_id, budget)
            if await self._repositories.end_users.add(user):
                return EndUserPublic.from_model(user), True
            user = await self._lost_insert(owner_user_id, external_id)
        user.deleted_at = None
        if user.budget_id != budget.budget_id:
            _put_on_budget(user, budget)
        return EndUserPublic.from_model(user), False

    async def update(
        self, api_key: APIKey, external_id: str, *, blocked: bool | None, budget_id: str | None
    ) -> EndUserPublic:
        user = await self._existing(api_key, external_id)
        if budget_id is not None:
            budget = await self._listed_budget(api_key, budget_id)
            if user.budget_id != budget.budget_id:
                await self._admit_move(api_key, str(api_key.user_id), user)
                _put_on_budget(user, budget)
        if blocked is not None:
            user.blocked = blocked
        return EndUserPublic.from_model(user)

    async def page(
        self,
        api_key: APIKey,
        *,
        external_id: str | None,
        budget_id: str | None,
        blocked: bool | None,
        skip: int,
        limit: int,
        created_before: datetime | None = None,
    ) -> list[EndUserPublic]:
        _require_service_key(api_key)
        users = await self._repositories.end_users.page(
            str(api_key.user_id),
            external_id=external_id,
            budget_id=budget_id,
            blocked=blocked,
            skip=skip,
            limit=limit,
            created_before=created_before,
        )
        return [EndUserPublic.from_model(user) for user in users]

    async def count(
        self, api_key: APIKey, *, external_id: str | None, budget_id: str | None, blocked: bool | None
    ) -> int:
        _require_service_key(api_key)
        return await self._repositories.end_users.count_matching(
            str(api_key.user_id), external_id=external_id, budget_id=budget_id, blocked=blocked
        )

    async def seats(self, api_key: APIKey) -> KeyEndUsersPublic:
        _require_service_key(api_key)
        counted, unbudgeted = _counted(api_key)
        live = await self._repositories.end_users.count_live_on_budgets(
            str(api_key.user_id), counted, with_unbudgeted=unbudgeted
        )
        return KeyEndUsersPublic(count=live, max_end_users=api_key.max_end_users)

    async def budgets(self, api_key: APIKey) -> list[EndUserBudgetPublic]:
        _require_service_key(api_key)
        budget_ids = api_key.assignable_end_user_budgets()
        counts = await self._repositories.end_users.count_by_budget(str(api_key.user_id), budget_ids)
        found = await self._repositories.budgets.get_many(budget_ids)
        return [
            EndUserBudgetPublic.from_model(
                budget_id,
                found.get(budget_id),
                is_default=budget_id == api_key.end_user_budget_id,
                end_user_count=counts.get(budget_id, (0, 0))[0],
                blocked_end_user_count=counts.get(budget_id, (0, 0))[1],
            )
            for budget_id in budget_ids
        ]

    async def require_owner(self, api_key: APIKey) -> None:
        _require_service_key(api_key)
        await self._available_owner(api_key)

    async def _admitted(self, api_key: APIKey, owner_user_id: str, external_id: str, found: User | None) -> User | None:
        if api_key.max_end_users is None:
            return found
        await self._repositories.end_users.lock_owner(owner_user_id)
        found = await self._repositories.end_users.find(owner_user_id, external_id)
        if found is not None and found.deleted_at is None:
            return found
        await self._refuse_when_full(api_key, owner_user_id, api_key.max_end_users)
        return found

    async def _admit_move(self, api_key: APIKey, owner_user_id: str, user: User) -> None:
        counted, unbudgeted = _counted(api_key)
        if api_key.max_end_users is None or counted is None or user.budget_id in counted:
            return
        if user.budget_id is None and unbudgeted:
            return
        await self._repositories.end_users.lock_owner(owner_user_id)
        await self._refuse_when_full(api_key, owner_user_id, api_key.max_end_users)

    async def _refuse_when_full(self, api_key: APIKey, owner_user_id: str, max_end_users: int) -> None:
        counted, unbudgeted = _counted(api_key)
        live = await self._repositories.end_users.count_live_on_budgets(
            owner_user_id, counted, with_unbudgeted=unbudgeted
        )
        if live >= max_end_users:
            raise EndUserLimitReachedError()

    async def _available_owner(self, api_key: APIKey) -> str:
        owner_user_id = str(api_key.user_id)
        owner = await self._repositories.end_users.get(owner_user_id)
        if owner is None or owner.blocked or owner.deleted_at is not None:
            raise EndUserOwnerUnavailableError()
        return owner_user_id

    async def _listed_budget(self, api_key: APIKey, budget_id: str) -> Budget:
        if budget_id not in api_key.assignable_end_user_budgets():
            raise EndUserBudgetNotAllowedError(budget_id)
        budget = await self._repositories.budgets.get(budget_id)
        if budget is None or (budget.organization_id is not None) != api_key.is_organization_service_key():
            raise EndUserBudgetNotFoundError(budget_id)
        return budget

    async def delete(self, api_key: APIKey, user_ids: list[str]) -> int:
        _require_service_key(api_key)
        return await self._repositories.end_users.soft_delete(str(api_key.user_id), user_ids, datetime.now(UTC))

    async def _existing(self, api_key: APIKey, external_id: str) -> User:
        _require_service_key(api_key)
        user = await self._repositories.end_users.find(str(api_key.user_id), external_id)
        if user is None or user.deleted_at is not None:
            raise EndUserNotFoundError(external_id)
        return user

    async def _lost_insert(self, owner_user_id: str, external_id: str) -> User:
        winner = await self._repositories.end_users.find(owner_user_id, external_id)
        if winner is None:
            raise RuntimeError("An end user's insert conflicted with a row that is not there")
        return winner


def end_user_budget_list(
    budget_ids: list[str] | None, default_id: str | None, *, check_default: bool, check_list: bool
) -> tuple[list[str] | None, list[str]]:
    listed = list(dict.fromkeys(budget_ids)) if budget_ids is not None else None
    if listed is not None and default_id is not None and default_id not in listed:
        raise EndUserDefaultNotListedError()
    to_check = list(listed or []) if check_list else []
    if check_default and default_id is not None and default_id not in to_check:
        to_check.append(default_id)
    return listed, to_check


def _check_external_id(external_id: str) -> None:
    if len(external_id) > MAX_EXTERNAL_ID_LENGTH:
        raise EndUserIdInvalidError(f"must be at most {MAX_EXTERNAL_ID_LENGTH} characters")


def check_path_external_id(external_id: str) -> None:
    """HTTP clients collapse dot segments, so a path with '.' or '..' can reach another end user or
    route; only the path form refuses them.
    """
    if any(segment in (".", "..") for segment in external_id.split("/")):
        raise EndUserPathInvalidError(external_id)


def _require_service_key(api_key: APIKey) -> None:
    if not api_key.is_service_key or not api_key.user_id:
        raise NotAServiceKeyError(str(api_key.id))


def _put_on_budget(user: User, budget: Budget) -> None:
    now = datetime.now(UTC)
    window = budget_window(now, budget)
    user.budget_id = budget.budget_id
    user.budget_started_at, user.next_budget_reset_at = window if window is not None else (now, None)


def _counted(api_key: APIKey) -> tuple[list[str] | None, bool]:
    budgets = api_key.assignable_end_user_budgets()
    if not budgets:
        return None, False
    return budgets, api_key.end_user_budget_id is None


def _new_end_user(owner_user_id: str, external_id: str, budget: Budget | None) -> User:
    user = User(
        user_id=f"{END_USER_ID_PREFIX}{uuid.uuid4().hex}",
        alias=external_id,
        parent_user_id=owner_user_id,
        external_id=external_id,
    )
    if budget is not None:
        _put_on_budget(user, budget)
    return user
