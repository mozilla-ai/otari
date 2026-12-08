"""The end users a service key bills, each under a budget of its own."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from gateway.services.api_keys import ApiKeyService

# Long enough for an email address or an opaque id, short enough that a caller
# cannot use the column as storage.
MAX_EXTERNAL_ID_LENGTH = 256

# Generated ids carry a prefix that does not parse as a UUID, so an end user is
# never mistaken for a tenancy member's attribution row (see
# ``_scoped_enforcement.identity_uuid``).
END_USER_ID_PREFIX = "eu_"


@dataclass(frozen=True)
class ResolvedEndUser:
    """The end user a request bills, and the budget it is on."""

    user_id: str
    budget_id: str | None


class _EndUsers:
    """Find, create and manage the end users of a service key's owner."""

    def __init__(self, repositories: BudgetRepositories, api_keys: "ApiKeyService") -> None:
        self._repositories = repositories
        self._api_keys = api_keys

    async def require_assignable_budgets(self, budget_ids: list[str], organization_id: uuid.UUID | None) -> None:
        """Refuse an end-user budget that does not exist or that someone else owns.

        ``organization_id`` names the organization whose own service key is being written, which may list only that
        organization's budgets; ``None`` is an operator's key, which may list only the deployment's.
        """
        for budget_id in budget_ids:
            budget = await self._repositories.budgets.get(budget_id)
            if budget is None or budget.organization_id != organization_id:
                raise EndUserBudgetNotFoundError(budget_id)

    async def resolve(self, api_key: APIKey, external_id: str, requested_budget_id: str | None) -> ResolvedEndUser:
        """The end user that ``external_id`` names under this key's owner.

        Created on first use on ``requested_budget_id``, or on the key's default
        when the request named none, and revived when it was soft-deleted, with
        its counters kept so that deleting an end user cannot clear what they
        spent. An existing end user keeps its budget whatever a request names, so
        a request cannot undo an operator's move; a budget the key may not assign
        is refused either way. Creating or reviving one is refused once the key
        has its ``max_end_users``.
        """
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
        """The key owner's end user named ``external_id``."""
        return EndUserPublic.from_model(await self._existing(api_key, external_id))

    async def has(self, api_key: APIKey, user_id: str) -> bool:
        """Whether ``user_id`` is a live end user of the key's owner."""
        _require_service_key(api_key)
        return await self._repositories.end_users.owns(str(api_key.user_id), user_id)

    async def put(self, api_key: APIKey, external_id: str, budget_id: str) -> tuple[EndUserPublic, bool]:
        """Put the end user on ``budget_id``, creating it when there is none, and say whether it was created.

        An end user already on the budget keeps its period, so repeating the call changes nothing.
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
        """Block, unblock or move one end user of the key's owner."""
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
        """A page of the key owner's end users."""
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
        """How many of the key owner's end users ``page`` lists across every page."""
        _require_service_key(api_key)
        return await self._repositories.end_users.count_matching(
            str(api_key.user_id), external_id=external_id, budget_id=budget_id, blocked=blocked
        )

    async def seats(self, api_key: APIKey) -> KeyEndUsersPublic:
        """How many end users the key's ``max_end_users`` counts, and the cap itself."""
        _require_service_key(api_key)
        counted, unbudgeted = _counted(api_key)
        live = await self._repositories.end_users.count_live_on_budgets(
            str(api_key.user_id), counted, with_unbudgeted=unbudgeted
        )
        return KeyEndUsersPublic(count=live, max_end_users=api_key.max_end_users)

    async def budgets(self, api_key: APIKey) -> list[EndUserBudgetPublic]:
        """The budgets the key may assign, with their limits and how many of its owner's end users are on each."""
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
        """Refuse a service key whose own user is blocked or deleted."""
        _require_service_key(api_key)
        await self._available_owner(api_key)

    async def _admitted(self, api_key: APIKey, owner_user_id: str, external_id: str, found: User | None) -> User | None:
        """``found`` again, once the key's ``max_end_users`` admits one more live end user.

        Counted on the budgets the key assigns, so two keys of one owner, each
        with budgets of its own, keep separate caps over end users they share
        an owner for. The owner's row is locked first, so replicas admitting at
        once cannot overshoot and no demotion of the owner's key lands between
        this insert and the commit; an existing end user's requests never get
        here. The end user is looked up again under that lock: a request for the
        same id may have created or revived it while this one waited, and then
        it takes no new place.
        """
        await self._repositories.end_users.lock_owner(owner_user_id)
        await self._readmit_owner(api_key)
        found = await self._repositories.end_users.find(owner_user_id, external_id)
        if found is not None and found.deleted_at is None:
            return found
        if api_key.max_end_users is not None:
            await self._refuse_when_full(api_key, owner_user_id, api_key.max_end_users)
        return found

    async def _readmit_owner(self, api_key: APIKey) -> None:
        """Refuse the key if it stopped being a service key while this request waited on its owner's lock.

        Creating an end user is what a service key does, and a key demoted meanwhile names none. A key with no stored
        row is one the caller holds rather than read, which sets end users up outside a request.
        """
        stored = await self._api_keys.is_service_key(api_key.id)
        if stored is False:
            raise NotAServiceKeyError(str(api_key.id))

    async def _admit_move(self, api_key: APIKey, owner_user_id: str, user: User) -> None:
        """Refuse moving a live end user onto the key's budgets from outside them when the key is full.

        Such a move adds to the key's count as a new end user does, typically one
        another key of the same owner started. A move between the key's own
        budgets, or for a key that counts every budget, adds nothing.
        """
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
        """The key's user, refused when it is blocked or deleted, since its end users bill through it."""
        owner_user_id = str(api_key.user_id)
        owner = await self._repositories.end_users.get(owner_user_id)
        if owner is None or owner.blocked or owner.deleted_at is not None:
            raise EndUserOwnerUnavailableError()
        return owner_user_id

    async def _listed_budget(self, api_key: APIKey, budget_id: str) -> Budget:
        """``budget_id``, refused unless it is on the key's list of end-user budgets.

        The list was checked against the key's organization when it was written, and neither a key nor a budget
        changes organization, so only the kind of owner is checked again here.
        """
        if budget_id not in api_key.assignable_end_user_budgets():
            raise EndUserBudgetNotAllowedError(budget_id)
        budget = await self._repositories.budgets.get(budget_id)
        if budget is None or (budget.organization_id is not None) != api_key.is_organization_service_key():
            raise EndUserBudgetNotFoundError(budget_id)
        return budget

    async def delete(self, api_key: APIKey, user_ids: list[str]) -> int:
        """Soft-delete these end users of the key's owner, and return how many were deleted.

        The rows stay, with what they spent: an end user named again is revived
        with its counters, as ``resolve`` does, so deleting one cannot clear its
        spend. A deleted end user is neither listed nor counted.
        """
        _require_service_key(api_key)
        return await self._repositories.end_users.soft_delete(str(api_key.user_id), user_ids, datetime.now(UTC))

    async def _existing(self, api_key: APIKey, external_id: str) -> User:
        _require_service_key(api_key)
        user = await self._repositories.end_users.find(str(api_key.user_id), external_id)
        if user is None or user.deleted_at is not None:
            raise EndUserNotFoundError(external_id)
        return user

    async def _lost_insert(self, owner_user_id: str, external_id: str) -> User:
        """The end user a concurrent request created first."""
        winner = await self._repositories.end_users.find(owner_user_id, external_id)
        if winner is None:
            raise RuntimeError("An end user's insert conflicted with a row that is not there")
        return winner


def end_user_budget_list(
    budget_ids: list[str] | None, default_id: str | None, *, check_default: bool, check_list: bool
) -> tuple[list[str] | None, list[str]]:
    """A key's end-user budget list, deduplicated, and the budgets in it that still have to be looked up.

    Refuses a default that is not on a list. Only the half the caller is changing is looked up again.
    """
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
    """Refuse an end user's id with a '.' or '..' segment where a URL path carries it.

    HTTP clients collapse dot segments, so a path naming one can reach another end user or another route. Only the
    path form refuses them: an end user may go by any id, and the other form names it intact.
    """
    if any(segment in (".", "..") for segment in external_id.split("/")):
        raise EndUserPathInvalidError(external_id)


def _require_service_key(api_key: APIKey) -> None:
    if not api_key.is_service_key or not api_key.user_id:
        raise NotAServiceKeyError(str(api_key.id))


def _put_on_budget(user: User, budget: Budget) -> None:
    """Assign ``budget`` with a period starting now, as the users API does."""
    now = datetime.now(UTC)
    window = budget_window(now, budget)
    user.budget_id = budget.budget_id
    user.budget_started_at, user.next_budget_reset_at = window if window is not None else (now, None)


def _counted(api_key: APIKey) -> tuple[list[str] | None, bool]:
    """The budgets a key's ``max_end_users`` counts (None for every one), and whether it counts end users on none.

    A key with a list and no default starts an end user on no budget when a
    request names none, so those are its end users too.
    """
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
