import asyncio
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime
from decimal import Decimal

from fastapi import BackgroundTasks

from gateway.core.database import DATA_ERRORS, DATABASE_IO_ERRORS, describe_database_error
from gateway.core.settings.api_keys import ApiKeyConfig
from gateway.core.settings.budgets import BudgetConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.api_keys_exceptions import ServiceKeyHasEndUsersError
from gateway.exceptions.budget_exceptions import (
    DeclaredAccessError,
    DeploymentBudgetIsEndUserDefaultError,
    OrganizationBudgetNotFoundError,
    OrganizationScopedBudgetAlreadyExistsError,
    OrganizationScopeNotFoundError,
    SpendCeilingAlreadyExistsError,
)
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.budgets import SCOPE_API_TOKEN, Budget, ScopedBudget, ScopeType
from gateway.models.tenancy import User
from gateway.ports.growth_signal_port import GrowthAction, GrowthActivationEvent, GrowthSignalPort
from gateway.rate_limit import BudgetMinuteLimits
from gateway.repositories.budgets import BudgetRepositories
from gateway.schemas.budgets import (
    BudgetResponse,
    CreateBudgetRequest,
    CreateScopedBudgetRequest,
    EndUserBudgetPublic,
    EndUserPublic,
    KeyBudgetPublic,
    KeyEndUsersPublic,
    OrganizationBudgetCreate,
    OrganizationBudgetPublic,
    OrganizationBudgetsPublic,
    OrganizationBudgetUpdate,
    OrganizationScopedBudgetCreate,
    OrganizationScopedBudgetPublic,
    OrganizationScopedBudgetsPublic,
    OrganizationScopedBudgetUpdate,
    OwnSpendCeilingsPublic,
    ScopedBudgetResponse,
    UpdateScopedBudgetRequest,
    WorkspaceMemberBudgetPoliciesPublic,
    WorkspaceMemberBudgetPolicyCreate,
    WorkspaceMemberBudgetPolicyPublic,
    WorkspaceMemberBudgetPolicyUpdate,
)
from gateway.services.api_keys import ApiKeyService
from gateway.services.budgets._declared import attach_key_ceiling
from gateway.services.budgets._deployment_surface import _DeploymentSurface
from gateway.services.budgets._end_users import ResolvedEndUser, _EndUsers, end_user_budget_list
from gateway.services.budgets._key_cap import _KeyCap
from gateway.services.budgets._key_limits import _KeyLimits
from gateway.services.budgets._member_policies import _MemberPolicies
from gateway.services.budgets._organization_surface import _current_window, _OrganizationSurface
from gateway.services.budgets._reservation_moves import (
    MoveOutcome,
    PricingLookup,
    ReservationMove,
    _ReservationMoves,
)
from gateway.services.budgets._reservations import (
    EstimateInputs,
    MissingUsageSettlement,
    RequestSize,
    ReservationHandle,
    _normalize_strategy,
    missing_usage_settlement,
)
from gateway.services.budgets._scopes import ScopeOwnership, lock_workspace_for_scope
from gateway.services.organizations import UserAccess
from gateway.services.pricing import NO_FACTS
from gateway.services.tenancy.authorization import WorkspaceAccess
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.types.attempt import Attempt

_MOVE_RETRIES = 3
_MOVE_RETRY_BACKOFF = 0.05


class BudgetService:
    def __init__(
        self,
        uow: UnitOfWork,
        repositories: BudgetRepositories,
        organizations: OrganizationService,
        api_keys: ApiKeyService,
        workspace_access: WorkspaceAccess,
        *,
        users: UserAccess,
    ) -> None:
        self._uow = uow
        self._repositories = repositories
        self._budgets = repositories.budgets
        self._api_keys = api_keys
        self._organizations = organizations
        self._scopes = ScopeOwnership(organizations, api_keys)
        self._organization = _OrganizationSurface(repositories, self._scopes, organizations)
        self._end_users = _EndUsers(repositories)
        self._deployment = _DeploymentSurface(repositories)
        self._member_policies = _MemberPolicies(repositories, organizations, workspace_access)
        self._moves = _ReservationMoves(repositories)
        self._key_limits = _KeyLimits(repositories, organizations, users)
        self._key_cap = _KeyCap(repositories)

    async def cap_app_key(self, *, key_id: str, workspace_id: uuid.UUID, name: str, max_budget: Decimal) -> None:
        async with self._uow:
            organization_id = await self._organizations.get_organization_id_for_workspace(workspace_id)
            budget_id = await self._budgets.add_lifetime_cap(
                organization_id=organization_id, name=name, max_budget=max_budget
            )
            await self._repositories.ceilings.add_scope_ceiling_if_absent(
                scope_type=SCOPE_API_TOKEN, scope_id=key_id, budget_id=budget_id, period_start=None, period_end=None
            )

    async def tighten_key_cap(self, api_key: APIKey, limit: Decimal | None) -> None:
        async with self._uow:
            organization_id = await self._organizations.get_organization_id_for_workspace(api_key.workspace_id)
            await self._key_cap.tighten(api_key, limit, organization_id=organization_id)

    async def list_deployment_budgets(self, organization_id: uuid.UUID, *, skip: int, limit: int) -> list[Budget]:
        async with self._uow:
            return await self._budgets.list_in_reach_of(organization_id, skip=skip, limit=limit)

    async def get_deployment_budget(self, budget_id: str, organization_id: uuid.UUID) -> Budget | None:
        async with self._uow:
            return await self._budgets.get_in_reach_of(budget_id, organization_id)

    async def list_deployment_ceilings(
        self,
        organization_id: uuid.UUID,
        *,
        scope_type: ScopeType | None,
        scope_id: str | None,
        skip: int,
        limit: int,
    ) -> list[tuple[ScopedBudget, Budget]]:
        async with self._uow:
            scopes = await self._scopes.get_scope_ids_in(organization_id)
            return await self._repositories.ceilings.list_in_scopes(
                scopes, skip=skip, limit=limit, scope_type=scope_type, scope_id=scope_id
            )

    async def get_deployment_ceiling_response(
        self, ceiling_id: str, organization_id: uuid.UUID
    ) -> ScopedBudgetResponse | None:
        async with self._uow:
            ceiling = await self._ceiling_in_reach(ceiling_id, organization_id)
            if ceiling is None:
                return None
            budget = await self._budget_of(ceiling)
            return ScopedBudgetResponse.from_model(ceiling, budget)

    async def create_deployment_ceiling(
        self, organization_id: uuid.UUID, request: CreateScopedBudgetRequest
    ) -> ScopedBudgetResponse:
        """The lock, both checks and the insert share one transaction, so a workspace deletion
        cannot commit between them and leave a ceiling that never binds or that another tenant
        can move.
        """
        async with self._uow:
            await lock_workspace_for_scope(self._organizations, request.scope_type, request.scope_id)
            await self._require_scope_in_organization(request.scope_type, request.scope_id, organization_id)
            budget = await self._require_reachable_budget(request.budget_id, organization_id)
            # The window opens at creation, so a period-limited ceiling has a defined end before any
            # request arrives. An aligned cadence opens on a boundary it is already past, so the
            # first period is the remainder of the calendar period it was created in.
            period_start, period_end = _current_window(budget)
            try:
                ceiling = await self._repositories.ceilings.add_for_scope(
                    scope_type=request.scope_type,
                    scope_id=request.scope_id,
                    provider_key_id=request.provider_key_id,
                    budget_id=budget.budget_id,
                    name=request.name,
                    period_start=period_start,
                    period_end=period_end,
                )
            except SpendCeilingAlreadyExistsError:
                raise OrganizationScopedBudgetAlreadyExistsError(request.scope_type) from None
            return ScopedBudgetResponse.from_model(ceiling, budget)

    async def update_deployment_ceiling(
        self, organization_id: uuid.UUID, ceiling_id: str, request: UpdateScopedBudgetRequest
    ) -> ScopedBudgetResponse | None:
        """The scope and the provider narrowing are not editable: changing either moves the ceiling
        to a different identity while carrying its spend.
        """
        async with self._uow:
            ceiling = await self._ceiling_in_reach(ceiling_id, organization_id)
            if ceiling is None:
                return None
            budget = await self._budget_of(ceiling)
            if request.budget_id is not None and request.budget_id != ceiling.budget_id:
                budget = await self._require_reachable_budget(request.budget_id, organization_id)
                ceiling.budget_id = budget.budget_id
                # Retiming restarts the window from now rather than deriving an end from a
                # ``period_start`` of the old cadence. Spend already recorded stays.
                ceiling.period_start, ceiling.period_end = _current_window(budget)
            # Tri-state on ``name``, keyed on ``model_fields_set``: omitted leaves it alone, an
            # explicit null clears it back to unnamed, a state ``POST`` can create.
            if "name" in request.model_fields_set:
                ceiling.name = request.name
            return ScopedBudgetResponse.from_model(ceiling, budget)

    async def delete_deployment_ceiling(self, organization_id: uuid.UUID, ceiling_id: str) -> bool:
        async with self._uow:
            ceiling = await self._ceiling_in_reach(ceiling_id, organization_id)
            if ceiling is None:
                return False
            await self._repositories.ceilings.remove(ceiling)
        return True

    async def _ceiling_in_reach(self, ceiling_id: str, organization_id: uuid.UUID) -> ScopedBudget | None:
        scopes = await self._scopes.get_scope_ids_in(organization_id)
        return await self._repositories.ceilings.get_in_scopes(ceiling_id, scopes)

    async def _budget_of(self, ceiling: ScopedBudget) -> Budget:
        budget = await self._budgets.get(ceiling.budget_id)
        if budget is None:  # pragma: no cover - RESTRICT keeps the budget alive
            raise OrganizationBudgetNotFoundError(ceiling.budget_id)
        return budget

    async def _require_reachable_budget(self, budget_id: str, organization_id: uuid.UUID) -> Budget:
        """Reachable budgets are the deployment's own and the caller's organization's. Another
        organization's is refused, or an operator could cap by a budget that tenant can edit or
        delete.
        """
        budget = await self._budgets.get_in_reach_of(budget_id, organization_id)
        if budget is None:
            raise OrganizationBudgetNotFoundError(budget_id)
        return budget

    async def _require_scope_in_organization(
        self, scope_type: ScopeType, scope_id: str, organization_id: uuid.UUID
    ) -> None:
        """One answer for both, so another tenant's id cannot be told from one never created. A
        scope id is a bare uuid that does not say whose it is, so writes need this check as much
        as reads.
        """
        owner = await self._scopes.get_organization_id_for(scope_type, scope_id)
        if owner != organization_id:
            raise OrganizationScopeNotFoundError(scope_type, scope_id)

    async def apply_declared_access(
        self,
        budgets: Mapping[str, BudgetConfig],
        api_keys: Mapping[str, ApiKeyConfig],
        *,
        workspace_id: uuid.UUID | None,
        fingerprint: Callable[[str], str],
    ) -> None:
        """Only entries whose stored digest differs from config.yml are written, so API edits last
        until config.yml changes that entry. Replicas starting at once each run this, so every
        insert yields to a row placed first.
        """
        declared_keys = list(api_keys)
        async with self._uow:
            stored = await self._budgets.get_many(list(budgets))
            for budget_id, budget in budgets.items():
                digest = budget.declaration_digest()
                current = stored.get(budget_id)
                if current is not None and current.declared_digest == digest:
                    # Unchanged in config.yml since its last write, so what the API did to it
                    # stands.
                    continue
                try:
                    await self._deployment.put_budget(budget_id, CreateBudgetRequest(**budget.model_dump()))
                except TenancyError as exc:
                    raise DeclaredAccessError(f"budgets.{budget_id}", exc.message) from exc
                await self._budgets.set_declared_digest(budget_id, digest)
            await self._budgets.mark_declared(list(budgets))
            for name, key in api_keys.items():
                if workspace_id is None:
                    raise ValueError("A declared API key needs a workspace to land in")
                try:
                    listed, to_check = end_user_budget_list(
                        key.end_user_budget_ids, key.end_user_budget_id, check_default=True, check_list=True
                    )
                    await self._end_users.require_assignable_budgets(to_check, None)
                    if not key.is_service_key:
                        await self._refuse_live_end_users(await self._api_keys.declared_key_to_write(name, key))
                    key_id, written = await self._api_keys.apply_declared_key(
                        name,
                        key,
                        owner=await self._organizations.billing_user_id(key.user_id),
                        declared_names=declared_keys,
                        end_user_budget_ids=listed,
                        workspace_id=workspace_id,
                        fingerprint=fingerprint,
                    )
                    if written and key.ceiling is not None:
                        await attach_key_ceiling(self._repositories, key_id, key.ceiling)
                except TenancyError as exc:
                    raise DeclaredAccessError(f"api_keys.{name}", exc.message) from exc
            await self._api_keys.release_undeclared_keys(declared_keys)

    async def create_member_policy(
        self, *, user: User, workspace_id: uuid.UUID, request: WorkspaceMemberBudgetPolicyCreate
    ) -> WorkspaceMemberBudgetPolicyPublic:
        async with self._uow:
            return await self._member_policies.create_policy(user=user, workspace_id=workspace_id, request=request)

    async def create_organization_budget(
        self,
        *,
        user: User,
        request: OrganizationBudgetCreate,
        growth: GrowthSignalPort | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> OrganizationBudgetPublic:
        async with self._uow:
            budget = await self._organization.create_budget(user=user, request=request)
            first = await self._budgets.count_by_organization(budget.organization_id) == 1
        if growth is None or background_tasks is None:
            return budget
        await growth.record_action(
            background_tasks=background_tasks,
            action=GrowthAction.BUDGET_CREATED,
            user_id=user.id,
            email=user.email,
            organization_id=budget.organization_id,
        )
        if first and user.email is not None:
            await growth.record_activation(
                background_tasks=background_tasks,
                event=GrowthActivationEvent.BUDGET_RULE_SET,
                user_id=user.id,
                email=user.email,
            )
        return budget

    async def create_organization_ceiling(
        self, *, user: User, request: OrganizationScopedBudgetCreate
    ) -> OrganizationScopedBudgetPublic:
        async with self._uow:
            return await self._organization.create_ceiling(user=user, request=request)

    async def delete_deployment_budget(self, budget_id: str) -> None:
        async with self._uow:
            if keys := await self._api_keys.keys_defaulting_end_users_to(budget_id):
                raise DeploymentBudgetIsEndUserDefaultError(keys)
            await self._deployment.delete_budget(budget_id)
            await self._api_keys.forget_end_user_budget(budget_id)

    async def delete_member_policy(self, *, user: User, workspace_id: uuid.UUID, policy_id: str) -> None:
        async with self._uow:
            await self._member_policies.delete_policy(user=user, workspace_id=workspace_id, policy_id=policy_id)

    async def delete_organization_budget(self, *, user: User, budget_id: str) -> None:
        async with self._uow:
            await self._organization.delete_budget(
                user=user, budget_id=budget_id, keys_defaulting_to=self._api_keys.keys_defaulting_end_users_to
            )
            await self._api_keys.forget_end_user_budget(budget_id)

    async def delete_organization_ceiling(self, *, user: User, ceiling_id: str) -> None:
        async with self._uow:
            await self._organization.delete_ceiling(user=user, ceiling_id=ceiling_id)

    async def list_member_policies(
        self, *, user: User, workspace_id: uuid.UUID, skip: int = 0, limit: int = 100
    ) -> WorkspaceMemberBudgetPoliciesPublic:
        async with self._uow:
            return await self._member_policies.list_policies(
                user=user, workspace_id=workspace_id, skip=skip, limit=limit
            )

    async def list_organization_budgets(
        self, *, user: User, skip: int = 0, limit: int = 100
    ) -> OrganizationBudgetsPublic:
        async with self._uow:
            return await self._organization.list_budgets(user=user, skip=skip, limit=limit)

    async def list_organization_ceilings(
        self, *, user: User, skip: int = 0, limit: int = 100
    ) -> OrganizationScopedBudgetsPublic:
        async with self._uow:
            return await self._organization.list_ceilings(user=user, skip=skip, limit=limit)

    async def list_own_ceilings(self, *, user: User) -> OwnSpendCeilingsPublic:
        async with self._uow:
            return await self._organization.list_own_ceilings(user=user)

    async def put_deployment_budget(self, budget_id: str, request: CreateBudgetRequest) -> tuple[BudgetResponse, bool]:
        async with self._uow:
            return await self._deployment.put_budget(budget_id, request)

    async def check_end_user_budgets(
        self,
        budget_ids: list[str] | None,
        default_id: str | None,
        *,
        check_default: bool,
        check_list: bool = True,
        organization_id: uuid.UUID | None = None,
    ) -> list[str] | None:
        """Refuses a budget owned by anyone but organization_id (the deployment when None)."""
        listed, to_check = end_user_budget_list(
            budget_ids, default_id, check_default=check_default, check_list=check_list
        )
        if to_check:
            async with self._uow:
                await self._end_users.require_assignable_budgets(to_check, organization_id)
        return listed

    async def key_budget(self, api_key: APIKey, *, strategy: str | None) -> KeyBudgetPublic:
        async with self._uow:
            end_users = await self._end_users.seats(api_key) if api_key.is_service_key else None
            if api_key.exclude_from_budget or _normalize_strategy(strategy) == "disabled":
                found = KeyBudgetPublic(budgets_enforced=False, remaining_usd=None, limits=[])
            else:
                found = await self._key_limits.read(api_key)
        return found.model_copy(update={"end_users": end_users})

    async def missing_usage_settlement(
        self,
        policy: str,
        *,
        instance: str,
        model: str,
        estimate_inputs: EstimateInputs | None,
        price_of: PricingLookup,
    ) -> MissingUsageSettlement:
        pricing = await price_of(instance, model) if estimate_inputs is not None else None
        return missing_usage_settlement(
            policy,
            pricing=pricing,
            size=(
                RequestSize(
                    prompt_chars=estimate_inputs.prompt_chars,
                    max_output_tokens=estimate_inputs.max_output_tokens,
                    default_output_tokens=estimate_inputs.default_output_tokens,
                    model_output_limit=estimate_inputs.model_output_limit,
                    choices=estimate_inputs.choices,
                )
                if estimate_inputs is not None
                else None
            ),
            cache_write_ttl=estimate_inputs.cache_write_ttl if estimate_inputs is not None else None,
            facts=estimate_inputs.facts if estimate_inputs is not None else NO_FACTS,
        )

    async def minute_limits(self, user_id: str, *, strategy: str | None) -> BudgetMinuteLimits | None:
        if _normalize_strategy(strategy) == "disabled":
            return None
        async with self._uow:
            found = await self._budgets.minute_limits_for_user(user_id)
        return BudgetMinuteLimits(*found) if found is not None else None

    async def move_reservation(
        self,
        handle: ReservationHandle,
        attempt: Attempt,
        *,
        estimate_inputs: EstimateInputs | None,
        price_of: PricingLookup,
        ceiling_instance: str | None = None,
    ) -> None:
        if handle.row_unconfirmed:
            await self._retry_move_step(lambda: self._confirm_row(handle))
        # Not retried: its only query is the pricing lookup on the request's session, and on PostgreSQL a
        # failed statement aborts that session's transaction, so each retry would fail the same way.
        move = await self._moves.plan(
            handle, attempt, estimate_inputs=estimate_inputs, price_of=price_of, ceiling_instance=ceiling_instance
        )
        if move is None:
            return
        outcome, move = await self._apply_move(handle, move)
        if outcome.refusal is not None:
            raise outcome.refusal
        if outcome.reclaimed:
            logger.warning(
                "Reservation %s was reclaimed as leaked before its fallback; its spend settles on the fallback's "
                "budgets. Raise budget_reservation_ttl_sec above the slowest request served.",
                handle.reservation_id,
            )
        self._moves.retarget(handle, move)

    async def _confirm_row(self, handle: ReservationHandle) -> None:
        async with self._uow:
            await self._moves.confirm_row(handle)

    async def _retry_move_step[T](self, step: Callable[[], Awaitable[T]]) -> T:
        for retry in range(_MOVE_RETRIES + 1):
            try:
                return await step()
            except DATA_ERRORS:
                raise
            except DATABASE_IO_ERRORS as exc:
                if retry < _MOVE_RETRIES:
                    logger.warning(
                        "Reservation move step failed, retrying: %s",
                        describe_database_error(exc),
                    )
                    await asyncio.sleep(_MOVE_RETRY_BACKOFF * 2**retry)
                    continue
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    async def _apply_move(
        self, handle: ReservationHandle, move: ReservationMove
    ) -> tuple[MoveOutcome, ReservationMove]:
        """Returns the move that was applied, whose reservation ID differs from the planned one when
        an attempt that was to write the row failed.
        """
        for retry in range(_MOVE_RETRIES + 1):
            try:
                async with self._uow:
                    return await self._moves.apply(handle, move), move
            except DATA_ERRORS:
                raise
            except DATABASE_IO_ERRORS as exc:
                landed = await self._move_landed(handle, move)
                if landed is True:
                    return MoveOutcome(), move
                # With no reservation row to read, a commit that landed looks the same as one that did not.
                checkable = move.writes_row or handle.reservation_id is not None
                if landed is False and checkable and retry < _MOVE_RETRIES:
                    logger.warning(
                        "Reservation move failed for %s, retrying: %s",
                        move.reservation_id,
                        describe_database_error(exc),
                    )
                    if move.writes_row:
                        # The landing check left a released row under this ID, so the row cannot be written under it.
                        move = replace(move, reservation_id=str(uuid.uuid4()))
                    await asyncio.sleep(_MOVE_RETRY_BACKOFF * 2**retry)
                    continue
                raise
            except asyncio.CancelledError:
                # The commit may have landed before the cancellation, and the handle must then name the new holds.
                if await asyncio.shield(self._move_landed(handle, move)) is True:
                    self._moves.retarget(handle, move)
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    async def resolve_end_user(
        self, *, api_key: APIKey, external_id: str, requested_budget_id: str | None = None
    ) -> ResolvedEndUser:
        async with self._uow:
            return await self._end_users.resolve(api_key, external_id, requested_budget_id)

    async def require_end_user_owner(self, *, api_key: APIKey) -> None:
        async with self._uow:
            await self._end_users.require_owner(api_key)

    async def refuse_demotion_with_live_end_users(self, key: APIKey) -> None:
        async with self._uow:
            await self._refuse_live_end_users(key)

    async def _refuse_live_end_users(self, key: APIKey | None) -> None:
        if key is None or not key.is_service_key or key.user_id is None:
            return
        if await self._repositories.end_users.has_live(str(key.user_id)):
            raise ServiceKeyHasEndUsersError

    async def get_end_user(self, *, api_key: APIKey, external_id: str) -> EndUserPublic:
        async with self._uow:
            return await self._end_users.get(api_key, external_id)

    async def has_end_user(self, *, api_key: APIKey, user_id: str) -> bool:
        async with self._uow:
            return await self._end_users.has(api_key, user_id)

    async def put_end_user(self, *, api_key: APIKey, external_id: str, budget_id: str) -> tuple[EndUserPublic, bool]:
        async with self._uow:
            return await self._end_users.put(api_key, external_id, budget_id)

    async def update_end_user(
        self, *, api_key: APIKey, external_id: str, blocked: bool | None, budget_id: str | None
    ) -> EndUserPublic:
        async with self._uow:
            return await self._end_users.update(api_key, external_id, blocked=blocked, budget_id=budget_id)

    async def list_end_users(
        self,
        *,
        api_key: APIKey,
        external_id: str | None,
        budget_id: str | None,
        blocked: bool | None,
        skip: int,
        limit: int,
        created_before: datetime | None = None,
    ) -> list[EndUserPublic]:
        async with self._uow:
            return await self._end_users.page(
                api_key,
                external_id=external_id,
                budget_id=budget_id,
                blocked=blocked,
                skip=skip,
                limit=limit,
                created_before=created_before,
            )

    async def delete_end_users(self, *, api_key: APIKey, user_ids: list[str]) -> int:
        async with self._uow:
            return await self._end_users.delete(api_key, user_ids)

    async def count_end_users(
        self, *, api_key: APIKey, external_id: str | None, budget_id: str | None, blocked: bool | None
    ) -> int:
        async with self._uow:
            return await self._end_users.count(api_key, external_id=external_id, budget_id=budget_id, blocked=blocked)

    async def end_user_seats(self, *, api_key: APIKey) -> KeyEndUsersPublic:
        async with self._uow:
            return await self._end_users.seats(api_key)

    async def list_end_user_budgets(self, *, api_key: APIKey) -> list[EndUserBudgetPublic]:
        async with self._uow:
            return await self._end_users.budgets(api_key)

    async def update_member_policy(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        policy_id: str,
        request: WorkspaceMemberBudgetPolicyUpdate,
    ) -> WorkspaceMemberBudgetPolicyPublic:
        """Takes effect for members who join from now on."""
        async with self._uow:
            return await self._member_policies.update_policy(
                user=user, workspace_id=workspace_id, policy_id=policy_id, request=request
            )

    async def update_organization_budget(
        self, *, user: User, budget_id: str, request: OrganizationBudgetUpdate
    ) -> OrganizationBudgetPublic:
        async with self._uow:
            return await self._organization.update_budget(user=user, budget_id=budget_id, request=request)

    async def update_organization_ceiling(
        self, *, user: User, ceiling_id: str, request: OrganizationScopedBudgetUpdate
    ) -> OrganizationScopedBudgetPublic:
        async with self._uow:
            return await self._organization.update_ceiling(user=user, ceiling_id=ceiling_id, request=request)

    async def _move_landed(self, handle: ReservationHandle, move: ReservationMove) -> bool | None:
        try:
            async with self._uow:
                return await self._moves.landed(handle, move)
        except DATABASE_IO_ERRORS as exc:
            logger.error(
                "Could not tell whether the fallback holds of reservation %s committed; they are left as they are: %s",
                move.reservation_id,
                describe_database_error(exc),
            )
            return None


__all__ = ["BudgetService"]
