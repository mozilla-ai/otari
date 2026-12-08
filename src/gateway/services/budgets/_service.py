import asyncio
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime
from decimal import Decimal

from fastapi import BackgroundTasks

from gateway.core.database import DATABASE_ERRORS, describe_database_error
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


class BudgetService:
    """The budgets domain's use cases: budgets, the spend ceilings that enforce them, and member budget policies.

    Each public method is one business step, run in a block of the Unit of Work it was built on.
    """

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
        self._end_users = _EndUsers(repositories, api_keys)
        self._deployment = _DeploymentSurface(repositories)
        self._member_policies = _MemberPolicies(repositories, organizations, workspace_access)
        self._moves = _ReservationMoves(repositories)
        self._key_limits = _KeyLimits(repositories, organizations, users)

    async def cap_app_key(self, *, key_id: str, workspace_id: uuid.UUID, name: str, max_budget: Decimal) -> None:
        """Cap an OAuth app key at the lifetime spending limit its person approved.

        The budget belongs to the key's organization, so its managers see it beside their own.
        """
        async with self._uow:
            organization_id = await self._organizations.get_organization_id_for_workspace(workspace_id)
            budget_id = await self._budgets.add_lifetime_cap(
                organization_id=organization_id, name=name, max_budget=max_budget
            )
            await self._repositories.ceilings.add_scope_ceiling_if_absent(
                scope_type=SCOPE_API_TOKEN, scope_id=key_id, budget_id=budget_id, period_start=None, period_end=None
            )

    async def list_deployment_budgets(self, organization_id: uuid.UUID, *, skip: int, limit: int) -> list[Budget]:
        """A page of the budgets the deployment owns and the operator's organization owns."""
        async with self._uow:
            return await self._budgets.list_in_reach_of(organization_id, skip=skip, limit=limit)

    async def get_deployment_budget(self, budget_id: str, organization_id: uuid.UUID) -> Budget | None:
        """The budget with this ID when the deployment or the operator's organization owns it."""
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
        """A page of the ceilings on scopes inside the operator's organization, each with the budget it names."""
        async with self._uow:
            scopes = await self._scopes.get_scope_ids_in(organization_id)
            return await self._repositories.ceilings.list_in_scopes(
                scopes, skip=skip, limit=limit, scope_type=scope_type, scope_id=scope_id
            )

    async def get_deployment_ceiling_response(
        self, ceiling_id: str, organization_id: uuid.UUID
    ) -> ScopedBudgetResponse | None:
        """The ceiling with this ID, when its scope is inside the operator's organization."""
        async with self._uow:
            ceiling = await self._ceiling_in_reach(ceiling_id, organization_id)
            if ceiling is None:
                return None
            budget = await self._budgets.get(ceiling.budget_id)
            if budget is None:  # pragma: no cover - RESTRICT keeps the budget alive
                raise OrganizationBudgetNotFoundError(ceiling.budget_id)
            return ScopedBudgetResponse.from_model(ceiling, budget)

    async def create_deployment_ceiling(
        self, organization_id: uuid.UUID, request: CreateScopedBudgetRequest
    ) -> ScopedBudgetResponse:
        """Create a ceiling on a scope inside the operator's organization.

        The lock, both checks and the insert share one block, so a workspace
        deletion cannot commit between the check and the insert. Answers 404
        rather than creating a ceiling that can never bind, or one another tenant
        can move by editing the budget it names.
        """
        async with self._uow:
            await lock_workspace_for_scope(self._organizations, request.scope_type, request.scope_id)
            await self._require_scope_in_organization(request.scope_type, request.scope_id, organization_id)
            budget = await self._require_reachable_budget(request.budget_id, organization_id)
            # The window opens now rather than on first spend, so a period-limited
            # ceiling has a defined end before any request has arrived. An aligned
            # one opens on the boundary it is already past, so its first period is
            # the remainder of the calendar period it was created in rather than a
            # full one starting now. The cadence is the budget's, which is the
            # whole point of naming one.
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
        """Relabel a ceiling, or point it at a budget the caller may reach, in one block.

        The scope and the provider narrowing are not editable: changing either
        would move the ceiling to a different identity while carrying its spend,
        which is a delete and a create, not an update.
        """
        async with self._uow:
            ceiling = await self._ceiling_in_reach(ceiling_id, organization_id)
            if ceiling is None:
                return None
            budget = await self._budgets.get(ceiling.budget_id)
            if budget is None:  # pragma: no cover - RESTRICT keeps the budget alive
                raise OrganizationBudgetNotFoundError(ceiling.budget_id)
            if request.budget_id is not None and request.budget_id != ceiling.budget_id:
                budget = await self._require_reachable_budget(request.budget_id, organization_id)
                ceiling.budget_id = budget.budget_id
                # Retiming restarts the window from now rather than re-deriving an
                # end from a ``period_start`` belonging to the old budget's cadence.
                # Spend already recorded stays: the ceiling is the same allowance,
                # held to a different figure from here on.
                ceiling.period_start, ceiling.period_end = _current_window(budget)
            # Tri-state on ``name`` only, keyed on ``model_fields_set`` rather than on
            # the value: omitting it leaves it alone, and an explicit null clears it
            # back to unnamed, which is a state ``POST`` can create.
            if "name" in request.model_fields_set:
                ceiling.name = request.name
            return ScopedBudgetResponse.from_model(ceiling, budget)

    async def delete_deployment_ceiling(self, organization_id: uuid.UUID, ceiling_id: str) -> bool:
        """Delete a ceiling whose scope is inside the operator's organization, reporting whether it existed."""
        async with self._uow:
            ceiling = await self._ceiling_in_reach(ceiling_id, organization_id)
            if ceiling is None:
                return False
            await self._repositories.ceilings.remove(ceiling)
        return True

    async def _ceiling_in_reach(self, ceiling_id: str, organization_id: uuid.UUID) -> ScopedBudget | None:
        """The ceiling with this ID when its scope sits in this organization."""
        scopes = await self._scopes.get_scope_ids_in(organization_id)
        return await self._repositories.ceilings.get_in_scopes(ceiling_id, scopes)

    async def _require_reachable_budget(self, budget_id: str, organization_id: uuid.UUID) -> Budget:
        """The budget a ceiling names, refused as not found when it is out of the caller's reach.

        In reach is the deployment's own, which belongs to no tenant, and one the
        caller's organization owns. Another organization's is refused, or an
        operator could hand a ceiling to a budget that tenant then edits or
        deletes, moving the cap of the organization the ceiling actually caps.
        """
        budget = await self._budgets.get_in_reach_of(budget_id, organization_id)
        if budget is None:
            raise OrganizationBudgetNotFoundError(budget_id)
        return budget

    async def _require_scope_in_organization(
        self, scope_type: ScopeType, scope_id: str, organization_id: uuid.UUID
    ) -> None:
        """Refuse a ceiling on a scope that resolves to nothing or into another organization.

        One answer for both, so another tenant's id cannot be told from one that
        was never created. A scope id is a bare uuid with nothing in it saying
        whose it is, which is why the write surface needs this as much as the read
        surface does.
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
        """Write the budgets and API keys config.yml declares over what is stored, in one transaction.

        Only an entry config.yml changed since a start last wrote it is written
        (each row keeps the digest of the entry last written over it), so a change
        made through the API, such as lowering a budget or deactivating a key, lasts
        until config.yml changes that entry. Each budget is created or replaced under its id. Each key is created or
        updated under its config name, with its secret, its end-user budgets and,
        when it names one, the ceiling that caps it. Nothing config.yml no longer
        declares is deleted; it only stops being marked as declared. Replicas that
        start at once each run this, and every insert yields to a row another one
        placed first.

        A new key lands in ``workspace_id``, which may be None only when no key is declared.

        A declared entry cannot make a key stop being a service key while its owner has a live end user, the same
        refusal the key's own update answers with.

        Raises:
            DeclaredAccessError: an entry cannot be applied. Nothing is written.
        """
        declared_keys = list(api_keys)
        async with self._uow:
            stored = await self._budgets.get_many(list(budgets))
            for budget_id, budget in budgets.items():
                digest = budget.declaration_digest()
                current = stored.get(budget_id)
                if current is not None and current.declared_digest == digest:
                    # Written by an earlier start and unchanged in config.yml since:
                    # what the API did to it since stands.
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
                    owner = await self._organizations.billing_user_id(key.user_id)
                    await self._refuse_declared_demotion(name, key, key.secret.get_secret_value())
                    key_id, written = await self._api_keys.apply_declared_key(
                        name,
                        key,
                        owner=owner,
                        declared_names=declared_keys,
                        end_user_budget_ids=listed,
                        workspace_id=workspace_id,
                        fingerprint=fingerprint,
                    )
                    # An unchanged entry leaves the ceiling too, so one repointed or
                    # removed through the API stays that way.
                    if written and key.ceiling is not None:
                        await attach_key_ceiling(self._repositories, key_id, key.ceiling)
                except TenancyError as exc:
                    raise DeclaredAccessError(f"api_keys.{name}", exc.message) from exc
            await self._api_keys.release_undeclared_keys(declared_keys)

    async def create_member_policy(
        self, *, user: User, workspace_id: uuid.UUID, request: WorkspaceMemberBudgetPolicyCreate
    ) -> WorkspaceMemberBudgetPolicyPublic:
        """Give every active member of a workspace a ceiling on one budget, now and whenever a member joins."""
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
        """Create a budget owned by the caller's organization.

        With ``growth``, the budget is reported as ``BUDGET_CREATED`` once it
        commits, and the organization's first as ``BUDGET_RULE_SET`` too.
        """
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
        """Cap one identity inside the caller's organization at one of its budgets."""
        async with self._uow:
            return await self._organization.create_ceiling(user=user, request=request)

    async def delete_deployment_budget(self, budget_id: str) -> None:
        """Delete a budget the deployment owns, with its reset history, unless something still names it.

        A key's default end-user budget counts as naming it; a key that only lists it loses it from the list.
        """
        async with self._uow:
            if keys := await self._api_keys.keys_defaulting_end_users_to(budget_id):
                raise DeploymentBudgetIsEndUserDefaultError(keys)
            await self._deployment.delete_budget(budget_id)
            await self._api_keys.forget_end_user_budget(budget_id)

    async def delete_member_policy(self, *, user: User, workspace_id: uuid.UUID, policy_id: str) -> None:
        """Stop handing a workspace's new members a ceiling. The ceilings already handed out stay."""
        async with self._uow:
            await self._member_policies.delete_policy(user=user, workspace_id=workspace_id, policy_id=policy_id)

    async def delete_organization_budget(self, *, user: User, budget_id: str) -> None:
        """Delete a budget the caller's organization owns, unless something still names it.

        A key's default end-user budget counts as naming it; a key that only lists it loses it from the list.
        """
        async with self._uow:
            await self._organization.delete_budget(
                user=user, budget_id=budget_id, keys_defaulting_to=self._api_keys.keys_defaulting_end_users_to
            )
            await self._api_keys.forget_end_user_budget(budget_id)

    async def delete_organization_ceiling(self, *, user: User, ceiling_id: str) -> None:
        """Remove a ceiling inside the caller's organization."""
        async with self._uow:
            await self._organization.delete_ceiling(user=user, ceiling_id=ceiling_id)

    async def list_member_policies(
        self, *, user: User, workspace_id: uuid.UUID, skip: int = 0, limit: int = 100
    ) -> WorkspaceMemberBudgetPoliciesPublic:
        """Return a page of a workspace's member budget policies."""
        async with self._uow:
            return await self._member_policies.list_policies(
                user=user, workspace_id=workspace_id, skip=skip, limit=limit
            )

    async def list_organization_budgets(
        self, *, user: User, skip: int = 0, limit: int = 100
    ) -> OrganizationBudgetsPublic:
        """Return a page of the caller's organization's budgets, with how many ceilings hold each."""
        async with self._uow:
            return await self._organization.list_budgets(user=user, skip=skip, limit=limit)

    async def list_organization_ceilings(
        self, *, user: User, skip: int = 0, limit: int = 100
    ) -> OrganizationScopedBudgetsPublic:
        """Return a page of the ceilings capping identities inside the caller's organization.

        A ceiling on a deployment budget is included, because it caps this organization's spend.
        """
        async with self._uow:
            return await self._organization.list_ceilings(user=user, skip=skip, limit=limit)

    async def list_own_ceilings(self, *, user: User) -> OwnSpendCeilingsPublic:
        """Return the ceilings on the caller's own memberships in their active organization, whatever their role."""
        async with self._uow:
            return await self._organization.list_own_ceilings(user=user)

    async def put_deployment_budget(self, budget_id: str, request: CreateBudgetRequest) -> tuple[BudgetResponse, bool]:
        """Create a deployment budget under an id the caller chose, or replace it; True when created."""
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
        """Return a key's end-user budget list, deduplicated, once it holds together with the default.

        Refuses a default off the list, and a budget an end user may not be capped at: an unknown one, or one owned by
        anyone but ``organization_id`` (the deployment when ``None``, for an operator's key).
        """
        listed, to_check = end_user_budget_list(
            budget_ids, default_id, check_default=check_default, check_list=check_list
        )
        if to_check:
            async with self._uow:
                await self._end_users.require_assignable_budgets(to_check, organization_id)
        return listed

    async def key_budget(self, api_key: APIKey, *, strategy: str | None) -> KeyBudgetPublic:
        """What a key may still spend, and every cap that decides it; none when no budget gates the key.

        A service key's end-user cap holds whether or not budgets do, so it is reported either way.
        """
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
        """How a successful answer the provider returned without usage settles, per ``policy``.

        The amount is the request's own estimate, priced from ``estimate_inputs`` here rather than read from
        a budget hold: a request holds nothing for a user with no per-user budget, only scoped ceilings, an
        exempt key, or a deployment that disables its budget strategy, and that zero is not what it cost.
        ``price_of`` is the request's rate lookup, so the amount is priced at the rate the candidate serves
        at, for the payer the request was admitted on. The output it prices is what ``estimate_inputs``
        bounds, the same figure admission held, so a declared ``max_tokens`` beyond what the model serves
        is not charged.
        """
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
                )
                if estimate_inputs is not None
                else None
            ),
            cache_write_ttl=estimate_inputs.cache_write_ttl if estimate_inputs is not None else None,
            facts=estimate_inputs.facts if estimate_inputs is not None else NO_FACTS,
        )

    async def minute_limits(self, user_id: str, *, strategy: str | None) -> BudgetMinuteLimits | None:
        """The user's own budget and its per-minute limits, or None when the user is on none or budgets are disabled."""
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
        """Hold ``handle`` on the ceilings of ``attempt``'s provider, at ``attempt``'s estimate, before it is sent.

        ``ceiling_instance`` names that provider where it is not ``attempt``'s own instance.

        A ceiling both providers have grows to that estimate when it holds less, because a fallback's hold only grows.
        A ceiling only ``attempt``'s provider has takes what the others then hold.
        A ceiling only the previous provider had gives its hold back, and all of it lands in one commit.
        ``estimate_inputs`` is the request's size, and ``price_of`` the rate it pays per model.

        Raises:
            ProviderSpendCeilingExceededError: a ceiling on ``attempt``'s provider alone has no room.
            SpendCeilingExceededError: a ceiling on every provider has no room.
        Either way ``handle`` holds what it held before.
        """
        move = await self._moves.plan(
            handle, attempt, estimate_inputs=estimate_inputs, price_of=price_of, ceiling_instance=ceiling_instance
        )
        if move is None:
            return
        try:
            async with self._uow:
                outcome = await self._moves.apply(handle, move)
        except DATABASE_ERRORS:
            if not await self._move_landed(handle, move):
                raise
            outcome = MoveOutcome()
        except asyncio.CancelledError:
            # The commit may have landed before the cancellation, and the handle must then name the new holds.
            if await asyncio.shield(self._move_landed(handle, move)):
                self._moves.retarget(handle, move)
            raise
        if outcome.refusal is not None:
            raise outcome.refusal
        if outcome.reclaimed:
            logger.warning(
                "Reservation %s was reclaimed as leaked before its fallback; its spend settles on the fallback's "
                "budgets. Raise budget_reservation_ttl_sec above the slowest request served.",
                handle.reservation_id,
            )
        self._moves.retarget(handle, move)

    async def resolve_end_user(
        self, *, api_key: APIKey, external_id: str, requested_budget_id: str | None = None
    ) -> ResolvedEndUser:
        """Return the end user a service key named, creating it on first use.

        A new end user starts on ``requested_budget_id``, which must be on the key's list, or else on the key's
        default. End users belong to the key's own user, so a key can only bill end users in its owner's scope.
        """
        async with self._uow:
            return await self._end_users.resolve(api_key, external_id, requested_budget_id)

    async def require_end_user_owner(self, *, api_key: APIKey) -> None:
        """Refuse a service key whose own user is blocked or deleted, so it manages none of its end users."""
        async with self._uow:
            await self._end_users.require_owner(api_key)

    async def refuse_demotion_with_live_end_users(self, key: APIKey) -> None:
        """Make ``key`` a plain key, or refuse while its owner has a live end user, holding both rows until this commits.

        Locking, counting and the write are one block, so the commit that releases the locks is the commit that writes
        the flag, and no end user is admitted between the count and the key losing what makes it one. The key's row is
        locked first and then its owner's, which admitting an end user holds, the same order account deletion takes
        them in. The stored row replaces ``key``, so the caller writes the rest of its fields from what the database
        holds under the lock. The flag is written here and not before the lock: the locked read replaces the row.

        Raises:
            ServiceKeyHasEndUsersError: the key's owner has a live end user.
        """
        async with self._uow:
            await self._api_keys.lock_key(key)
            await self._lock_owner_without_live_end_users(str(key.user_id) if key.user_id is not None else None)
            key.is_service_key = False

    async def _lock_owner_without_live_end_users(self, owner_user_id: str | None) -> None:
        """Lock a key owner's row and refuse it while it has a live end user.

        Raises:
            ServiceKeyHasEndUsersError: the owner has a live end user.
        """
        if owner_user_id is None:
            return
        await self._repositories.end_users.lock_owner(owner_user_id)
        if await self._repositories.end_users.has_live(owner_user_id):
            raise ServiceKeyHasEndUsersError

    async def _refuse_declared_demotion(self, config_name: str, spec: ApiKeyConfig, secret: str) -> None:
        """Refuse a declared entry that would make a stored service key a plain one while its owner has a live end user.

        The stored key is found as ``apply_declared_key`` finds it, under its config name or else by its secret, and
        that row's own owner is the one counted, not the entry's: an entry that drops ``user_id`` bills the key to the
        shared default, whose end users are the entry's to leave alone. The locks last until the caller's block
        commits, so a start and a request cannot each see a state the other is about to undo. An entry that leaves
        the key a service key, or describes a key not stored yet, has nothing to refuse.
        """
        if spec.is_service_key:
            return
        await self._lock_declared_demotion(
            await self._api_keys.declared_key(config_name) or await self._api_keys.declared_key_by_secret(secret)
        )

    async def _lock_declared_demotion(self, stored: APIKey | None) -> None:
        """Lock the stored row of a declared demotion and then its owner's, and refuse if that owner has a live user."""
        if stored is None or not stored.is_service_key:
            return
        # Joined to the start's own block: the locks it takes hold until the flag is written and that block commits.
        await self._api_keys.lock_key(stored)
        if stored.user_id is not None:
            await self._repositories.end_users.lock_owner(str(stored.user_id))
            if await self._repositories.end_users.has_live(str(stored.user_id)):
                raise ServiceKeyHasEndUsersError

    async def get_end_user(self, *, api_key: APIKey, external_id: str) -> EndUserPublic:
        """Return the end user of the key's owner that the service named ``external_id``."""
        async with self._uow:
            return await self._end_users.get(api_key, external_id)

    async def has_end_user(self, *, api_key: APIKey, user_id: str) -> bool:
        """Whether ``user_id`` is a live end user of the key's owner, found by the row's id."""
        async with self._uow:
            return await self._end_users.has(api_key, user_id)

    async def put_end_user(self, *, api_key: APIKey, external_id: str, budget_id: str) -> tuple[EndUserPublic, bool]:
        """Put an end user on a budget from the key's list, creating it first if needed; True when created."""
        async with self._uow:
            return await self._end_users.put(api_key, external_id, budget_id)

    async def update_end_user(
        self, *, api_key: APIKey, external_id: str, blocked: bool | None, budget_id: str | None
    ) -> EndUserPublic:
        """Block, unblock or move an end user of the key's owner."""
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
        """Return a page of the key owner's end users, oldest first; ``external_id`` narrows it to that one."""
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
        """Soft-delete these end users of the key's owner; returns how many were live and are now deleted."""
        async with self._uow:
            return await self._end_users.delete(api_key, user_ids)

    async def count_end_users(
        self, *, api_key: APIKey, external_id: str | None, budget_id: str | None, blocked: bool | None
    ) -> int:
        """Count the key owner's end users that ``list_end_users`` lists across every page."""
        async with self._uow:
            return await self._end_users.count(api_key, external_id=external_id, budget_id=budget_id, blocked=blocked)

    async def end_user_seats(self, *, api_key: APIKey) -> KeyEndUsersPublic:
        """How many end users the service key's ``max_end_users`` counts, and the cap itself."""
        async with self._uow:
            return await self._end_users.seats(api_key)

    async def list_end_user_budgets(self, *, api_key: APIKey) -> list[EndUserBudgetPublic]:
        """Return the budgets the key may put its end users on, with how many of its owner's end users each holds."""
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
        """Point a member budget policy at another budget, for members who join from now on."""
        async with self._uow:
            return await self._member_policies.update_policy(
                user=user, workspace_id=workspace_id, policy_id=policy_id, request=request
            )

    async def update_organization_budget(
        self, *, user: User, budget_id: str, request: OrganizationBudgetUpdate
    ) -> OrganizationBudgetPublic:
        """Change a budget the caller's organization owns, and hold every ceiling naming it to the new figure."""
        async with self._uow:
            return await self._organization.update_budget(user=user, budget_id=budget_id, request=request)

    async def update_organization_ceiling(
        self, *, user: User, ceiling_id: str, request: OrganizationScopedBudgetUpdate
    ) -> OrganizationScopedBudgetPublic:
        """Relabel a ceiling inside the caller's organization, or point it at another budget the organization owns."""
        async with self._uow:
            return await self._organization.update_ceiling(user=user, ceiling_id=ceiling_id, request=request)

    async def _move_landed(self, handle: ReservationHandle, move: ReservationMove) -> bool:
        """Report whether a move whose commit did not report success landed, or False when that cannot be told."""
        try:
            async with self._uow:
                return await self._moves.landed(handle, move)
        except DATABASE_ERRORS as exc:
            logger.error(
                "Could not tell whether the fallback holds of reservation %s committed; they are left as they are: %s",
                move.reservation_id,
                describe_database_error(exc),
            )
            return False


__all__ = ["BudgetService"]
