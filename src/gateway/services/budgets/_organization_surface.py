from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from gateway.exceptions import TenancyValidationError
from gateway.exceptions.budget_exceptions import (
    BudgetStillReferencedError,
    OrganizationBudgetHeldElsewhereError,
    OrganizationBudgetInUseError,
    OrganizationBudgetIsEndUserDefaultError,
    OrganizationBudgetNotFoundError,
    OrganizationScopedBudgetAlreadyExistsError,
    OrganizationScopedBudgetNotFoundError,
    OrganizationScopeNotFoundError,
    SpendCeilingAlreadyExistsError,
)
from gateway.models.budgets import SCOPE_TYPES, Budget, ScopedBudget
from gateway.models.money import to_usd_or_none
from gateway.models.tenancy import Organization, User
from gateway.repositories.budgets import BudgetRepositories, ScopeIdSets
from gateway.schemas.budgets import (
    OrganizationBudgetCreate,
    OrganizationBudgetPublic,
    OrganizationBudgetsPublic,
    OrganizationBudgetUpdate,
    OrganizationScopedBudgetCreate,
    OrganizationScopedBudgetPublic,
    OrganizationScopedBudgetsPublic,
    OrganizationScopedBudgetUpdate,
    OwnSpendCeilingPublic,
    OwnSpendCeilingsPublic,
)
from gateway.services.budgets._periods import period_window
from gateway.services.budgets._retiming import cadence_of
from gateway.services.budgets._scopes import ScopeOwnership, lock_workspace_for_scope
from gateway.services.tenancy.organization_service import OrganizationService

_MAX_LIST_LIMIT = 1000


def _require_single_period_source(duration: int | None, alignment: str | None) -> None:
    if duration is not None and alignment is not None:
        raise TenancyValidationError("A budget resets on budget_duration_sec or on reset_alignment, not both")


def _current_window(budget: Budget) -> tuple[datetime | None, datetime | None]:
    """An aligned budget opens on the current calendar boundary, so the first period is a partial
    one.
    """
    window = period_window(datetime.now(UTC), duration=budget.budget_duration_sec, alignment=budget.reset_alignment)
    return window if window is not None else (None, None)


class _OrganizationSurface:
    def __init__(
        self,
        repositories: BudgetRepositories,
        scopes: ScopeOwnership,
        organizations: OrganizationService,
    ) -> None:
        self._repositories = repositories
        self._scopes = scopes
        self._organizations = organizations

    async def _get_managed_organization(self, user: User) -> Organization:
        organization = await self._organizations.get_active_organization_for_user(user)
        await self._organizations.require_active_organization_management_access(user=user, organization=organization)
        return organization

    async def _require_no_existing_ceiling(self, request: OrganizationScopedBudgetCreate) -> None:
        if await self._repositories.ceilings.has_ceiling(request.scope_type, request.scope_id, request.provider_key_id):
            raise OrganizationScopedBudgetAlreadyExistsError(request.scope_type)

    async def _require_own_budget(self, *, organization: Organization, budget_id: str) -> Budget:
        budget = await self._repositories.budgets.get_by_id_and_organization(budget_id, organization.id)
        if budget is None:
            raise OrganizationBudgetNotFoundError(budget_id)
        return budget

    async def _require_own_ceiling(self, *, organization: Organization, ceiling_id: str) -> ScopedBudget:
        ceiling = await self._repositories.ceilings.get(ceiling_id)
        if ceiling is None:
            raise OrganizationScopedBudgetNotFoundError(ceiling_id)
        if ceiling.scope_type not in SCOPE_TYPES:
            raise OrganizationScopedBudgetNotFoundError(ceiling_id)
        owner = await self._scopes.get_organization_id_for(ceiling.scope_type, ceiling.scope_id)
        if owner != organization.id:
            raise OrganizationScopedBudgetNotFoundError(ceiling_id)
        return ceiling

    async def _require_scope_in_organization(
        self,
        *,
        organization: Organization,
        scope_type: str,
        scope_id: str,
    ) -> None:
        if scope_type not in SCOPE_TYPES:
            raise TenancyValidationError(f"Unknown scope type: {scope_type}")
        owner = await self._scopes.get_organization_id_for(scope_type, scope_id)
        if owner != organization.id:
            raise OrganizationScopeNotFoundError(scope_type, scope_id)

    async def create_budget(self, *, user: User, request: OrganizationBudgetCreate) -> OrganizationBudgetPublic:
        organization = await self._get_managed_organization(user)
        _require_single_period_source(request.budget_duration_sec, request.reset_alignment)
        budget = await self._repositories.budgets.add(
            Budget(
                organization_id=organization.id,
                name=request.name,
                max_budget=to_usd_or_none(request.max_budget),
                token_limit=request.token_limit,
                request_limit=request.request_limit,
                budget_duration_sec=request.budget_duration_sec,
                reset_alignment=request.reset_alignment,
            )
        )
        return OrganizationBudgetPublic.from_model(budget, organization_id=organization.id, ceiling_count=0)

    async def create_ceiling(
        self,
        *,
        user: User,
        request: OrganizationScopedBudgetCreate,
    ) -> OrganizationScopedBudgetPublic:
        organization = await self._get_managed_organization(user)
        # Checked here as well as below, because the lock between them answers an
        # unknown scope type with an assertion rather than a validation error.
        if request.scope_type not in SCOPE_TYPES:
            raise TenancyValidationError(f"Unknown scope type: {request.scope_type}")
        # The lock precedes the check, so a concurrent workspace deletion cannot
        # commit between the check and the insert.
        await lock_workspace_for_scope(self._organizations, request.scope_type, request.scope_id)
        await self._require_scope_in_organization(
            organization=organization,
            scope_type=request.scope_type,
            scope_id=request.scope_id,
        )
        budget = await self._require_own_budget(organization=organization, budget_id=request.budget_id)
        await self._require_no_existing_ceiling(request)
        period_start, period_end = _current_window(budget)
        try:
            ceiling = await self._repositories.ceilings.add(
                ScopedBudget(
                    scope_type=request.scope_type,
                    scope_id=request.scope_id,
                    provider_key_id=request.provider_key_id,
                    budget_id=budget.budget_id,
                    name=request.name,
                    period_start=period_start,
                    period_end=period_end,
                )
            )
        except SpendCeilingAlreadyExistsError:
            raise OrganizationScopedBudgetAlreadyExistsError(request.scope_type) from None
        return OrganizationScopedBudgetPublic.from_model(ceiling, budget, organization_id=organization.id)

    async def delete_budget(
        self, *, user: User, budget_id: str, keys_defaulting_to: Callable[[str], Awaitable[list[str]]]
    ) -> None:
        organization = await self._get_managed_organization(user)
        budget = await self._require_own_budget(organization=organization, budget_id=budget_id)
        ceilings = await self._repositories.ceilings.count_for_budget(budget.budget_id)
        defaults = await self._repositories.member_policies.count_for_budget(budget.budget_id)
        if ceilings or defaults:
            raise OrganizationBudgetInUseError(budget.budget_id, ceilings=ceilings, defaults=defaults)
        if keys := await keys_defaulting_to(budget.budget_id):
            raise OrganizationBudgetIsEndUserDefaultError(keys)
        if await self._repositories.budgets.count_users_for_budget(budget.budget_id):
            raise OrganizationBudgetHeldElsewhereError(budget.budget_id)
        await self._repositories.budgets.remove_reset_logs(budget.budget_id)
        try:
            await self._repositories.budgets.remove(budget)
        except BudgetStillReferencedError:
            raise OrganizationBudgetHeldElsewhereError(budget_id) from None

    async def delete_ceiling(self, *, user: User, ceiling_id: str) -> None:
        organization = await self._get_managed_organization(user)
        ceiling = await self._require_own_ceiling(organization=organization, ceiling_id=ceiling_id)
        await self._repositories.ceilings.remove(ceiling)

    async def list_budgets(self, *, user: User, skip: int, limit: int) -> OrganizationBudgetsPublic:
        organization = await self._get_managed_organization(user)
        limit = min(limit, _MAX_LIST_LIMIT)
        count = await self._repositories.budgets.count_by_organization(organization.id)
        budgets = await self._repositories.budgets.list_by_organization(organization.id, skip=skip, limit=limit)
        held = await self._repositories.ceilings.count_for_budgets([budget.budget_id for budget in budgets])
        return OrganizationBudgetsPublic(
            data=[
                OrganizationBudgetPublic.from_model(
                    budget,
                    organization_id=organization.id,
                    ceiling_count=held.get(budget.budget_id, 0),
                )
                for budget in budgets
            ],
            count=count,
        )

    async def list_ceilings(self, *, user: User, skip: int, limit: int) -> OrganizationScopedBudgetsPublic:
        organization = await self._get_managed_organization(user)
        limit = min(limit, _MAX_LIST_LIMIT)
        scopes = await self._scopes.get_scope_ids_in(organization.id)
        count = await self._repositories.ceilings.count_in_scopes(scopes)
        rows = await self._repositories.ceilings.list_in_scopes(scopes, skip=skip, limit=limit)
        return OrganizationScopedBudgetsPublic(
            data=[
                OrganizationScopedBudgetPublic.from_model(ceiling, budget, organization_id=organization.id)
                for ceiling, budget in rows
            ],
            count=count,
        )

    async def list_own_ceilings(self, *, user: User) -> OwnSpendCeilingsPublic:
        organization = await self._organizations.get_active_organization_for_user(user)
        organization_member_id, workspace_member_ids = await self._organizations.get_own_membership_ids(
            user=user, organization=organization
        )
        scopes = ScopeIdSets(
            organization_ids=(),
            workspace_ids=(),
            organization_member_ids=(str(organization_member_id),),
            workspace_member_ids=tuple(str(value) for value in workspace_member_ids),
            api_key_ids=(),
        )
        count = await self._repositories.ceilings.count_in_scopes(scopes)
        rows = await self._repositories.ceilings.list_in_scopes(scopes, skip=0, limit=_MAX_LIST_LIMIT)
        return OwnSpendCeilingsPublic(
            data=[OwnSpendCeilingPublic.from_model(ceiling, budget) for ceiling, budget in rows],
            count=count,
        )

    async def update_budget(
        self,
        *,
        user: User,
        budget_id: str,
        request: OrganizationBudgetUpdate,
    ) -> OrganizationBudgetPublic:
        organization = await self._get_managed_organization(user)
        budget = await self._require_own_budget(organization=organization, budget_id=budget_id)
        cadence_before = cadence_of(budget.budget_duration_sec, budget.reset_alignment)
        changes: dict[str, Any] = request.model_dump(exclude_unset=True)
        if "max_budget" in changes:
            changes["max_budget"] = to_usd_or_none(changes["max_budget"])
        # The resulting pair is what the CHECK constraint refuses, and neither submitted field alone looks wrong.
        _require_single_period_source(
            changes.get("budget_duration_sec", budget.budget_duration_sec),
            changes.get("reset_alignment", budget.reset_alignment),
        )
        budget = await self._repositories.budgets.update(budget, changes)
        if cadence_of(budget.budget_duration_sec, budget.reset_alignment) != cadence_before:
            period_start, period_end = _current_window(budget)
            await self._repositories.budgets.retime_users_for_budget(
                budget.budget_id, budget_started_at=period_start, next_budget_reset_at=period_end
            )
            await self._repositories.ceilings.retime_for_budget(
                budget.budget_id, period_start=period_start, period_end=period_end
            )
        return OrganizationBudgetPublic.from_model(
            budget,
            organization_id=organization.id,
            ceiling_count=await self._repositories.ceilings.count_for_budget(budget.budget_id),
        )

    async def update_ceiling(
        self,
        *,
        user: User,
        ceiling_id: str,
        request: OrganizationScopedBudgetUpdate,
    ) -> OrganizationScopedBudgetPublic:
        organization = await self._get_managed_organization(user)
        ceiling = await self._require_own_ceiling(organization=organization, ceiling_id=ceiling_id)
        budget = await self._repositories.budgets.get(ceiling.budget_id)
        if budget is None:
            raise OrganizationScopedBudgetNotFoundError(ceiling_id)
        changes: dict[str, Any] = {}
        if "name" in request.model_fields_set:
            changes["name"] = request.name
        if request.budget_id is not None and request.budget_id != ceiling.budget_id:
            budget = await self._require_own_budget(organization=organization, budget_id=request.budget_id)
            changes["budget_id"] = budget.budget_id
            changes["period_start"], changes["period_end"] = _current_window(budget)
        ceiling = await self._repositories.ceilings.update(ceiling, changes)
        return OrganizationScopedBudgetPublic.from_model(ceiling, budget, organization_id=organization.id)
