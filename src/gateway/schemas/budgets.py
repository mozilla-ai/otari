"""Request and response models of the budgets domain.

Requests type the closed vocabularies.
Responses echo the stored string, so a row that holds an unknown value still reads.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, Field

from gateway.models.budgets import (
    BUDGET_ID_PATTERN,
    MAX_COUNT_LIMIT,
    MAX_MINUTE_LIMIT,
    Budget,
    BudgetResetLog,
    ResetAlignment,
    ScopedBudget,
    ScopeType,
    WorkspaceBudgetDefault,
)
from gateway.models.money import MAX_USD_LIMIT, as_float
from gateway.models.users import User

_PERIOD_DESCRIPTION = "Seconds between resets, counted from the last one. Mutually exclusive with reset_alignment"
_ALIGNMENT_DESCRIPTION = (
    "Reset on a UTC calendar boundary instead of a fixed number of seconds, which is the only way "
    "to express a calendar month. Mutually exclusive with budget_duration_sec"
)

# A blank value matches no provider instance, so a ceiling that stored one would never bind.
_ProviderKeyId = Annotated[str, Field(min_length=1, max_length=255, pattern=r"^\S+$")]


class CreateBudgetRequest(BaseModel):
    """Request model for creating a new budget."""

    name: str | None = Field(default=None, description="Admin-facing label for the budget")
    max_budget: float | None = Field(default=None, ge=0, le=MAX_USD_LIMIT, description="Maximum spending limit")
    token_limit: int | None = Field(
        default=None,
        ge=0,
        le=MAX_COUNT_LIMIT,
        description="Maximum tokens over the period. Independent of max_budget; null is unlimited",
    )
    request_limit: int | None = Field(
        default=None,
        ge=0,
        le=MAX_COUNT_LIMIT,
        description="Maximum requests over the period. Independent of max_budget; null is unlimited",
    )
    rpm_limit: int | None = Field(
        default=None,
        ge=1,
        le=MAX_MINUTE_LIMIT,
        description="Requests per minute for each user on this budget, across replicas; null is unlimited",
    )
    tpm_limit: int | None = Field(
        default=None,
        ge=1,
        le=MAX_MINUTE_LIMIT,
        description=(
            "Tokens per minute for each user on this budget, counted on what requests used: a request is "
            "admitted while the user's minute is under the limit. Null is unlimited"
        ),
    )
    budget_duration_sec: int | None = Field(
        default=None, gt=0, description="Budget duration in seconds (e.g., 86400 for daily, 604800 for weekly)"
    )
    reset_alignment: ResetAlignment | None = Field(
        default=None,
        description=_ALIGNMENT_DESCRIPTION,
    )


class BudgetResponse(BaseModel):
    """Response model for budget information.

    ``max_budget``, ``token_limit`` and ``request_limit`` are the per-user
    ceilings, each independent and each unlimited when null, and multiple users
    can share one budget, so the usage rollup is an aggregate over the users
    assigned to this budget: how many there are and their combined ``spend`` /
    ``reserved``.
    Assigning users to a budget is done through the users API (dashboard support
    lands with user management), so a fresh gateway reports zeros here.
    """

    budget_id: str
    # None is the deployment's own budget, and a value is the organization that owns it.
    organization_id: uuid.UUID | None
    name: str | None
    max_budget: float | None
    token_limit: int | None
    request_limit: int | None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    budget_duration_sec: int | None
    reset_alignment: str | None
    origin: str | None = Field(
        default=None,
        description=(
            "'config' while config.yml declares this budget, in which case a start writes the declared "
            "values back over any change made through the API when the budget's entry in config.yml "
            "changed, and once on the first start after upgrading to a version that tracks this; "
            "null otherwise"
        ),
    )
    created_at: str
    updated_at: str
    user_count: int = 0
    total_spend: float = 0.0
    total_reserved: float = 0.0

    @classmethod
    def from_model(
        cls,
        budget: Budget,
        *,
        user_count: int = 0,
        total_spend: float = 0.0,
        total_reserved: float = 0.0,
    ) -> BudgetResponse:
        """Create a BudgetResponse from a Budget ORM model and its usage rollup."""
        return cls(
            budget_id=budget.budget_id,
            organization_id=budget.organization_id,
            name=budget.name,
            max_budget=as_float(budget.max_budget),
            token_limit=budget.token_limit,
            request_limit=budget.request_limit,
            rpm_limit=budget.rpm_limit,
            tpm_limit=budget.tpm_limit,
            budget_duration_sec=budget.budget_duration_sec,
            reset_alignment=budget.reset_alignment,
            origin=budget.origin,
            created_at=budget.created_at.isoformat(),
            updated_at=budget.updated_at.isoformat(),
            user_count=user_count,
            total_spend=total_spend,
            total_reserved=total_reserved,
        )


class UpdateBudgetRequest(BaseModel):
    """Request model for updating a budget."""

    name: str | None = Field(default=None)
    max_budget: float | None = Field(default=None, ge=0, le=MAX_USD_LIMIT)
    token_limit: int | None = Field(
        default=None,
        ge=0,
        le=MAX_COUNT_LIMIT,
        description="Maximum tokens over the period. Independent of max_budget; null is unlimited",
    )
    request_limit: int | None = Field(
        default=None,
        ge=0,
        le=MAX_COUNT_LIMIT,
        description="Maximum requests over the period. Independent of max_budget; null is unlimited",
    )
    rpm_limit: int | None = Field(
        default=None,
        ge=1,
        le=MAX_MINUTE_LIMIT,
        description="Requests per minute for each user on this budget, across replicas; null is unlimited",
    )
    tpm_limit: int | None = Field(
        default=None,
        ge=1,
        le=MAX_MINUTE_LIMIT,
        description=(
            "Tokens per minute for each user on this budget, counted on what requests used: a request is "
            "admitted while the user's minute is under the limit. Null is unlimited"
        ),
    )
    budget_duration_sec: int | None = Field(default=None, gt=0)
    reset_alignment: ResetAlignment | None = Field(default=None)


class EndUsersDeleted(BaseModel):
    """How many end users a delete removed."""

    deleted: int = Field(description="End users deleted by this call. A page as full as the limit may leave more.")


class EndUserPublic(BaseModel):
    """An end user of a service key, addressed by the id the service named it by."""

    user_id: str
    external_id: str
    owner_user_id: str
    budget_id: str | None
    blocked: bool
    spend: float
    reserved: float
    current_tokens: int
    current_requests: int
    budget_started_at: str | None
    next_budget_reset_at: str | None
    created_at: str

    @classmethod
    def from_model(cls, user: User) -> EndUserPublic:
        return cls(
            user_id=user.user_id,
            external_id=user.external_id or "",
            owner_user_id=user.parent_user_id or "",
            budget_id=user.budget_id,
            blocked=bool(user.blocked),
            spend=float(user.spend),
            reserved=float(user.reserved),
            current_tokens=user.current_tokens,
            current_requests=user.current_requests,
            budget_started_at=user.budget_started_at.isoformat() if user.budget_started_at else None,
            next_budget_reset_at=user.next_budget_reset_at.isoformat() if user.next_budget_reset_at else None,
            created_at=user.created_at.isoformat(),
        )


class EndUserPut(BaseModel):
    """Create an end user ahead of its first request, or move one, onto a budget on the key's list."""

    budget_id: str = Field(min_length=1, description="A budget on the key's end_user_budget_ids")


class EndUserUpdate(BaseModel):
    """Block, unblock or move an end user. An omitted field is left as it is."""

    blocked: bool | None = Field(default=None, description="Whether the end user is refused")
    budget_id: str | None = Field(
        default=None, min_length=1, description="A budget on the key's end_user_budget_ids to move the end user to"
    )


class EndUserBudgetPublic(BaseModel):
    """A budget a service key may put its end users on, and how many of them are on it."""

    budget_id: str
    name: str | None = None
    max_budget: float | None = Field(default=None, description="Dollars each end user may spend over the period")
    token_limit: int | None = None
    request_limit: int | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    budget_duration_sec: int | None = None
    reset_alignment: str | None = None
    is_default: bool = Field(description="Whether a new end user starts here when its request names no budget")
    end_user_count: int = Field(description="End users of the key's user on this budget, blocked ones included")
    blocked_end_user_count: int

    @classmethod
    def from_model(
        cls,
        budget_id: str,
        budget: Budget | None,
        *,
        is_default: bool,
        end_user_count: int,
        blocked_end_user_count: int,
    ) -> EndUserBudgetPublic:
        """The entry for ``budget_id``, with no name or limits when the budget was deleted after the key was read."""
        entry = cls(
            budget_id=budget_id,
            is_default=is_default,
            end_user_count=end_user_count,
            blocked_end_user_count=blocked_end_user_count,
        )
        if budget is None:
            return entry
        return entry.model_copy(
            update={
                "name": budget.name,
                "max_budget": as_float(budget.max_budget),
                "token_limit": budget.token_limit,
                "request_limit": budget.request_limit,
                "rpm_limit": budget.rpm_limit,
                "tpm_limit": budget.tpm_limit,
                "budget_duration_sec": budget.budget_duration_sec,
                "reset_alignment": budget.reset_alignment,
            }
        )


class BudgetResetLogResponse(BaseModel):
    """Response model for one budget reset event (per user)."""

    id: int
    user_id: str | None
    budget_id: str
    previous_spend: float
    reset_at: str
    next_reset_at: str | None

    @classmethod
    def from_model(cls, log: BudgetResetLog) -> BudgetResetLogResponse:
        return cls(
            id=log.id,
            user_id=log.user_id,
            budget_id=log.budget_id,
            previous_spend=float(log.previous_spend),
            reset_at=log.reset_at.isoformat(),
            next_reset_at=log.next_reset_at.isoformat() if log.next_reset_at else None,
        )


class CreateScopedBudgetRequest(BaseModel):
    """Request model for creating a scoped budget."""

    scope_type: ScopeType = Field(description="Which kind of identity this ceiling caps")
    scope_id: str = Field(
        min_length=1,
        max_length=255,
        description="Id of the capped identity: an organization, workspace, membership row, or API key",
    )
    provider_key_id: _ProviderKeyId | None = Field(
        default=None,
        description=(
            "Narrow the cap to one provider instance; omit or null to cap spend across every provider. "
            "A blank value would store a ceiling that never binds, so it is refused; this does not check "
            "that the value names a configured provider instance"
        ),
    )
    budget_id: str = Field(
        min_length=1,
        max_length=255,
        description="The budget this ceiling enforces; its limit and period are read through it",
    )
    name: str | None = Field(default=None, max_length=200, description="Admin-facing label for this ceiling")


class ScopedBudgetChanges(BaseModel):
    """The two editable fields of a scoped ceiling: the budget it enforces and its label."""

    budget_id: str | None = Field(default=None, min_length=1, max_length=255)
    name: str | None = Field(default=None, max_length=200)


class UpdateScopedBudgetRequest(ScopedBudgetChanges):
    """Request model for updating a scoped budget."""


class ScopedBudgetFigures(BaseModel):
    """One scoped ceiling: its identity, its live counters, and the limits and period of its budget."""

    id: str
    scope_type: str
    scope_id: str
    provider_key_id: str | None
    budget_id: str
    name: str | None
    max_budget: float | None
    current_spend: float
    reserved_spend: float
    token_limit: int | None
    current_tokens: int
    reserved_tokens: int
    request_limit: int | None
    current_requests: int
    reserved_requests: int
    budget_duration_sec: int | None
    reset_alignment: str | None
    period_start: str | None
    period_end: str | None
    created_at: str
    updated_at: str

    @staticmethod
    def _figures_of(ceiling: ScopedBudget, budget: Budget) -> dict[str, Any]:
        """Return the value of every field here, read from a ceiling and the budget it names."""
        return {
            "id": ceiling.id,
            "scope_type": ceiling.scope_type,
            "scope_id": ceiling.scope_id,
            "provider_key_id": ceiling.provider_key_id,
            "budget_id": ceiling.budget_id,
            "name": ceiling.name,
            "max_budget": as_float(budget.max_budget),
            "current_spend": float(ceiling.current_spend),
            "reserved_spend": float(ceiling.reserved_spend),
            "token_limit": budget.token_limit,
            "current_tokens": ceiling.current_tokens,
            "reserved_tokens": ceiling.reserved_tokens,
            "request_limit": budget.request_limit,
            "current_requests": ceiling.current_requests,
            "reserved_requests": ceiling.reserved_requests,
            "budget_duration_sec": budget.budget_duration_sec,
            "reset_alignment": budget.reset_alignment,
            "period_start": ceiling.period_start.isoformat() if ceiling.period_start else None,
            "period_end": ceiling.period_end.isoformat() if ceiling.period_end else None,
            "created_at": ceiling.created_at.isoformat(),
            "updated_at": ceiling.updated_at.isoformat(),
        }


class ScopedBudgetResponse(ScopedBudgetFigures):
    """One scoped ceiling and its live counters.

    Unlike ``/api/v1/budgets``, the counters are the row's own: a scoped ceiling is
    enforced against ``current_spend + reserved_spend``, so there is no rollup
    over users to compute.

    Every limit, along with ``budget_duration_sec`` and ``reset_alignment``, is
    read off the budget rather than stored here, and carried on the wire so a
    caller can render a ceiling without fetching every budget to resolve one id.
    """

    @classmethod
    def from_model(cls, ceiling: ScopedBudget, budget: Budget) -> ScopedBudgetResponse:
        """Create a ScopedBudgetResponse from a ceiling and the budget it names."""
        return cls(**cls._figures_of(ceiling, budget))


class OrganizationBudgetRates(BaseModel):
    """The figures and the period a budget holds, shared by the create and update bodies."""

    name: str | None = Field(default=None, max_length=200, description="Admin-facing label for the budget")
    max_budget: float | None = Field(
        default=None,
        ge=0,
        le=MAX_USD_LIMIT,
        description="Maximum spend in USD over one period; null caps nothing",
    )
    token_limit: int | None = Field(
        default=None,
        ge=0,
        le=MAX_COUNT_LIMIT,
        description="Maximum tokens over one period; null caps nothing. Independent of max_budget",
    )
    request_limit: int | None = Field(
        default=None,
        ge=0,
        le=MAX_COUNT_LIMIT,
        description="Maximum requests over one period; null caps nothing. Independent of max_budget",
    )
    budget_duration_sec: int | None = Field(default=None, gt=0, description=_PERIOD_DESCRIPTION)
    reset_alignment: ResetAlignment | None = Field(default=None, description=_ALIGNMENT_DESCRIPTION)


class OrganizationBudgetCreate(OrganizationBudgetRates):
    """Create one budget owned by the caller's organization."""


class OrganizationBudgetUpdate(OrganizationBudgetRates):
    """Replace a budget's label, figure and period.

    Every field is optional and keyed on ``model_fields_set``, matching
    the deployment-wide budget update's own: an *omitted* field is left alone, and an
    explicit null clears it, so sending ``max_budget: null`` takes a budget back
    to uncapped, which is what the dashboard's dialog does. The period pair is
    still mutually exclusive, and setting one does not clear the other, which is
    why :func:`_require_single_period_source` re-checks the *resulting* pair
    rather than the submitted one.
    """


class OrganizationBudgetPublic(BaseModel):
    """One of the organization's budgets, and how much of its own config names it.

    Carries no spend rollup. ``BudgetResponse`` on the deployment surface sums
    ``users.spend`` over the gateway's ``users`` table, which is deployment-wide
    and has no tenancy column, so the same figure here would be a cross-tenant
    read. What an organization's own spend is, is a question for Usage.

    ``ceiling_count`` is the organization-relevant fact instead: how many of its
    ceilings this budget currently holds, which is what makes a delete refuse.
    """

    budget_id: str
    organization_id: uuid.UUID
    name: str | None
    max_budget: float | None
    token_limit: int | None
    request_limit: int | None
    budget_duration_sec: int | None
    reset_alignment: str | None
    ceiling_count: int
    created_at: str
    updated_at: str

    @classmethod
    def from_model(
        cls,
        budget: Budget,
        *,
        organization_id: uuid.UUID,
        ceiling_count: int,
    ) -> OrganizationBudgetPublic:
        """Build the public form of a budget that the given organization owns.

        Raises:
            ValueError: The budget belongs to another owner, or to the deployment.
        """
        if budget.organization_id != organization_id:
            raise ValueError("The budget does not belong to this organization")
        return cls(
            budget_id=budget.budget_id,
            organization_id=organization_id,
            name=budget.name,
            max_budget=as_float(budget.max_budget),
            token_limit=budget.token_limit,
            request_limit=budget.request_limit,
            budget_duration_sec=budget.budget_duration_sec,
            reset_alignment=budget.reset_alignment,
            ceiling_count=ceiling_count,
            created_at=budget.created_at.isoformat(),
            updated_at=budget.updated_at.isoformat(),
        )


class OrganizationBudgetsPublic(BaseModel):
    data: list[OrganizationBudgetPublic]
    count: int


class OrganizationScopedBudgetCreate(BaseModel):
    """Attach one of the organization's budgets to a scope inside it."""

    scope_type: ScopeType = Field(description="Which kind of identity this ceiling caps")
    scope_id: str = Field(
        min_length=1,
        max_length=255,
        description=(
            "Id of the capped identity: this organization, one of its workspaces, "
            "a membership in either, or an API key in one"
        ),
    )
    provider_key_id: _ProviderKeyId | None = Field(
        default=None,
        description=(
            "Narrow the cap to one provider instance; omit or null to cap spend across every provider. "
            "A blank value would store a ceiling that never binds, so it is refused; this does not check "
            "that the value names a configured provider instance"
        ),
    )
    budget_id: str = Field(
        min_length=1,
        max_length=255,
        description="The budget this ceiling enforces, which must be one this organization owns",
    )
    name: str | None = Field(default=None, max_length=200, description="Admin-facing label for this ceiling")


class OrganizationScopedBudgetUpdate(ScopedBudgetChanges):
    """Relabel a ceiling, or point it at a different budget of this organization's.

    The scope and the provider narrowing are not editable, for the reason
    the deployment-wide ceiling update gives: changing either moves the ceiling to
    a different identity while carrying its spend, which is a delete and a
    create, not an update.
    """


class OrganizationScopedBudgetPublic(ScopedBudgetFigures):
    """One ceiling inside the organization, and the figures it enforces.

    The limit and the period are read through the budget rather than stored here,
    and carried on the wire so a page can render a ceiling without fetching every
    budget to resolve one id. Same reasoning as ``ScopedBudgetResponse``, whose
    shape this deliberately mirrors.
    """

    # This is False when the ceiling's budget belongs to another owner, so its figure cannot change here.
    manageable: bool

    @classmethod
    def from_model(
        cls,
        ceiling: ScopedBudget,
        budget: Budget,
        *,
        organization_id: uuid.UUID,
    ) -> OrganizationScopedBudgetPublic:
        return cls(**cls._figures_of(ceiling, budget), manageable=budget.organization_id == organization_id)


class OrganizationScopedBudgetsPublic(BaseModel):
    data: list[OrganizationScopedBudgetPublic]
    count: int


class OwnSpendCeilingPublic(BaseModel):
    """A ceiling on the caller themselves, as they may read it whatever their role.

    The figures an owner's list carries, less the ceiling's label, which is written for the
    people who manage limits, and less ``manageable``, which answers a question only they ask.
    ``budget_id`` stays so a member can tell their own ceiling from their workspace's default,
    as the roster already lets them.
    """

    id: str
    scope_type: str
    scope_id: str
    provider_key_id: str | None
    budget_id: str
    max_budget: float | None
    current_spend: float
    reserved_spend: float
    token_limit: int | None
    current_tokens: int
    reserved_tokens: int
    request_limit: int | None
    current_requests: int
    reserved_requests: int
    budget_duration_sec: int | None
    reset_alignment: str | None
    period_start: str | None
    period_end: str | None

    @classmethod
    def from_model(cls, ceiling: ScopedBudget, budget: Budget) -> OwnSpendCeilingPublic:
        figures = ScopedBudgetFigures._figures_of(ceiling, budget)
        return cls(**{name: figures[name] for name in cls.model_fields})


class OwnSpendCeilingsPublic(BaseModel):
    data: list[OwnSpendCeilingPublic]
    count: int


class WorkspaceMemberBudgetPolicyCreate(BaseModel):
    """Request body for creating a default."""

    budget_id: str = Field(
        min_length=1,
        max_length=255,
        description="The budget this workspace hands to every member",
    )
    provider_key_id: _ProviderKeyId | None = Field(
        default=None,
        description=(
            "Narrow the default to one provider instance; omit or null to apply to every provider. "
            "A blank value would materialize ceilings that never bind, so it is refused; this does not check "
            "that the value names a configured provider instance"
        ),
    )


class WorkspaceMemberBudgetPolicyUpdate(BaseModel):
    """Request body for pointing a default at a different budget.

    Members already materialized from this default keep the budget they were
    given: their ceiling names it directly, and this only changes what a member
    joining afterwards is handed. Editing the *budget* is the retroactive act,
    and it moves everyone naming it, in this workspace and outside it.
    """

    budget_id: str = Field(min_length=1, max_length=255)


class WorkspaceMemberBudgetPolicyPublic(BaseModel):
    """One default and its template values."""

    id: str
    workspace_id: uuid.UUID
    budget_id: str
    provider_key_id: str | None
    name: str | None
    max_budget: float | None
    token_limit: int | None
    request_limit: int | None
    budget_duration_sec: int | None
    reset_alignment: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_model(cls, default: WorkspaceBudgetDefault, budget: Budget) -> WorkspaceMemberBudgetPolicyPublic:
        return cls(
            id=default.id,
            workspace_id=default.workspace_id,
            budget_id=default.budget_id,
            provider_key_id=default.provider_key_id,
            name=budget.name,
            max_budget=as_float(budget.max_budget),
            token_limit=budget.token_limit,
            request_limit=budget.request_limit,
            budget_duration_sec=budget.budget_duration_sec,
            reset_alignment=budget.reset_alignment,
            created_at=default.created_at.isoformat(),
            updated_at=default.updated_at.isoformat(),
        )


class WorkspaceMemberBudgetPoliciesPublic(BaseModel):
    data: list[WorkspaceMemberBudgetPolicyPublic]
    count: int


class KeyLimitPublic(BaseModel):
    """One cap a request made with the calling key has to pass.

    ``used_*`` counts what the budget gate counts: recorded use plus the holds of
    requests still in flight. On a cap the key shares with the rest of its
    workspace or organization the limit and the use are left out, and only what
    is left is reported; that still moves as the others spend.
    """

    scope: str = Field(
        description="Where the cap sits: 'user' for the budget the key's user is on, or the scope of a spend "
        "ceiling: 'api_token', 'workspace_member', 'org_member', 'workspace' or 'organization'"
    )
    provider: str | None = Field(description="The provider this cap is narrowed to, or null when it caps every one")
    resets_at: datetime | None = Field(
        description="When the period ends and use starts again from zero; null for a cap that never resets"
    )
    limit_usd: float | None = Field(description="Dollars allowed per period; null when uncapped or shared")
    used_usd: float | None = Field(description="Dollars spent and held this period; null when uncapped or shared")
    remaining_usd: float | None = Field(description="Dollars left this period; null when dollars are uncapped")
    limit_tokens: int | None = None
    used_tokens: int | None = None
    remaining_tokens: int | None = None
    limit_requests: int | None = None
    used_requests: int | None = None
    remaining_requests: int | None = None


class KeyEndUsersPublic(BaseModel):
    """How many end users a service key has, against its ``max_end_users``."""

    count: int = Field(
        description="The live end users the cap counts: those on the budgets the key assigns, and those on none "
        "when the key has a list and no default. A key that assigns no budget counts every live end user of its user"
    )
    max_end_users: int | None = Field(
        description="The key's cap; null when it has none. A request naming a new end user is refused with "
        "end_user_limit_reached once count reaches it"
    )


class KeyBudgetPublic(BaseModel):
    """What the calling key may still spend, and every cap that decides it."""

    budgets_enforced: bool = Field(
        description="False when budgets are off for this key: it is budget-exempt, or the deployment runs with "
        "budget_strategy disabled. True otherwise, even when no cap applies"
    )
    remaining_usd: float | None = Field(
        description="The fewest dollars any dollar cap on every provider leaves; null when none applies. A token, "
        "request or provider-narrowed cap in limits can refuse a request sooner"
    )
    limits: list[KeyLimitPublic] = Field(
        description="The key's user's budget first, then each spend ceiling, the most specific first"
    )
    end_users: KeyEndUsersPublic | None = Field(
        default=None, description="A service key's end users against its cap; null for any other key"
    )


class MyBudgetPublic(BaseModel):
    """The binding personal spend ceiling for the caller in their active organization."""

    max_budget: float = Field(description="Maximum spend in USD over the current period")
    spend: float = Field(description="Spend recorded in the current period")
    reserved: float = Field(description="Spend held by in-flight requests")
    remaining: float = Field(
        description="Dollars remaining before the ceiling refuses (max_budget - spend - reserved, floored at 0)"
    )
    next_reset_at: str | None = Field(
        description="When the current period ends in ISO-8601 UTC, or null when it never resets"
    )
    cadence: str | None = Field(description="Reset cadence of the budget, or null when it never resets")


__all__ = [
    "KeyBudgetPublic",
    "KeyEndUsersPublic",
    "KeyLimitPublic",
    "MyBudgetPublic",
    "BUDGET_ID_PATTERN",
    "BudgetResetLogResponse",
    "BudgetResponse",
    "CreateBudgetRequest",
    "CreateScopedBudgetRequest",
    "EndUserBudgetPublic",
    "EndUserPublic",
    "EndUserPut",
    "EndUserUpdate",
    "OrganizationBudgetCreate",
    "OrganizationBudgetPublic",
    "OrganizationBudgetRates",
    "OrganizationBudgetUpdate",
    "OrganizationBudgetsPublic",
    "OrganizationScopedBudgetCreate",
    "OrganizationScopedBudgetPublic",
    "OrganizationScopedBudgetUpdate",
    "OrganizationScopedBudgetsPublic",
    "ScopedBudgetChanges",
    "ScopedBudgetFigures",
    "ScopedBudgetResponse",
    "UpdateBudgetRequest",
    "UpdateScopedBudgetRequest",
    "WorkspaceMemberBudgetPoliciesPublic",
    "WorkspaceMemberBudgetPolicyCreate",
    "WorkspaceMemberBudgetPolicyPublic",
    "WorkspaceMemberBudgetPolicyUpdate",
]
