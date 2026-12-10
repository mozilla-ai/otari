"""Errors that the budgets domain may raise.

Most surface errors carry the HTTP status each renders as.
A surface error that carries none is mapped to a status by the API layer.
The repository errors are internal: a service translates each into a surface error and never renders it.
"""

from gateway.core.config import API_ROOT
from gateway.core.error_codes import (
    END_USER_BUDGET_NOT_ALLOWED,
    END_USER_BUDGET_WITHOUT_END_USER,
    END_USER_LIMIT_REACHED,
    KEY_LIMIT_NEEDS_APPROVAL,
    KEY_LIMIT_SHARED,
)
from gateway.exceptions import (
    TenancyConflictError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)
from gateway.models.budgets import ScopeType


class WorkspaceBudgetDefaultNotFoundError(TenancyNotFoundError):
    def __init__(self, default_id: object):
        super().__init__(f"Workspace budget default {default_id} not found")


class WorkspaceBudgetDefaultBudgetNotFoundError(TenancyNotFoundError):
    """The default names a budget that does not exist.

    Only reachable on the way in, when a caller assigns a budget by id. A stored
    default cannot reach it: ``budget_id`` is NOT NULL and the foreign key is
    ``RESTRICT``, so the budget it names cannot be deleted out from under it.
    """

    def __init__(self, budget_id: object):
        super().__init__(f"Budget {budget_id} not found")


class WorkspaceBudgetDefaultAlreadyExistsError(TenancyConflictError):
    def __init__(self, workspace_id: object, provider_key_id: object):
        scope = "every provider" if provider_key_id is None else f"provider '{provider_key_id}'"
        super().__init__(f"Workspace {workspace_id} already has a budget default for {scope}")


class OrganizationBudgetNotFoundError(TenancyNotFoundError):
    """No budget under this id belongs to the caller's organization.

    One status and one message for three different facts: the id names nothing,
    it names a deployment budget, or it names another tenant's. Telling them apart
    would make the response an existence oracle over other tenants' spend
    configuration.
    """

    def __init__(self, budget_id: object):
        super().__init__(f"Budget {budget_id} not found")


class OrganizationBudgetInUseError(TenancyConflictError):
    """The budget still holds ceilings or workspace defaults.

    Both foreign keys are ``RESTRICT``, so the database refuses the delete anyway,
    without naming what to change. Raised here so the refusal can say which rows
    hold the budget and how many.
    """

    def __init__(self, budget_id: object, *, ceilings: int, defaults: int):
        held = []
        if ceilings:
            held.append(f"{ceilings} spend {'ceiling' if ceilings == 1 else 'ceilings'}")
        if defaults:
            held.append(f"{defaults} workspace member {'default' if defaults == 1 else 'defaults'}")
        super().__init__(
            f"Budget {budget_id} is still used by {' and '.join(held)}. Remove or repoint them before deleting it."
        )


class OrganizationBudgetHeldElsewhereError(TenancyConflictError):
    """A user is still on the budget, so the delete is refused without naming them.

    ``users.budget_id``: an end user of one of the organization's service keys,
    or a gateway user an operator assigned, which is not a tenant's to see.
    """

    def __init__(self, budget_id: object):
        super().__init__(
            f"Budget {budget_id} still caps users and cannot be deleted. Move your service keys' end users "
            "to another budget first; if none are on it, ask a deployment operator to release it."
        )


class DeploymentBudgetNotFoundError(TenancyNotFoundError):
    def __init__(self, budget_id: object):
        super().__init__(f"Budget with id '{budget_id}' not found")


class DeploymentBudgetOwnedByOrganizationError(TenancyConflictError):
    """The operator may edit an organization's budget but not delete it out from under the tenant."""

    def __init__(self) -> None:
        super().__init__(
            "This budget is owned by an organization. It can be edited here but not "
            "deleted; the organization that owns it manages it."
        )


class DeploymentBudgetNotReplaceableError(TenancyConflictError):
    """A PUT named the id of an organization's budget, which only that organization replaces."""

    def __init__(self, budget_id: str) -> None:
        super().__init__(f"Budget '{budget_id}' belongs to an organization; change it on that organization's budgets")


class DeploymentBudgetIsMemberDefaultError(TenancyConflictError):
    """A workspace hands the budget to its members, so the delete is refused by workspace name."""

    def __init__(self, workspaces: list[str]):
        super().__init__(
            f"This budget is the member default for {', '.join(workspaces)}. Change or remove that "
            "default on the workspace (Organization > Workspaces > Edit) before deleting it."
        )


class DeploymentBudgetIsEndUserDefaultError(TenancyConflictError):
    """Service keys start their end users on the budget, so the delete is refused by key name.

    Deleting it would leave every end user those keys create from then on uncapped.
    """

    def __init__(self, keys: list[str]):
        shown = ", ".join(keys[:5]) + (f" and {len(keys) - 5} more" if len(keys) > 5 else "")
        super().__init__(
            f"This budget is the default end-user budget of {shown}. Change that default on the key "
            "(Keys > Edit > Service key) before deleting it."
        )


class OrganizationBudgetIsEndUserDefaultError(TenancyConflictError):
    """An organization service key starts its end users on the budget, so the delete is refused by key name."""

    def __init__(self, keys: list[str]):
        shown = ", ".join(keys[:5]) + (f" and {len(keys) - 5} more" if len(keys) > 5 else "")
        super().__init__(
            f"This budget is the default end-user budget of {shown}. Change that default on the key "
            "(Keys > Edit > Service key) before deleting it."
        )


class DeploymentBudgetEnforcedError(TenancyConflictError):
    """Ceilings still enforce the budget.

    Counted rather than named: a scope id is a bare uuid, so listing them would say less than the number does.
    """

    def __init__(self, ceilings: int):
        super().__init__(
            f"This budget is enforced by {ceilings} spend {'ceiling' if ceilings == 1 else 'ceilings'}. "
            "A member's ceiling is changed on Members & roles (Edit > Workspace access); others are managed "
            "through /api/v1/scoped-budgets."
        )


class DeploymentBudgetStillReferencedError(TenancyConflictError):
    def __init__(self, budget_id: object):
        super().__init__(f"Budget {budget_id} is still in use and cannot be deleted.")


class OrganizationScopeNotFoundError(TenancyNotFoundError):
    """The identity a ceiling would cap is not one in the caller's organization.

    Covers a scope id that names nothing and one that names a row in another
    organization, as one answer and for the reason
    :class:`OrganizationBudgetNotFoundError` gives. A scope id is a bare uuid, so
    this is the cross-tenant check on the ceilings surface.
    """

    def __init__(self, scope_type: object, scope_id: object):
        super().__init__(f"No {scope_type} '{scope_id}' in this organization")


class OrganizationScopedBudgetNotFoundError(TenancyNotFoundError):
    def __init__(self, ceiling_id: object):
        super().__init__(f"Spend ceiling {ceiling_id} not found")


class OrganizationScopedBudgetAlreadyExistsError(TenancyConflictError):
    """One ceiling per scope, and per scope and provider.

    The two partial unique indexes on ``scoped_budgets`` are the enforcement. This
    reports the same rule in words a caller can act on, because an index name does
    not.
    """

    def __init__(self, scope_type: object):
        super().__init__(
            f"A spend ceiling already exists for this {scope_type} and provider. Edit that ceiling instead."
        )


class BudgetStillReferencedError(Exception):
    """A row still names the budget, so the delete was refused."""

    def __init__(self, budget_id: object):
        super().__init__(f"Budget {budget_id} is still referenced")


class MemberBudgetPolicyAlreadyExistsError(Exception):
    """A policy already caps this workspace's members for this provider."""

    def __init__(self, workspace_id: object, provider_key_id: object):
        provider = "every provider" if provider_key_id is None else f"provider '{provider_key_id}'"
        super().__init__(f"Workspace {workspace_id} already has a member budget policy for {provider}")


class SpendCeilingAlreadyExistsError(Exception):
    """A ceiling already caps this scope for this provider."""

    def __init__(self, scope_type: object, scope_id: object):
        super().__init__(f"A spend ceiling already exists for {scope_type} {scope_id}")


class KeyLimitNeedsApprovalError(TenancyForbiddenError):
    """A key asked to raise or remove its own spending limit, which only its holder may do in a browser."""

    error_code = KEY_LIMIT_NEEDS_APPROVAL

    def __init__(self) -> None:
        super().__init__(
            "A key can only lower its own spending limit, or set one it does not have. Raising or removing "
            "it needs your approval in the browser: run `otari limit <usd>` or `otari setup --limit <usd>`."
        )


class KeyLimitSharedError(TenancyConflictError):
    """A key asked to lower its own limit, but the budget behind it also caps other keys or members.

    A 409, not a 403: a client reads a 403 on this route as "ask in the browser", which would mint a key that
    escapes the shared budget.
    """

    error_code = KEY_LIMIT_SHARED

    def __init__(self) -> None:
        super().__init__(
            "This key's spending limit is a budget it shares with other keys or members, so only an admin can "
            "change it in the dashboard. Nothing was changed."
        )


class SpendCeilingExceededError(Exception):
    """A scoped ceiling has no room for a request on one of its axes.

    ``retry_after`` is the seconds until the ceiling's window ends, None when waiting would not help.
    """

    def __init__(self, detail: str, *, scope_type: ScopeType, retry_after: int | None = None) -> None:
        super().__init__(detail)
        self.scope_type = scope_type
        self.retry_after = retry_after


class ProviderSpendCeilingExceededError(SpendCeilingExceededError):
    """A scoped ceiling on one provider has no room for a request, which may still fit on another provider."""


class EndUserBudgetNotFoundError(TenancyNotFoundError):
    """A service key names an end-user budget that does not exist, or that a tenant owns.

    One answer for both, as ``POST /users`` gives: an end user is a deployment
    user, so a tenant's budget is not one it may be capped at.
    """

    def __init__(self, budget_id: str):
        super().__init__(f"Budget with id '{budget_id}' not found")


class EndUserBudgetNotAllowedError(TenancyForbiddenError):
    """A service key named a budget that is not on its list of end-user budgets."""

    error_code = END_USER_BUDGET_NOT_ALLOWED

    def __init__(self, budget_id: str):
        super().__init__(
            f"This key may not assign budget '{budget_id}' to its end users: no budget on its list has that id. "
            f"Pass a budget_id from GET {API_ROOT}/end-user-budgets"
        )


class EndUserBudgetWithoutEndUserError(TenancyValidationError):
    """A request names an end-user budget but no end user of a service key, so the budget would apply to no one.

    Refused rather than ignored: a budget is a spend control, and one that a typo or the wrong key quietly turns off
    goes unnoticed until the bill.
    """

    error_code = END_USER_BUDGET_WITHOUT_END_USER

    def __init__(self) -> None:
        super().__init__(
            "Otari-End-User-Budget applies only to a service key's request whose user field names one of its end "
            "users; this request names none, so the budget would not be applied"
        )


class EndUserLimitReachedError(TenancyForbiddenError):
    """Only a new or revived end user is refused; ones the key already has keep being served."""

    error_code = END_USER_LIMIT_REACHED

    def __init__(self) -> None:
        super().__init__("This key already has as many end users as it may have")


class EndUserDefaultNotListedError(TenancyValidationError):
    """A key's default end-user budget is not on its list of end-user budgets."""

    def __init__(self) -> None:
        super().__init__("end_user_budget_id must be one of end_user_budget_ids")


class EndUserNotFoundError(TenancyNotFoundError):
    """No end user of the key's owner goes by this id."""

    def __init__(self, external_id: str):
        super().__init__(f"End user '{external_id}' not found")


class NotAServiceKeyError(TenancyValidationError):
    """End users were addressed through a key that cannot have any."""

    def __init__(self, key_id: str):
        super().__init__(f"API key '{key_id}' is not a service key")


class EndUserIdInvalidError(TenancyValidationError):
    """A service key named an end user by an id it cannot be stored under."""

    def __init__(self, requirement: str):
        super().__init__(f"'user' {requirement} to name an end user")


class EndUserPathInvalidError(TenancyValidationError):
    """An end user was named in a URL path by an id that a path cannot carry intact."""

    def __init__(self, external_id: str):
        super().__init__(
            f"End user '{external_id}' has a '.' or '..' segment, which HTTP clients collapse in a path; "
            "name it with the external_id query parameter instead"
        )


class EndUserOwnerUnavailableError(TenancyForbiddenError):
    """The service key's own user is blocked or deleted, so none of its end users may spend."""

    def __init__(self) -> None:
        super().__init__("The user this key belongs to is blocked")


__all__ = [
    "BudgetStillReferencedError",
    "EndUserBudgetNotAllowedError",
    "EndUserBudgetNotFoundError",
    "EndUserDefaultNotListedError",
    "EndUserIdInvalidError",
    "EndUserNotFoundError",
    "EndUserOwnerUnavailableError",
    "EndUserPathInvalidError",
    "MemberBudgetPolicyAlreadyExistsError",
    "NotAServiceKeyError",
    "OrganizationBudgetHeldElsewhereError",
    "OrganizationBudgetInUseError",
    "OrganizationBudgetNotFoundError",
    "OrganizationScopeNotFoundError",
    "OrganizationScopedBudgetAlreadyExistsError",
    "OrganizationScopedBudgetNotFoundError",
    "KeyLimitNeedsApprovalError",
    "KeyLimitSharedError",
    "ProviderSpendCeilingExceededError",
    "SpendCeilingAlreadyExistsError",
    "SpendCeilingExceededError",
    "WorkspaceBudgetDefaultAlreadyExistsError",
    "WorkspaceBudgetDefaultBudgetNotFoundError",
    "WorkspaceBudgetDefaultNotFoundError",
]


class DeclaredAccessError(TenancyValidationError):
    """config.yml declares a budget or an API key this deployment cannot apply, so the gateway does not start.

    The message names the config entry and never a key's secret.
    """

    def __init__(self, entry: str, reason: str):
        super().__init__(f"{entry}: {reason}")
