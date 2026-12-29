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
    """Only reachable when a caller assigns a budget by id: a stored default cannot name a missing
    budget because ``budget_id`` is NOT NULL and the foreign key is ``RESTRICT``.
    """

    def __init__(self, budget_id: object):
        super().__init__(f"Budget {budget_id} not found")


class WorkspaceBudgetDefaultAlreadyExistsError(TenancyConflictError):
    def __init__(self, workspace_id: object, provider_key_id: object):
        scope = "every provider" if provider_key_id is None else f"provider '{provider_key_id}'"
        super().__init__(f"Workspace {workspace_id} already has a budget default for {scope}")


class OrganizationBudgetNotFoundError(TenancyNotFoundError):
    """One status and message for an id that names nothing, a deployment budget or another tenant's
    budget, so the response is not an existence oracle.
    """

    def __init__(self, budget_id: object):
        super().__init__(f"Budget {budget_id} not found")


class OrganizationBudgetInUseError(TenancyConflictError):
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
    """``users.budget_id`` may name an end user of a service key or a gateway user an operator
    assigned, which is not a tenant's to see.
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
    def __init__(self) -> None:
        super().__init__(
            "This budget is owned by an organization. It can be edited here but not "
            "deleted; the organization that owns it manages it."
        )


class DeploymentBudgetNotReplaceableError(TenancyConflictError):
    def __init__(self, budget_id: str) -> None:
        super().__init__(f"Budget '{budget_id}' belongs to an organization; change it on that organization's budgets")


class DeploymentBudgetIsMemberDefaultError(TenancyConflictError):
    def __init__(self, workspaces: list[str]):
        super().__init__(
            f"This budget is the member default for {', '.join(workspaces)}. Change or remove that "
            "default on the workspace (Organization > Workspaces > Edit) before deleting it."
        )


class DeploymentBudgetIsEndUserDefaultError(TenancyConflictError):
    def __init__(self, keys: list[str]):
        shown = ", ".join(keys[:5]) + (f" and {len(keys) - 5} more" if len(keys) > 5 else "")
        super().__init__(
            f"This budget is the default end-user budget of {shown}. Change that default on the key "
            "(Keys > Edit > Service key) before deleting it."
        )


class OrganizationBudgetIsEndUserDefaultError(TenancyConflictError):
    def __init__(self, keys: list[str]):
        shown = ", ".join(keys[:5]) + (f" and {len(keys) - 5} more" if len(keys) > 5 else "")
        super().__init__(
            f"This budget is the default end-user budget of {shown}. Change that default on the key "
            "(Keys > Edit > Service key) before deleting it."
        )


class DeploymentBudgetEnforcedError(TenancyConflictError):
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
    """A scope id naming another organization's row gets the same answer as one naming nothing,
    which makes this the cross-tenant check on the ceilings surface.
    """

    def __init__(self, scope_type: object, scope_id: object):
        super().__init__(f"No {scope_type} '{scope_id}' in this organization")


class OrganizationScopedBudgetNotFoundError(TenancyNotFoundError):
    def __init__(self, ceiling_id: object):
        super().__init__(f"Spend ceiling {ceiling_id} not found")


class OrganizationScopedBudgetAlreadyExistsError(TenancyConflictError):
    def __init__(self, scope_type: object):
        super().__init__(
            f"A spend ceiling already exists for this {scope_type} and provider. Edit that ceiling instead."
        )


class BudgetStillReferencedError(Exception):
    def __init__(self, budget_id: object):
        super().__init__(f"Budget {budget_id} is still referenced")


class MemberBudgetPolicyAlreadyExistsError(Exception):
    def __init__(self, workspace_id: object, provider_key_id: object):
        provider = "every provider" if provider_key_id is None else f"provider '{provider_key_id}'"
        super().__init__(f"Workspace {workspace_id} already has a member budget policy for {provider}")


class SpendCeilingAlreadyExistsError(Exception):
    def __init__(self, scope_type: object, scope_id: object):
        super().__init__(f"A spend ceiling already exists for {scope_type} {scope_id}")


class KeyLimitNeedsApprovalError(TenancyForbiddenError):
    error_code = KEY_LIMIT_NEEDS_APPROVAL

    def __init__(self) -> None:
        super().__init__(
            "A key can only lower its own spending limit, or set one it does not have. Raising or removing "
            "it needs your approval in the browser: run `otari limit <usd>` or `otari setup --limit <usd>`."
        )


class KeyLimitSharedError(TenancyConflictError):
    """A 409, not a 403: a client reads a 403 on this route as "ask in the browser", which would
    mint a key that escapes the shared budget.
    """

    error_code = KEY_LIMIT_SHARED

    def __init__(self) -> None:
        super().__init__(
            "This key's spending limit is a budget it shares with other keys or members, so only an admin can "
            "change it in the dashboard. Nothing was changed."
        )


class SpendCeilingExceededError(Exception):
    """``retry_after`` is the seconds until the ceiling's window ends, None when waiting would not
    help.
    """

    def __init__(self, detail: str, *, scope_type: ScopeType, retry_after: int | None = None) -> None:
        super().__init__(detail)
        self.scope_type = scope_type
        self.retry_after = retry_after


class ProviderSpendCeilingExceededError(SpendCeilingExceededError): ...


class EndUserBudgetNotFoundError(TenancyNotFoundError):
    """One answer for a missing budget and a tenant's budget, as ``POST /users`` gives: an end user
    is a deployment user, so a tenant's budget is not one it may be capped at.
    """

    def __init__(self, budget_id: str):
        super().__init__(f"Budget with id '{budget_id}' not found")


class EndUserBudgetNotAllowedError(TenancyForbiddenError):
    error_code = END_USER_BUDGET_NOT_ALLOWED

    def __init__(self, budget_id: str):
        super().__init__(
            f"This key may not assign budget '{budget_id}' to its end users: no budget on its list has that id. "
            f"Pass a budget_id from GET {API_ROOT}/end-user-budgets"
        )


class EndUserBudgetWithoutEndUserError(TenancyValidationError):
    """Refused rather than ignored: a spend control that a typo or the wrong key quietly turns off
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
    def __init__(self) -> None:
        super().__init__("end_user_budget_id must be one of end_user_budget_ids")


class EndUserNotFoundError(TenancyNotFoundError):
    def __init__(self, external_id: str):
        super().__init__(f"End user '{external_id}' not found")


class NotAServiceKeyError(TenancyValidationError):
    def __init__(self, key_id: str):
        super().__init__(f"API key '{key_id}' is not a service key")


class EndUserIdInvalidError(TenancyValidationError):
    def __init__(self, requirement: str):
        super().__init__(f"'user' {requirement} to name an end user")


class EndUserPathInvalidError(TenancyValidationError):
    def __init__(self, external_id: str):
        super().__init__(
            f"End user '{external_id}' has a '.' or '..' segment, which HTTP clients collapse in a path; "
            "name it with the external_id query parameter instead"
        )


class EndUserOwnerUnavailableError(TenancyForbiddenError):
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
    """The message names the config entry and never a key's secret."""

    def __init__(self, entry: str, reason: str):
        super().__init__(f"{entry}: {reason}")
