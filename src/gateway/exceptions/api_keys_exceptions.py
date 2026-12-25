from datetime import datetime
from typing import Literal

from gateway.core.error_codes import KEY_SCOPE_MISSING, error_headers
from gateway.exceptions import (
    TenancyConflictError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)
from gateway.models.api_keys import DisabledReason
from gateway.types.key_scope import KeyScope


def scope_challenge(scope: KeyScope) -> dict[str, str]:
    """The ``WWW-Authenticate`` header naming the scope, as RFC 6750 section 3.1 shapes it.

    NOTE: the value is quoted, which is safe only while every scope is drawn from ``KeyScope``.
    """
    return {"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{scope.value}"'}


class DeclaredKeySecretInUseError(TenancyConflictError):
    """Names the declared key only: the other row's name could be anyone's, and the secret is never
    quoted.
    """

    def __init__(self, config_name: str):
        super().__init__(
            f"the secret of declared key '{config_name}' already belongs to another key; "
            "choose a new secret or delete that key"
        )


class KeyScopeMissingError(TenancyForbiddenError):
    error_code = KEY_SCOPE_MISSING

    def __init__(self, scope: KeyScope, what: str):
        super().__init__(f"This API key lacks the '{scope.value}' scope, which {what} requires.")
        self.scope = scope

    @property
    def challenge(self) -> dict[str, str]:
        return scope_challenge(self.scope)

    @property
    def headers(self) -> dict[str, str]:
        """What every refusal for this error sends: the challenge and the error code."""
        return {**error_headers(KEY_SCOPE_MISSING), **self.challenge}


class FederationIssuerNotAllowedError(TenancyValidationError):
    def __init__(self, issuer: str):
        super().__init__(f"issuer '{issuer}' is not one of this deployment's federation_issuers")


class FederationIssuerInvalidError(TenancyValidationError):
    def __init__(self, issuer: str, problem: str):
        super().__init__(f"issuer '{issuer}' {problem}")


class FederationRuleLimitError(TenancyValidationError):
    def __init__(self, limit: int):
        super().__init__(f"a key holds at most {limit} federation rules")


class FederationRuleExistsError(TenancyConflictError):
    """Two keys sharing one identity would leave its tokens matching both, which authenticates
    neither.
    """

    def __init__(self) -> None:
        super().__init__("a federation rule naming this identity already exists")


class FederationRuleNotFoundError(TenancyNotFoundError):
    def __init__(self, rule_id: str):
        super().__init__(f"Federation rule '{rule_id}' not found")


class KeyExpiryPastLimitError(TenancyValidationError):
    """``bound`` names the source of ``latest``: ``"creation"``, ``"held"`` or ``"now"``."""

    def __init__(self, days: int, latest: datetime, *, bound: Literal["creation", "held", "now"] = "creation") -> None:
        at = latest.isoformat(timespec="seconds")
        if bound == "now":
            message = (
                f"This key has no expiry and can be given one no later than {at}: this deployment's "
                f"max_api_key_lifetime_days lets an expiry be at most {days} days away."
            )
        elif bound == "held":
            message = (
                f"This key needs an expiry no later than {at}: it already expires later than this deployment's "
                f"max_api_key_lifetime_days of {days} days allows, so its expiry can only move earlier."
            )
        else:
            message = (
                f"This key needs an expiry no later than {at}: this deployment's max_api_key_lifetime_days "
                f"lets a key live at most {days} days from its creation."
            )
        super().__init__(message)


class KeyEnableRefusedError(TenancyForbiddenError):
    """The message names who can clear the reason, not who set it, because an operator-clearable
    reason is also set by workspace and organization removal.
    """

    def __init__(self, reason: DisabledReason) -> None:
        super().__init__(
            "This key is disabled and only an operator can enable it."
            if reason.operator_may_clear
            else "This key is disabled and cannot be enabled again. Create a new key."
        )


class EndUserSettingsOnPlainKeyError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("end_user_budget_id, end_user_budget_ids and max_end_users apply only to a service key.")


class ServiceKeyFlagFixedError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("Whether a key is a service key is fixed when it is created.")


class ServiceKeyHasEndUsersError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("This key's user owns end users, so it cannot stop being a service key.")


class OrganizationServiceKeyUncappedError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("An organization's service key always has a max_end_users.")


class AppKeyOwnerInactiveError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("Your spend identity has been deactivated")
