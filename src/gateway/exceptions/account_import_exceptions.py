"""Refusals of an account import, and the failures of the account it reads.

No message here carries a credential or anything the source account sent back.
"""

from fastapi import status

from gateway.core.error_codes import (
    IMPORT_ALREADY_APPLIED,
    IMPORT_CONFLICT,
    IMPORT_FALLBACK_KEY_INVALID,
    IMPORT_PLAN_NOT_FOUND,
    IMPORT_SELECTION_INVALID,
    IMPORT_SOURCE_KEY_REJECTED,
    IMPORT_SOURCE_RATE_LIMITED,
)
from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyNotFoundError,
    TenancyValidationError,
)


class ImportSourceKeyRejectedError(TenancyValidationError):
    """The source account refused the pasted key."""

    error_code = IMPORT_SOURCE_KEY_REJECTED

    def __init__(self) -> None:
        super().__init__("OpenRouter did not accept this key.")


class ImportSourceRateLimitedError(TenancyError):
    """The source account kept rate-limiting after the importer's retries."""

    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    error_code = IMPORT_SOURCE_RATE_LIMITED

    def __init__(self) -> None:
        super().__init__("OpenRouter is rate-limiting this key. Try again shortly.")


class ImportSourceUnavailableError(TenancyError):
    """The source account could not be read: unreachable, slow, redirected, failing, or answering nonsense."""

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(self, reason: str) -> None:
        super().__init__(f"Reading OpenRouter failed: {reason}")


class ImportSelectionInvalidError(TenancyValidationError):
    error_code = IMPORT_SELECTION_INVALID


class ImportFallbackKeyInvalidError(TenancyValidationError):
    error_code = IMPORT_FALLBACK_KEY_INVALID


class ImportPlanNotFoundError(TenancyNotFoundError):
    error_code = IMPORT_PLAN_NOT_FOUND

    def __init__(self) -> None:
        super().__init__(
            "This import plan does not exist, expired, or was replaced by newer reads of an account. "
            "Read the account again."
        )


class ImportAlreadyAppliedError(TenancyConflictError):
    error_code = IMPORT_ALREADY_APPLIED

    def __init__(self) -> None:
        super().__init__("This import plan was applied already.")


class AccountImportConflictError(TenancyConflictError):
    error_code = IMPORT_CONFLICT

    def __init__(self) -> None:
        super().__init__("Another import recorded the same item first. Read the account again.")
