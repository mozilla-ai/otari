"""Each class carries the HTTP status its condition maps to, and one handler registered in
`gateway.main` renders it as FastAPI's ``{"detail": ...}`` body.
"""

from gateway.exceptions._base import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
    scope_challenge,
)

__all__ = [
    "TenancyConflictError",
    "TenancyError",
    "TenancyForbiddenError",
    "TenancyNotFoundError",
    "TenancyValidationError",
    "scope_challenge",
]
