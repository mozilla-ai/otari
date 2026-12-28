from collections.abc import Mapping

from fastapi import status

from gateway.core.error_codes import error_headers
from gateway.types.key_scope import KeyScope


def scope_challenge(scope: KeyScope) -> dict[str, str]:
    """The ``WWW-Authenticate`` header naming the scope, as RFC 6750 section 3.1 shapes it.

    NOTE: the value is quoted, which is safe only while every scope is drawn from ``KeyScope``.
    """
    return {"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{scope.value}"'}


class TenancyError(Exception):
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str | None = None
    _has_explicit_headers: bool = False
    _explicit_headers: dict[str, str] | None = None

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message

    @property
    def headers(self) -> dict[str, str] | None:
        if self._has_explicit_headers:
            return self._explicit_headers
        headers = error_headers(self.error_code) if self.error_code is not None else {}
        challenge = getattr(self, "challenge", None)
        if challenge:
            headers = {**headers, **challenge}
        return headers or None

    @headers.setter
    def headers(self, value: Mapping[str, str] | None) -> None:
        self._has_explicit_headers = True
        self._explicit_headers = dict(value) if value is not None else None


class TenancyNotFoundError(TenancyError):
    """A resource in another organization is indistinguishable from one that was never created, so
    the 404 is not an existence oracle for other tenants' data.
    """

    status_code = status.HTTP_404_NOT_FOUND


class TenancyForbiddenError(TenancyError):
    status_code = status.HTTP_403_FORBIDDEN


class TenancyConflictError(TenancyError):
    status_code = status.HTTP_409_CONFLICT


class TenancyValidationError(TenancyError):
    status_code = status.HTTP_400_BAD_REQUEST
