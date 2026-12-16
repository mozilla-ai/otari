from fastapi import status


class TenancyError(Exception):
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str | None = None

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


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
