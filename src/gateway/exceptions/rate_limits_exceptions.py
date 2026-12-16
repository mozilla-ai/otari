from fastapi import status

from gateway.exceptions import TenancyConflictError, TenancyNotFoundError, TenancyValidationError


class RateLimitRuleNotFoundError(TenancyNotFoundError):
    def __init__(self, name: str):
        super().__init__(f"Rate limit rule '{name}' not found")


class RateLimitRuleAlreadyExistsError(TenancyConflictError):
    def __init__(self, name: str):
        super().__init__(f"A rate limit rule named '{name}' already exists")


class RateLimitRuleInConfigError(TenancyConflictError):
    def __init__(self, name: str):
        super().__init__(f"Rate limit rule '{name}' is defined in config.yml; change it there")


class RateLimitRuleInvalidError(TenancyValidationError):
    """A 422, the status a create carrying the same mistake gets from request validation."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
