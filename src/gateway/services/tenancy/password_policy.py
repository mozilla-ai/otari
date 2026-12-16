"""``user_service`` imports ``organization_service``, so the rule lives in its own module to avoid a
cycle.
"""

from gateway.exceptions.identity_exceptions import PasswordPolicyError
from gateway.services.password_service import MAX_PASSWORD_BYTES, MIN_PASSWORD_LENGTH


def validate_new_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(f"A password must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password.encode()) > MAX_PASSWORD_BYTES:
        raise PasswordPolicyError(
            f"A password must be at most {MAX_PASSWORD_BYTES} bytes; "
            "accented and non-Latin characters count for more than one each"
        )


__all__ = ["validate_new_password"]
