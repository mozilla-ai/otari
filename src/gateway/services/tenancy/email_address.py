from gateway.core.addresses import stored_address
from gateway.exceptions.identity_exceptions import InvalidEmailError


def validated_email(email: str) -> str:
    """Both a shape and a length refusal raise ``InvalidEmailError`` so a probe cannot learn which
    rule it tripped.
    """
    candidate = stored_address(email)
    if candidate is None:
        raise InvalidEmailError(email)
    return candidate


__all__ = ["validated_email"]
