from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gateway.models.api_keys import APIKey


MASTER_KEY_USER_REQUIRED_DETAIL = "When using master key, 'user' field is required in request body"
API_KEY_VALIDATION_FAILED_DETAIL = "API key validation failed"
API_KEY_NO_USER_DETAIL = "API key has no associated user"
USER_MISMATCH_DETAIL = (
    "'user' field does not match the authenticated API key's user. "
    "To accept it and bill the key's own user, "
    "set the key's mismatched user field option to Always accept (reject_user_mismatch: false)."
)


def resolve_user_id(
    user_id_from_request: str | None,
    api_key: APIKey | None,
    is_master_key: bool,
    *,
    master_key_error: Exception,
    no_api_key_error: Exception,
    no_user_error: Exception,
    forbidden_user_error: Exception,
    reject_mismatch: bool = True,
) -> str:
    """Spend always binds to the key's own user; naming a different user is rejected or ignored,
    never charged.
    """
    if is_master_key:
        if not user_id_from_request:
            raise master_key_error
        return user_id_from_request

    if api_key is None:
        raise no_api_key_error
    if not api_key.user_id:
        raise no_user_error
    key_user_id = str(api_key.user_id)

    # A key's ``reject_user_mismatch`` overrides the deployment default in either direction; NULL
    # inherits.
    if api_key.reject_user_mismatch is not None:
        reject_mismatch = api_key.reject_user_mismatch
    if reject_mismatch and user_id_from_request and user_id_from_request != key_user_id:
        raise forbidden_user_error

    return key_user_id


def names_end_user(api_key: APIKey | None, user_id_from_request: str | None) -> bool:
    return bool(
        api_key is not None
        and api_key.is_service_key
        and api_key.user_id
        and user_id_from_request
        and user_id_from_request != api_key.user_id
    )
