from gateway.exceptions.api_keys_exceptions import KeyEnableRefusedError
from gateway.models.api_keys import APIKey, DisabledReason


def operator_enable_refusal(api_key: APIKey) -> DisabledReason | None:
    reason = api_key.disabled_reason
    return None if reason is None or reason.operator_may_clear else reason


def operator_set_active(api_key: APIKey, is_active: bool) -> None:
    refusal = operator_enable_refusal(api_key)
    if refusal is not None:
        raise KeyEnableRefusedError(refusal)
    api_key.is_active = is_active
    api_key.disabled_reason = None if is_active else DisabledReason.OPERATOR
