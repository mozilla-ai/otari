"""A code, once sent, keeps its meaning."""

from collections.abc import Mapping
from enum import Enum, auto

from fastapi import HTTPException, status

ERROR_CODE_HEADER = "Otari-Error-Code"
# ``user`` means the billed user's own budget, otherwise the ceiling's scope (a
# ``models.budgets.ScopeType``).
BUDGET_SCOPE_HEADER = "Otari-Budget-Scope"
RATE_LIMIT_RULE_HEADER = "Otari-Rate-Limit-Rule"
# The ``mode: report`` rules a served request was over, comma-separated: not a refusal.
RATE_LIMIT_EXCEEDED_HEADER = "Otari-Rate-Limit-Exceeded"
# A field with no value sends no header.
ERROR_PROVIDER_HEADER = "Otari-Error-Provider"
ERROR_STATUS_HEADER = "Otari-Error-Status"
ERROR_TAG_HEADER = "Otari-Error-Tag"
ERROR_RETRYABLE_HEADER = "Otari-Error-Retryable"
BILLING_URL_HEADER = "Otari-Billing-Url"
# Why a refusal under one code happened, where the code alone has more than one cause: an
# ``insufficient_funds`` refusal names the billing adapter's reason, such as an empty wallet or a used-up plan.
ERROR_REASON_HEADER = "Otari-Error-Reason"

BUDGET_EXCEEDED = "budget_exceeded"
GUARDRAIL_VIOLATION = "guardrail_violation"
GUARDRAIL_NOT_CONFIGURED = "guardrail_not_configured"
GUARDRAIL_UNAVAILABLE = "guardrail_unavailable"
USER_BLOCKED = "user_blocked"
USER_NOT_FOUND = "user_not_found"
USER_MISMATCH = "user_mismatch"
KEY_SCOPE_MISSING = "key_scope_missing"
RATE_LIMITED = "rate_limited"
UPSTREAM_RATE_LIMITED = "upstream_rate_limited"
INVALID_MODEL = "invalid_model"
MODEL_NOT_ALLOWED = "model_not_allowed"
MODEL_NOT_SERVING = "model_not_serving"
MODEL_NOT_FOUND = "model_not_found"
# The organization's provider or model maker filters exclude every provider that could serve the model.
PROVIDER_FILTERED = "provider_filtered"
COUNTRY_NOT_SUPPORTED = "country_not_supported"
# ``ip_consent_providers`` lists the model's provider, and the person making the request has not agreed to IP storage.
IP_CONSENT_REQUIRED = "ip_consent_required"
CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"
REQUEST_TOO_LARGE = "request_too_large"
UNSUPPORTED_CONTENT = "unsupported_content"
UNSUPPORTED_PARAMETER = "unsupported_parameter"
STRUCTURED_OUTPUT_FAILED = "structured_output_failed"
WRONG_MODEL_TYPE = "wrong_model_type"
# The provider has no such endpoint (audio transcription, embeddings, rerank), whatever the model.
UNSUPPORTED_ENDPOINT = "unsupported_endpoint"
PRICING_REQUIRED = "pricing_required"
PRIVATE_INFERENCE_NOT_ALLOWED = "private_inference_not_allowed"
MCP_SIGN_IN_REQUIRED = "mcp_sign_in_required"
REQUEST_MCP_SERVERS_DISALLOWED = "request_mcp_servers_disallowed"
MCP_OAUTH_ISSUER_CHANGED = "mcp_oauth_issuer_changed"
INSUFFICIENT_FUNDS = "insufficient_funds"
END_USER_BUDGET_NOT_ALLOWED = "end_user_budget_not_allowed"
KEY_LIMIT_NEEDS_APPROVAL = "key_limit_needs_approval"
KEY_LIMIT_SHARED = "key_limit_shared"
END_USER_BUDGET_WITHOUT_END_USER = "end_user_budget_without_end_user"
END_USER_LIMIT_REACHED = "end_user_limit_reached"
ALL_CANDIDATES_REJECTED = "all_candidates_rejected"
PROVIDER_NOT_CONFIGURED = "provider_not_configured"
PROVIDER_CREDENTIAL_REJECTED = "provider_credential_rejected"
INVALID_REQUEST = "invalid_request"
PROVIDER_ERROR = "provider_error"
PROVIDER_STREAM_INTERRUPTED = "provider_stream_interrupted"
TERMS_NOT_ACCEPTED = "terms_not_accepted"
DISPOSABLE_EMAIL_ADDRESS = "disposable_email_address"
SIGNUP_VERIFICATION_REQUIRED = "signup_verification_required"
MEMBER_ADDRESS_UNPROVEN = "member_address_unproven"
WEB_ACCESS_DISABLED = "web_access_disabled"
STORED_STATE_ON_MANAGED_CREDENTIAL = "stored_state_on_managed_credential"


class ErrorKind(Enum):
    API = auto()
    AUTHENTICATION = auto()
    INVALID_REQUEST = auto()
    NOT_FOUND = auto()
    PERMISSION = auto()
    RATE_LIMIT = auto()
    REQUEST_TOO_LARGE = auto()

    @classmethod
    def from_status(cls, status_code: int) -> "ErrorKind":
        """A status stands in for a kind because an error flattened into an HTTPException no longer
        carries it.
        """
        return _STATUS_ERROR_KINDS.get(status_code, cls.API)


_STATUS_ERROR_KINDS = {
    status.HTTP_400_BAD_REQUEST: ErrorKind.INVALID_REQUEST,
    status.HTTP_401_UNAUTHORIZED: ErrorKind.AUTHENTICATION,
    status.HTTP_403_FORBIDDEN: ErrorKind.PERMISSION,
    status.HTTP_404_NOT_FOUND: ErrorKind.NOT_FOUND,
    status.HTTP_413_CONTENT_TOO_LARGE: ErrorKind.REQUEST_TOO_LARGE,
    status.HTTP_429_TOO_MANY_REQUESTS: ErrorKind.RATE_LIMIT,
}


def error_headers(
    code: str,
    *,
    budget_scope: str | None = None,
    rule: str | None = None,
    retry_after: int | None = None,
    billing_url: str | None = None,
    reason: str | None = None,
) -> dict[str, str]:
    headers = {ERROR_CODE_HEADER: code}
    if billing_url is not None:
        headers[BILLING_URL_HEADER] = billing_url
    if reason is not None:
        headers[ERROR_REASON_HEADER] = reason
    if budget_scope is not None:
        headers[BUDGET_SCOPE_HEADER] = budget_scope
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    if rule is not None:
        headers[RATE_LIMIT_RULE_HEADER] = rule
    return headers


def error_code_of(headers: Mapping[str, str] | None) -> str | None:
    return (headers or {}).get(ERROR_CODE_HEADER)


def error_reason_of(headers: Mapping[str, str] | None) -> str | None:
    return (headers or {}).get(ERROR_REASON_HEADER)


class RefusalException(HTTPException):
    """A field goes in the body only, never a header: its value may be caller text a header cannot
    encode.
    """

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        headers: Mapping[str, str] | None = None,
        fields: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail, headers=dict(headers) if headers else None)
        self.fields = dict(fields or {})


def body_fields_of(exc: BaseException) -> dict[str, str]:
    fields = dict(exc.fields) if isinstance(exc, RefusalException) else {}
    billing_url = (getattr(exc, "headers", None) or {}).get(BILLING_URL_HEADER)
    if billing_url is not None:
        fields["billing_url"] = billing_url
    return fields
