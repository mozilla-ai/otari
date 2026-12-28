from fastapi import status

from gateway.exceptions import (
    TenancyConflictError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)


class TraceNotFoundError(TenancyNotFoundError):
    """No trace with this id in the caller's scope: one in another tenant's workspace reads the same."""

    def __init__(self, trace_id: str):
        super().__init__(f"Trace '{trace_id}' not found")


class RequestTraceNotFoundError(TenancyNotFoundError):
    """No trace in the caller's scope holds this request: one outside it, never traced, or expired, reads the same."""

    def __init__(self, request_id: str):
        super().__init__(f"No trace holds request '{request_id}'")


class TraceAmbiguousError(TenancyConflictError):
    def __init__(self, trace_id: str):
        super().__init__(f"Trace '{trace_id}' is in more than one workspace; name one with workspace_id")


class GuardrailDigestMismatchError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__("The digest does not match these gates.")


class TraceActivityWindowError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__("start is after end.")


class TraceActivityWindowFullError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__("This window holds more than one answer can. Ask for a shorter one.")


class GuardrailVersionLimitError(TenancyConflictError):
    def __init__(self, limit: int) -> None:
        super().__init__(f"This workspace already keeps {limit} guardrail versions; no more are stored.")


class TraceContentShareForbiddenError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("Only the session's own user can share its content")


class TraceContentShareNotFoundError(TenancyNotFoundError):
    def __init__(self, share_id: str):
        super().__init__(f"Share '{share_id}' not found")


class TraceBreakGlassUnnamedError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("Sign in to open a session's content this way: a master key names nobody to record")


class TraceBreakGlassForbiddenError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("Only an owner of the organization can open a session's content this way")
