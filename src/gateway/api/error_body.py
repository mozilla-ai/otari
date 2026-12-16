from __future__ import annotations

from http import HTTPStatus
from typing import TYPE_CHECKING, Any, TypeVar

from fastapi import HTTPException, Request

from gateway.core.error_codes import ErrorKind

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_Endpoint = TypeVar("_Endpoint", bound="Callable[..., Any]")


class BodyHTTPException(HTTPException):
    """Anthropic's SDKs read the error from the top of the body, which FastAPI's detail would bury a
    level down.
    """

    def __init__(self, status_code: int, body: dict[str, Any], headers: Mapping[str, str] | None = None) -> None:
        super().__init__(status_code=status_code, detail=body, headers=headers)
        self.body = body


_OPENAI_ENDPOINTS: set[Callable[..., Any]] = set()


def answers_in_openai_errors(endpoint: _Endpoint) -> _Endpoint:
    """Marks the endpoint itself, not its path: the Playground's completions route ends the same way."""
    _OPENAI_ENDPOINTS.add(endpoint)
    return endpoint


def is_openai_error_route(request: Request) -> bool:
    return getattr(request.scope.get("route"), "endpoint", None) in _OPENAI_ENDPOINTS


_OPENAI_ERROR_TYPES = {
    ErrorKind.API: "api_error",
    ErrorKind.AUTHENTICATION: "authentication_error",
    ErrorKind.INVALID_REQUEST: "invalid_request_error",
    ErrorKind.NOT_FOUND: "not_found_error",
    ErrorKind.PERMISSION: "permission_error",
    ErrorKind.RATE_LIMIT: "rate_limit_error",
    ErrorKind.REQUEST_TOO_LARGE: "invalid_request_error",
}


def openai_error(status_code: int, detail: Any, code: str | None, billing_url: str | None) -> dict[str, Any]:
    """OpenAI's SDKs read ``error.message`` and hand callers ``error`` as the exception's body, so the
    top-level fields their handlers read are repeated inside it.
    """
    text = detail.get("message") if isinstance(detail, dict) else detail
    message = text if isinstance(text, str) else HTTPStatus(status_code).phrase
    kind = (
        ErrorKind.INVALID_REQUEST if status_code == HTTPStatus.PAYMENT_REQUIRED else ErrorKind.from_status(status_code)
    )
    error: dict[str, Any] = {
        "message": message,
        "type": _OPENAI_ERROR_TYPES[kind],
        "detail": detail,
    }
    if code is not None:
        error["code"] = code
    if billing_url is not None:
        error["billing_url"] = billing_url
    return error
