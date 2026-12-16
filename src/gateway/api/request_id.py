"""FastAPI copies injected headers only onto a response built from a return value, so streams pass
the header and the id is also kept on the ASGI scope.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gateway.core.config import REQUEST_ID_HEADER

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.responses import Response

_SCOPE_KEY = "otari.request_id"


def set_request_id(request: Request, response: Response | None, request_id: str) -> None:
    if response is not None:
        response.headers[REQUEST_ID_HEADER] = request_id
    request.scope[_SCOPE_KEY] = request_id


def with_request_id(request: Request, response: Response) -> Response:
    request_id: str | None = request.scope.get(_SCOPE_KEY)
    if request_id is not None:
        response.headers.setdefault(REQUEST_ID_HEADER, request_id)
    return response
