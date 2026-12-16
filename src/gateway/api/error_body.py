from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

if TYPE_CHECKING:
    from collections.abc import Mapping


class BodyHTTPException(HTTPException):
    """Anthropic's SDKs read the error from the top of the body, which FastAPI's detail would bury a
    level down.
    """

    def __init__(self, status_code: int, body: dict[str, Any], headers: Mapping[str, str] | None = None) -> None:
        super().__init__(status_code=status_code, detail=body, headers=headers)
        self.body = body
