import hashlib
import re
from dataclasses import dataclass

from fastapi import Request, Response

from gateway.models.tenancy import OAUTH_STATE_TTL_SECONDS
from gateway.services.dashboard_session_service import request_is_https

# Each expiry is a response header, and a proxy refuses a response whose headers outgrow its buffer.
MAX_LIVE_FLOWS = 8


@dataclass(frozen=True)
class FlowCookies:
    """``path`` must cover every route that starts or finishes a flow, or the browser withholds the
    cookies there.
    """

    prefix: str
    path: str
    max_age: int = OAUTH_STATE_TTL_SECONDS

    def start(self, request: Request, response: Response, *, state: str, browser_token: str) -> None:
        """RFC 6265 recommends that a browser list the oldest cookie first; one that does not loses
        another flow.
        """
        # Only a name this class could have written goes back into a response header.
        held = [name for name in request.cookies if self._names_a_flow(name)]
        surplus = max(0, len(held) + 1 - MAX_LIVE_FLOWS)
        for cookie_name in held[: min(surplus, MAX_LIVE_FLOWS)]:
            self._expire(request, response, cookie_name)
        response.set_cookie(
            self._cookie_name(state),
            browser_token,
            max_age=self.max_age,
            httponly=True,
            secure=request_is_https(request),
            samesite="lax",
            path=self.path,
        )

    def browser_token(self, request: Request, state: str) -> str | None:
        return request.cookies.get(self._cookie_name(state))

    def finish(self, request: Request, response: Response, state: str) -> None:
        self._expire(request, response, self._cookie_name(state))

    def _cookie_name(self, state: str) -> str:
        """The name is a digest, so no character of a request-supplied state reaches a response
        header.
        """
        return f"{self.prefix}_{hashlib.sha256(state.encode()).hexdigest()}"

    def _names_a_flow(self, cookie_name: str) -> bool:
        return re.fullmatch(rf"{re.escape(self.prefix)}_[0-9a-f]{{64}}", cookie_name) is not None

    def _expire(self, request: Request, response: Response, cookie_name: str) -> None:
        response.delete_cookie(
            cookie_name, path=self.path, httponly=True, secure=request_is_https(request), samesite="lax"
        )
