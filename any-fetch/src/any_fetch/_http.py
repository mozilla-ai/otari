from typing import Any

import httpx

from any_fetch import __version__
from any_fetch._errors import ProviderError

USER_AGENT = f"any-fetch/{__version__}"
"""Sent with every request, so a provider can tell the library's traffic apart and tie it to a release."""

_HTTPX_USER_AGENT = f"python-httpx/{httpx.__version__}"


class ProviderHttp:
    """No request follows a redirect: httpx drops only ``Authorization`` cross-host, so a key sent
    as ``X-API-Key`` would reach that host.
    """

    def __init__(self, provider: str, client: httpx.AsyncClient | None, timeout: float) -> None:
        self._provider = provider
        self._client = client
        self._own_client: httpx.AsyncClient | None = None
        self._timeout = timeout

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """A transport failure becomes a ``ProviderError`` without the exception's text, which can
        carry the URL, and with it a query or a key.
        """
        client = self._client
        if client is None:
            if self._own_client is None:
                self._own_client = httpx.AsyncClient(timeout=self._timeout)
            client = self._own_client
        try:
            # ``Headers`` encodes eagerly, so a header httpx cannot send fails inside the handler.
            headers = httpx.Headers(kwargs.pop("headers", None))
            if client.headers.get("User-Agent") in (None, _HTTPX_USER_AGENT):
                headers["User-Agent"] = USER_AGENT
            response = await client.request(
                method, url, headers=headers, timeout=self._timeout, follow_redirects=False, **kwargs
            )
        except httpx.TimeoutException:
            tag = "timeout"
        except (httpx.HTTPError, httpx.InvalidURL):
            tag = "network"
        except UnicodeEncodeError:
            tag = "invalid_header"
        else:
            if not response.is_success and response.status_code < httpx.codes.BAD_REQUEST:
                raise ProviderError(self._provider, response.status_code, "http_error")
            return response
        raise ProviderError(self._provider, None, tag)

    async def aclose(self) -> None:
        if self._own_client is not None:
            await self._own_client.aclose()
            self._own_client = None
