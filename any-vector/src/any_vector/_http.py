from typing import Any
from urllib.parse import urlsplit

import httpx

from any_vector import __version__
from any_vector._errors import ProviderError, ProviderTimeoutError

USER_AGENT = f"any-vector/{__version__}"
"""Sent with every request, so a database's operator can tell the library's traffic apart."""

_HTTPX_USER_AGENT = f"python-httpx/{httpx.__version__}"


class ProviderHttp:
    """No request follows a redirect: httpx keeps every header but ``Authorization`` on a redirect,
    so an ``api-key`` header would leak.
    """

    def __init__(self, provider: str, client: httpx.AsyncClient | None, timeout: float) -> None:
        self._provider = provider
        self._client = client
        self._own_client: httpx.AsyncClient | None = None
        self._timeout = timeout

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """A transport failure raises without the exception's text, which can carry the URL, and
        outside the handler so it is not the context.
        """
        client = self._client
        if client is None:
            if self._own_client is None:
                self._own_client = httpx.AsyncClient(timeout=self._timeout)
            client = self._own_client
        try:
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
            # A header httpx cannot send, in practice a key pasted with a character that is not ASCII.
            tag = "invalid_header"
        else:
            if not response.is_success and response.status_code < httpx.codes.BAD_REQUEST:
                raise ProviderError(self._provider, response.status_code, "http_error")
            return response
        if tag == "timeout":
            raise ProviderTimeoutError(self._provider)
        raise ProviderError(self._provider, None, tag)

    async def aclose(self) -> None:
        if self._own_client is not None:
            await self._own_client.aclose()
            self._own_client = None


def is_web_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises for a port that is not a number from 0 to 65535
    except ValueError:
        return False
    if any(character.isspace() for character in parts.netloc):
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname)
