"""Checking the URL once is not enough, because the name can be re-pointed after it was checked and
the SDKs follow redirects by default.
"""

import asyncio
import threading
import weakref
from collections.abc import AsyncIterator

import httpx
import httpx2
from any_llm import LLMProvider

from gateway.core.provider_params import TENANT_ENDPOINT_HTTPX2_PROVIDERS
from gateway.services.url_safety import PrivateHosts, never_admitted_reason
from gateway.services.web_retrieval_network import (
    PINNED_TARGET_EXTENSION,
    ContentDecodingError,
    NetworkDeadline,
    NetworkDeadlineExceeded,
    NoCookieJar,
    PinnedAsyncHTTPTransport,
    PinnedTransportError,
    RetrievalAddressError,
    RetrievalTargetError,
    TransportFactory,
    read_capped_decoded_body,
    validate_retrieval_target,
)

# Long generations need the read budget (the SDKs' default); a caller waiting on a full pool is
# refused within seconds.
_TIMEOUT = httpx.Timeout(600.0, connect=5.0, pool=10.0)
_HTTPX2_TIMEOUT = httpx2.Timeout(600.0, connect=5.0, pool=10.0)
_MAX_CONNECTIONS_PER_ADDRESS = 100
_MAX_POOLS = 500


class OwnedEndpointAddressError(ValueError): ...


async def check_owned_endpoint_api_base(api_base: str) -> None:
    try:
        await validate_retrieval_target(api_base)
    except RetrievalAddressError as exc:
        raise OwnedEndpointAddressError(
            f"endpoint api_base refused: {exc}. A model server the deployment runs on a private "
            "address is added as a hosted provider instead."
        ) from None
    except RetrievalTargetError as exc:
        raise OwnedEndpointAddressError(f"endpoint api_base refused: {exc}") from None


class OwnedEndpointTransport(PinnedAsyncHTTPTransport):
    """A listed private_hosts request may reach a private address, still pinned to the address
    checked, and never one never_admitted_reason refuses.
    """

    allowed_methods = frozenset({"GET", "POST", "DELETE"})

    def __init__(
        self, *, transport_factory: TransportFactory | None = None, private_hosts: PrivateHosts | None = None
    ) -> None:
        super().__init__(
            transport_factory=transport_factory,
            max_connections=_MAX_CONNECTIONS_PER_ADDRESS,
            max_keepalive_connections=20,
            max_pools=_MAX_POOLS,
        )
        self._private_hosts = private_hosts

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        listed = self._private_hosts is not None and self._private_hosts.admits(url.host, url.port, url.scheme)
        try:
            target = await validate_retrieval_target(str(url), allow_private=listed)
        except RetrievalTargetError as exc:
            raise PinnedTransportError(f"endpoint refused: {exc}") from None
        if listed:
            for address in target.addresses:
                if (reason := never_admitted_reason(address)) is not None:
                    raise PinnedTransportError(f"endpoint refused: destination resolves to {reason}")
        request.extensions = {**request.extensions, PINNED_TARGET_EXTENSION: target}
        return await super().handle_async_request(request)


# An httpx client's connections belong to the loop that opened them.
_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()


def _new_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=OwnedEndpointTransport(), follow_redirects=False, timeout=_TIMEOUT, cookies=NoCookieJar()
    )


def owned_endpoint_http_client() -> httpx.AsyncClient:
    """Outside a running loop the client is new and unshared, since kwargs are sometimes resolved
    where nothing dials.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return _new_http_client()
    client = _clients.get(loop)
    if client is None or client.is_closed:
        client = _new_http_client()
        _clients[loop] = client
    return client


def _as_httpx2_error(exc: httpx.TransportError, request: httpx2.Request) -> httpx2.TransportError:
    """Keeps the error kind so the SDK still tells a timeout from a refused connection."""
    for cls in type(exc).__mro__:
        counterpart = getattr(httpx2, cls.__name__, None)
        if isinstance(counterpart, type) and issubclass(counterpart, httpx2.TransportError):
            return counterpart(str(exc), request=request)
    return httpx2.TransportError(str(exc), request=request)


class _HttpxRequestStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx2.AsyncByteStream) -> None:
        self._stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._stream:
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


class _Httpx2ResponseStream(httpx2.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, request: httpx2.Request) -> None:
        self._stream = stream
        self._request = request

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._stream:
                yield chunk
        except httpx.TransportError as exc:
            raise _as_httpx2_error(exc, self._request) from exc

    async def aclose(self) -> None:
        await self._stream.aclose()


class _Httpx2Bridge(httpx2.AsyncBaseTransport):
    def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if not isinstance(request.stream, httpx2.AsyncByteStream):
            raise httpx2.TransportError("request stream must be asynchronous", request=request)
        bridged = httpx.Request(
            method=request.method,
            url=str(request.url),
            headers=request.headers.raw,
            stream=_HttpxRequestStream(request.stream),
            extensions=request.extensions,
        )
        try:
            response = await self._transport.handle_async_request(bridged)
        except httpx.TransportError as exc:
            raise _as_httpx2_error(exc, request) from exc
        if not isinstance(response.stream, httpx.AsyncByteStream):
            raise httpx2.TransportError("response stream must be asynchronous", request=request)
        return httpx2.Response(
            status_code=response.status_code,
            headers=response.headers.raw,
            stream=_Httpx2ResponseStream(response.stream, request),
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._transport.aclose()


class OwnedEndpointHttpx2Transport(_Httpx2Bridge):
    """Each client takes a new one, since closing a client closes its transport."""

    def __init__(
        self, *, transport_factory: TransportFactory | None = None, private_hosts: PrivateHosts | None = None
    ) -> None:
        super().__init__(OwnedEndpointTransport(transport_factory=transport_factory, private_hosts=private_hosts))


class OwnedEndpointSyncTransport(httpx.BaseTransport):
    """The response body is read whole because the loop only runs while a request is being sent; not
    for a thread that already runs a loop.
    """

    def __init__(
        self,
        *,
        transport_factory: TransportFactory | None = None,
        total_seconds: float = 60.0,
        max_bytes: int = 1024 * 1024,
    ) -> None:
        self._transport_factory = transport_factory
        # Bounds the request and the whole answer, where the client's own timeout bounds one read.
        self._total_seconds = total_seconds
        self._max_bytes = max_bytes
        self._local = threading.local()

    def _loop_and_transport(self) -> tuple[asyncio.AbstractEventLoop, OwnedEndpointTransport]:
        loop: asyncio.AbstractEventLoop | None = getattr(self._local, "loop", None)
        if loop is None or loop.is_closed():
            loop = asyncio.new_event_loop()
            self._local.loop = loop
            self._local.transport = OwnedEndpointTransport(transport_factory=self._transport_factory)
        return loop, self._local.transport

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        loop, transport = self._loop_and_transport()
        body = request.read()
        headers = httpx.Headers(request.headers.raw)
        headers["accept-encoding"] = "gzip, deflate"
        deadline = NetworkDeadline(self._total_seconds)

        async def send() -> tuple[httpx.Response, bytes]:
            bridged = httpx.Request(
                method=request.method,
                url=request.url,
                headers=headers,
                content=body,
                extensions=request.extensions,
            )
            response = await transport.handle_async_request(bridged)
            answer = await read_capped_decoded_body(response, deadline=deadline, max_bytes=self._max_bytes)
            if answer.truncated:
                raise httpx.ReadError(f"the endpoint answered with more than {self._max_bytes} bytes")
            return response, answer.content

        try:
            response, content = loop.run_until_complete(deadline.run(send))
        except NetworkDeadlineExceeded as exc:
            raise httpx.ReadTimeout("the endpoint answered for longer than its deadline") from exc
        except ContentDecodingError as exc:
            raise httpx.ReadError(str(exc)) from exc
        # The content is already decoded, so its headers no longer describe it.
        returned = httpx.Headers(
            [
                (key, value)
                for key, value in response.headers.multi_items()
                if key.lower() not in {"content-encoding", "content-length", "transfer-encoding"}
            ]
        )
        return httpx.Response(
            status_code=response.status_code,
            headers=returned,
            content=content,
            extensions={key: value for key, value in response.extensions.items() if key != "network_stream"},
        )

    def close(self) -> None:
        loop: asyncio.AbstractEventLoop | None = getattr(self._local, "loop", None)
        if loop is not None and not loop.is_closed():
            loop.run_until_complete(self._local.transport.aclose())
            loop.close()


_httpx2_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx2.AsyncClient]" = (
    weakref.WeakKeyDictionary()
)


def _new_httpx2_client() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        transport=OwnedEndpointHttpx2Transport(),
        follow_redirects=False,
        timeout=_HTTPX2_TIMEOUT,
        cookies=NoCookieJar(),
    )


def _owned_endpoint_httpx2_client() -> httpx2.AsyncClient:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return _new_httpx2_client()
    client = _httpx2_clients.get(loop)
    if client is None or client.is_closed:
        client = _new_httpx2_client()
        _httpx2_clients[loop] = client
    return client


def owned_endpoint_sdk_client(provider: LLMProvider) -> httpx.AsyncClient | httpx2.AsyncClient:
    if provider.value in TENANT_ENDPOINT_HTTPX2_PROVIDERS:
        return _owned_endpoint_httpx2_client()
    return owned_endpoint_http_client()
