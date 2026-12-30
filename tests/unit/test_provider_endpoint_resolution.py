import asyncio
import gzip
import http.server
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

import httpx
import httpx2
import pytest
from anthropic import AsyncAnthropic
from any_llm import LLMProvider
from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig
from gateway.services import provider_kwargs
from gateway.services.provider_kwargs import ResolvedProvider, apply_endpoint_defaults, resolve_provider_selector
from gateway.services.providers import (
    OwnedEndpoint,
    _provider_endpoint_cache,
    owned_endpoint_http_client,
    owned_endpoint_sdk_client,
)
from gateway.services.providers._owned_endpoint_network import (
    OwnedEndpointAddressError,
    OwnedEndpointSyncTransport,
    OwnedEndpointTransport,
    _Httpx2Bridge,
    check_owned_endpoint_api_base,
)
from gateway.services.web_retrieval_network import PinnedTransportError

WORKSPACE = uuid.uuid4()
OTHER_WORKSPACE = uuid.uuid4()


def _endpoint(api_base: str = "https://1.1.1.1/v1", defaults: dict[str, object] | None = None) -> OwnedEndpoint:
    return OwnedEndpoint(
        id=uuid.uuid4(), provider="openai", api_base=api_base, api_key="sk-own", default_params=dict(defaults or {})
    )


@pytest.fixture(autouse=True)
def _cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(_provider_endpoint_cache, "_shared", {WORKSPACE: {"box": _endpoint("https://1.1.1.1/ws")}})
    monkeypatch.setattr(
        _provider_endpoint_cache, "_per_user", {WORKSPACE: {"alice": {"box": _endpoint("https://1.1.1.1/alice")}}}
    )
    yield


def _config(*, enabled: bool = True) -> GatewayConfig:
    return GatewayConfig(providers={}, provider_endpoints_enabled=enabled)


def _resolve(selector: str, user_id: str | None = "alice", **kwargs: object) -> ResolvedProvider:
    options: dict[str, object] = {"workspace_id": WORKSPACE, "owned_endpoints": True, **kwargs}
    return resolve_provider_selector(_config(), selector, user_id, **options)  # type: ignore[arg-type]


def test_a_users_endpoint_shadows_the_workspaces() -> None:
    resolved = _resolve("box:qwen3")
    assert resolved.instance == "box"
    assert resolved.dispatch_model == "openai:qwen3"
    assert resolved.kwargs == {"api_base": "https://1.1.1.1/alice", "api_key": "sk-own"}
    assert resolved.owned_endpoint is not None


def test_other_callers_in_the_workspace_reach_the_workspaces_endpoint() -> None:
    assert _resolve("box:qwen3", user_id="bob").kwargs["api_base"] == "https://1.1.1.1/ws"
    assert _resolve("box:qwen3", user_id=None).kwargs["api_base"] == "https://1.1.1.1/ws"


def test_another_workspace_does_not_see_it() -> None:
    with pytest.raises((ValueError, AnyLLMError)):
        _resolve("box:qwen3", workspace_id=OTHER_WORKSPACE)


def test_a_caller_that_does_not_opt_in_never_reaches_one() -> None:
    with pytest.raises((ValueError, AnyLLMError)):
        _resolve("box:qwen3", owned_endpoints=False)


def test_nothing_resolves_while_the_deployment_has_endpoints_off() -> None:
    with pytest.raises((ValueError, AnyLLMError)):
        resolve_provider_selector(
            _config(enabled=False), "box:qwen3", "alice", workspace_id=WORKSPACE, owned_endpoints=True
        )


def test_a_configured_instance_keeps_its_name_over_an_endpoint_saved_before_it() -> None:
    config = GatewayConfig(
        providers={"box": {"provider_type": "openai", "api_key": "sk-op"}}, provider_endpoints_enabled=True
    )
    resolved = resolve_provider_selector(config, "box:qwen3", "alice", workspace_id=WORKSPACE, owned_endpoints=True)
    assert resolved.owned_endpoint is None
    assert resolved.kwargs["api_key"] == "sk-op"


def test_a_provider_name_keeps_its_meaning_over_an_endpoint_of_that_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_provider_endpoint_cache, "_shared", {WORKSPACE: {"openai": _endpoint()}})
    resolved = _resolve("openai:gpt-4o", user_id=None)
    assert resolved.owned_endpoint is None
    assert resolved.instance == "openai"


def test_a_hosted_provider_keeps_its_name_over_an_endpoint_of_that_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_provider_endpoint_cache, "_shared", {WORKSPACE: {"acme": _endpoint()}})
    monkeypatch.setattr(provider_kwargs, "_hosted_names", lambda name: "openai" if name == "acme" else None)
    resolved = _resolve("acme:gpt-4o", user_id=None)
    assert resolved.owned_endpoint is None
    assert resolved.instance == "acme"
    assert resolved.dispatch_model == "openai:gpt-4o"


def test_a_keyless_endpoint_gets_the_placeholder_even_with_the_operators_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-operator")
    monkeypatch.setattr(
        _provider_endpoint_cache,
        "_shared",
        {
            WORKSPACE: {
                "box": OwnedEndpoint(id=uuid.uuid4(), provider="openai", api_base="https://1.1.1.1", api_key=None)
            }
        },
    )
    assert _resolve("box:qwen3", user_id=None).kwargs["api_key"] not in {None, "", "sk-operator"}


def _resolved(**defaults: object) -> ResolvedProvider:
    return ResolvedProvider(
        instance="box", provider=LLMProvider.OPENAI, model="m", kwargs={}, owned_endpoint=_endpoint(defaults=defaults)
    )


def test_defaults_only_fill_fields_the_call_does_not_set() -> None:
    call = apply_endpoint_defaults({"model": "openai:m", "temperature": 0.9}, _resolved(temperature=0.1, top_k=20))
    assert call["temperature"] == 0.9
    assert call["extra_body"] == {"top_k": 20}


def test_defaults_join_an_existing_extra_body_without_overriding_it() -> None:
    call = apply_endpoint_defaults({"extra_body": {"input": "x", "top_k": 1}}, _resolved(top_k=20, seed_hint=3))
    assert call["extra_body"] == {"seed_hint": 3, "input": "x", "top_k": 1}


def test_a_forbidden_default_is_dropped_at_dispatch_too() -> None:
    call = apply_endpoint_defaults({"model": "openai:m"}, _resolved(api_base="http://10.0.0.1", stream=True))
    assert "extra_body" not in call


def test_a_selector_that_is_not_an_endpoint_is_left_alone() -> None:
    plain = ResolvedProvider(instance="openai", provider=LLMProvider.OPENAI, model="m", kwargs={})
    assert apply_endpoint_defaults({"model": "openai:m"}, plain) == {"model": "openai:m"}


@pytest.mark.parametrize(
    "api_base",
    ["http://127.0.0.1:8000/v1", "http://[::ffff:169.254.169.254]/", "http://100.100.100.200/", "ftp://1.1.1.1/"],
)
def test_a_non_public_base_url_is_refused_when_saved(api_base: str) -> None:
    with pytest.raises(OwnedEndpointAddressError):
        asyncio.run(check_owned_endpoint_api_base(api_base))


@pytest.mark.parametrize(
    ("api_base", "points_at_hosted"),
    [("http://127.0.0.1:8000/v1", True), ("http://10.0.0.1/v1", True), ("ftp://1.1.1.1/", False)],
)
def test_only_an_address_refusal_points_at_hosted_providers(api_base: str, points_at_hosted: bool) -> None:
    with pytest.raises(OwnedEndpointAddressError) as refused:
        asyncio.run(check_owned_endpoint_api_base(api_base))
    message = str(refused.value)
    assert message.startswith("endpoint api_base refused: ")
    assert ("added as a hosted provider instead" in message) is points_at_hosted


def test_a_public_ip_literal_is_accepted_without_dns() -> None:
    asyncio.run(check_owned_endpoint_api_base("https://1.1.1.1/v1"))


def test_the_transport_refuses_a_private_destination_before_connecting() -> None:
    async def go() -> None:
        transport = OwnedEndpointTransport()
        try:
            with pytest.raises(PinnedTransportError):
                await transport.handle_async_request(httpx.Request("POST", "http://10.0.0.5/v1/chat/completions"))
        finally:
            await transport.aclose()

    asyncio.run(go())


def test_the_transport_serves_an_endpoint_written_as_ipv4_shorthand() -> None:
    async def go() -> None:
        seen: list[httpx.Request] = []
        transport = _streaming_transport([b"{}"], seen)
        async with httpx.AsyncClient(transport=transport) as client:
            response = await client.post("https://16843009/v1/chat/completions", json={})
        assert response.status_code == 200
        assert [request.url.host for request in seen] == ["1.1.1.1"]
        assert seen[0].headers["Host"] == "16843009"

    asyncio.run(go())


def test_the_client_follows_no_redirect_and_is_shared_within_a_loop() -> None:
    async def go() -> None:
        client = owned_endpoint_http_client()
        assert client.follow_redirects is False
        assert owned_endpoint_http_client() is client

    asyncio.run(go())


def _streaming_transport(chunks: list[bytes], seen: list[httpx.Request]) -> OwnedEndpointTransport:
    async def body() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    return OwnedEndpointTransport(transport_factory=lambda: httpx.MockTransport(handler))


class _ATrickle(httpx.AsyncByteStream):
    """An answer that sends one byte at a time and never stops."""

    def __init__(self, sent: list[int] | None = None) -> None:
        self._sent = sent

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            await asyncio.sleep(0.02)
            if self._sent is not None:
                self._sent.append(1)
            yield b"-"


class _AnAnswer(httpx.AsyncByteStream):
    """One body, sent in one piece, over a transport the sync client can read asynchronously."""

    def __init__(self, content: bytes) -> None:
        self._content = content

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._content


def test_a_sync_endpoint_that_never_stops_answering_is_cut_at_its_deadline() -> None:
    sent: list[int] = []
    transport = OwnedEndpointSyncTransport(
        transport_factory=lambda: httpx.MockTransport(
            lambda request: httpx.Response(200, stream=_ATrickle(sent), request=request)
        ),
        total_seconds=1.0,
    )
    client = httpx.Client(transport=transport)

    started = time.monotonic()
    with pytest.raises(httpx.ReadTimeout):
        client.get("https://1.1.1.1/v1/stream")

    assert time.monotonic() - started < 5.0
    assert sent
    client.close()


def _network_with(answer: Callable[[httpx.Request], Awaitable[httpx.Response]], **kwargs: object) -> httpx.Client:
    """The factory the transport is given stands in for the network, which answers asynchronously."""

    async def handler(request: httpx.Request) -> httpx.Response:
        return await answer(request)

    return httpx.Client(
        transport=OwnedEndpointSyncTransport(
            transport_factory=lambda: httpx.MockTransport(handler),
            **kwargs,  # type: ignore[arg-type]
        )
    )


async def _answered(request: httpx.Request, *, content: bytes, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(200, headers=headers or {}, stream=_AnAnswer(content), request=request)


def test_a_sync_endpoint_answers_a_gzip_body_decoded_and_as_long_as_it_is() -> None:
    packed = gzip.compress(b'{"data": "hello"}')
    client = _network_with(
        lambda request: _answered(
            request, content=packed, headers={"content-encoding": "gzip", "content-length": str(len(packed))}
        ),
        total_seconds=5.0,
    )

    response = client.get("https://1.1.1.1/v1/models")

    assert response.content == b'{"data": "hello"}'
    assert "content-encoding" not in response.headers
    client.close()


def test_a_sync_endpoint_whose_body_unpacks_past_its_bound_is_a_read_error() -> None:
    # A few kilobytes packed from 8 MiB: the decoded body is what the bound counts, as httpx reads it.
    packed = gzip.compress(b"x" * (8 * 1024 * 1024))
    client = _network_with(
        lambda request: _answered(request, content=packed, headers={"content-encoding": "gzip"}),
        total_seconds=5.0,
        max_bytes=1024 * 1024,
    )

    with pytest.raises(httpx.ReadError, match="more than 1048576 bytes"):
        client.get("https://1.1.1.1/v1/models")

    client.close()


def test_a_sync_endpoint_answering_in_an_unsupported_encoding_is_a_read_error() -> None:
    client = _network_with(
        lambda request: _answered(request, content=b"{}", headers={"content-encoding": "br"}),
        total_seconds=5.0,
    )

    with pytest.raises(httpx.ReadError, match="unsupported content encoding"):
        client.get("https://1.1.1.1/v1/models")

    client.close()


@pytest.mark.parametrize("value", [b"caf\xe9", "caf\u00e9 \u2615".encode()], ids=["latin-1", "utf-8"])
def test_a_sync_endpoint_answer_keeps_a_header_that_is_not_ascii(value: bytes) -> None:
    async def answer(request: httpx.Request) -> httpx.Response:
        headers = [(b"content-type", b"application/json"), (b"x-note", value)]
        return httpx.Response(200, headers=headers, stream=_AnAnswer(b"{}"), request=request)

    client = _network_with(answer, total_seconds=5.0)

    response = client.get("https://1.1.1.1/v1/models")

    assert (b"x-note", value) in response.headers.raw
    client.close()


def test_a_sync_endpoint_refusal_with_an_encoding_and_no_body_keeps_its_status() -> None:
    async def answer(request: httpx.Request) -> httpx.Response:
        headers = {"content-encoding": "gzip", "retry-after": "7"}
        return httpx.Response(401, headers=headers, stream=_AnAnswer(b""), request=request)

    client = _network_with(answer, total_seconds=5.0)

    response = client.get("https://1.1.1.1/v1/models")

    assert (response.status_code, response.headers["retry-after"], response.content) == (401, "7", b"")
    client.close()


_ANSWER = b'{"ok": true}'


class _AModelServer(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return None

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Seen-Accept-Encoding", self.headers.get("Accept-Encoding", ""))
        if self.path == "/chunked":
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(_ANSWER), _ANSWER))
            return
        body = gzip.compress(_ANSWER) if self.path == "/gzip" else _ANSWER
        if self.path == "/gzip":
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _ToLoopback(httpx.AsyncBaseTransport):
    """Sends the pinned request to a server on this machine, over a real connection."""

    def __init__(self, port: int) -> None:
        self._port = port
        self._transport = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = f"http://127.0.0.1:{self._port}{request.url.path}"
        local = httpx.Request(request.method, url, headers=request.headers)
        return await self._transport.handle_async_request(local)

    async def aclose(self) -> None:
        await self._transport.aclose()


@pytest.fixture
def model_server() -> Iterator[int]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AModelServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("path", ["/length", "/chunked", "/gzip"])
def test_a_sync_endpoint_answer_arrives_whole_from_a_real_server(model_server: int, path: str) -> None:
    transport = OwnedEndpointSyncTransport(transport_factory=lambda: _ToLoopback(model_server), total_seconds=5.0)

    with httpx.Client(transport=transport) as client:
        response = client.get(f"https://1.1.1.1{path}")

    assert response.json() == {"ok": True}
    assert response.headers["seen-accept-encoding"] == "gzip, deflate"


def _active_leases(transport: OwnedEndpointTransport) -> int:
    return sum(entry.active_responses for entry in transport._pools.values())  # noqa: SLF001


def test_a_streamed_post_arrives_whole_and_gives_its_connection_back() -> None:
    chunks = [b'data: {"n": 1}\n\n', b'data: {"n": 2}\n\n', b"data: [DONE]\n\n"]

    async def go() -> None:
        seen: list[httpx.Request] = []
        transport = _streaming_transport(chunks, seen)
        async with httpx.AsyncClient(transport=transport) as client:
            async with client.stream("POST", "https://1.1.1.1/v1/chat/completions", json={"stream": True}) as response:
                assert _active_leases(transport) == 1
                received = [chunk async for chunk in response.aiter_raw()]
        assert b"".join(received) == b"".join(chunks)
        assert [request.method for request in seen] == ["POST"]
        assert _active_leases(transport) == 0

    asyncio.run(go())


def test_a_stream_closed_early_gives_its_connection_back() -> None:
    async def go() -> None:
        transport = _streaming_transport([b"data: 1\n\n"] * 50, [])
        async with httpx.AsyncClient(transport=transport) as client:
            async with client.stream("POST", "https://1.1.1.1/v1/chat/completions") as response:
                async for _ in response.aiter_raw():
                    break
        assert _active_leases(transport) == 0

    asyncio.run(go())


def test_the_anthropic_sdk_gets_an_httpx2_client_under_the_same_rules() -> None:
    async def go() -> None:
        client = owned_endpoint_sdk_client(LLMProvider.ANTHROPIC)
        assert isinstance(client, httpx2.AsyncClient)
        assert client.follow_redirects is False
        assert isinstance(client._transport, _Httpx2Bridge)  # noqa: SLF001
        assert owned_endpoint_sdk_client(LLMProvider.ANTHROPIC) is client
        assert owned_endpoint_sdk_client(LLMProvider.OPENAI) is owned_endpoint_http_client()

    asyncio.run(go())


def test_the_httpx2_bridge_refuses_a_private_destination_before_connecting() -> None:
    async def go() -> None:
        async with httpx2.AsyncClient(transport=_Httpx2Bridge(OwnedEndpointTransport())) as client:
            with pytest.raises(httpx2.TransportError, match="endpoint refused"):
                await client.post("http://10.0.0.5/v1/messages")

    asyncio.run(go())


def test_a_streamed_post_crosses_the_httpx2_bridge_whole_and_gives_its_connection_back() -> None:
    chunks = [b"event: ping\n\n", b"event: message_stop\n\n"]

    async def go() -> None:
        seen: list[httpx.Request] = []
        transport = _streaming_transport(chunks, seen)
        async with httpx2.AsyncClient(transport=_Httpx2Bridge(transport)) as client:
            async with client.stream("POST", "https://1.1.1.1/v1/messages", json={"stream": True}) as response:
                assert _active_leases(transport) == 1
                received = [chunk async for chunk in response.aiter_raw()]
        assert b"".join(received) == b"".join(chunks)
        assert [request.content for request in seen] == [b'{"stream":true}']
        assert _active_leases(transport) == 0

    asyncio.run(go())


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (httpx.ConnectTimeout, httpx2.ConnectTimeout),
        (httpx.ConnectError, httpx2.ConnectError),
        (httpx.ReadTimeout, httpx2.ReadTimeout),
        (PinnedTransportError, httpx2.TransportError),
    ],
)
def test_a_transport_error_crosses_the_httpx2_bridge_as_its_own_kind(
    raised: type[httpx.TransportError], expected: type[httpx2.TransportError]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise raised("failed", request=request)

    async def go() -> None:
        transport = OwnedEndpointTransport(transport_factory=lambda: httpx.MockTransport(handler))
        async with httpx2.AsyncClient(transport=_Httpx2Bridge(transport)) as client:
            with pytest.raises(expected):
                await client.post("https://1.1.1.1/v1/messages")

    asyncio.run(go())


def test_a_stream_cut_short_crosses_the_httpx2_bridge_as_a_protocol_error() -> None:
    async def body() -> AsyncIterator[bytes]:
        yield b"event: ping\n\n"
        raise httpx.RemoteProtocolError("peer closed connection")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    async def go() -> None:
        transport = OwnedEndpointTransport(transport_factory=lambda: httpx.MockTransport(handler))
        async with httpx2.AsyncClient(transport=_Httpx2Bridge(transport)) as client:
            async with client.stream("POST", "https://1.1.1.1/v1/messages") as response:
                with pytest.raises(httpx2.RemoteProtocolError):
                    async for _ in response.aiter_raw():
                        pass
        assert _active_leases(transport) == 0

    asyncio.run(go())


def test_the_anthropic_sdk_reaches_an_owned_endpoint_through_the_pinned_transport() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": [], "has_more": False, "first_id": None, "last_id": None})

    async def go() -> None:
        transport = OwnedEndpointTransport(transport_factory=lambda: httpx.MockTransport(handler))
        async with httpx2.AsyncClient(transport=_Httpx2Bridge(transport), follow_redirects=False) as http_client:
            sdk = AsyncAnthropic(api_key="sk-own", base_url="https://1.1.1.1", http_client=http_client, max_retries=0)
            await sdk.models.list()

    asyncio.run(go())
    assert [(request.method, str(request.url)) for request in seen] == [("GET", "https://1.1.1.1/v1/models")]
