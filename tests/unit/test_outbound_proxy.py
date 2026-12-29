"""The calls to otari.ai go through the proxy the standard environment variables name."""

import socket
import threading
import uuid
from collections.abc import Iterator

import pytest

from gateway.adapters import feedback_delivery_adapter
from gateway.adapters.feedback_delivery_adapter import ReceiverFeedbackDeliveryAdapter
from gateway.core.outbound_proxy import environment_proxy
from gateway.exceptions.feedback_exceptions import FeedbackDeliveryError
from gateway.log_config import logger
from gateway.services.providers._platform_connect import PlatformClient, PlatformProtocolError
from gateway.services.update_check._client import UpdateCheckFailedError, send_check

_PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


@pytest.fixture(autouse=True)
def _no_proxy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def proxy() -> Iterator[tuple[str, list[str]]]:
    """A proxy on loopback that records each request line and answers 502, so nothing leaves the machine."""
    server = socket.create_server(("127.0.0.1", 0))
    seen: list[str] = []

    def serve() -> None:
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            with connection:
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = connection.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                head, _, body = data.partition(b"\r\n\r\n")
                # Read the whole body first: closing on unread bytes resets the connection before the 502 is read.
                length = next(
                    (
                        int(line.split(b":", 1)[1])
                        for line in head.split(b"\r\n")
                        if line.lower().startswith(b"content-length:")
                    ),
                    0,
                )
                while len(body) < length and (chunk := connection.recv(4096)):
                    body += chunk
                seen.append(head.split(b"\r\n", 1)[0].decode())
                connection.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.getsockname()[1]}", seen
    # On Linux, close() alone does not wake the accept() blocked in the thread.
    try:
        server.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    server.close()
    thread.join(timeout=5)


@pytest.mark.parametrize(
    ("environment", "url", "expected"),
    [
        pytest.param({}, "https://api.otari.ai/x", None, id="none-set"),
        pytest.param({"HTTPS_PROXY": "http://p:3128"}, "https://api.otari.ai/x", "http://p:3128", id="https"),
        pytest.param({"https_proxy": "http://p:3128"}, "https://api.otari.ai/x", "http://p:3128", id="lowercase"),
        pytest.param({"HTTP_PROXY": "http://p:3128"}, "https://api.otari.ai/x", None, id="http-only-for-https"),
        pytest.param({"HTTP_PROXY": "http://p:3128"}, "http://otari.test/x", "http://p:3128", id="http"),
        pytest.param({"ALL_PROXY": "http://p:3128"}, "https://api.otari.ai/x", "http://p:3128", id="all"),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "otari.ai"}, "https://api.otari.ai/x", None, id="no-proxy"
        ),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "example.com"},
            "https://api.otari.ai/x",
            "http://p:3128",
            id="no-proxy-other-host",
        ),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "example.com, .otari.ai"},
            "https://api.otari.ai/x",
            None,
            id="no-proxy-leading-dot",
        ),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "*"}, "https://api.otari.ai/x", None, id="no-proxy-*"
        ),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "API.otari.ai:443"},
            "https://api.otari.ai/x",
            None,
            id="no-proxy-port-and-case",
        ),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "tari.ai"},
            "https://api.otari.ai/x",
            "http://p:3128",
            id="no-proxy-suffix-is-not-a-domain",
        ),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "10.0.0.0/8"}, "https://10.1.2.3/x", None, id="no-proxy-cidr"
        ),
        pytest.param(
            {"HTTPS_PROXY": "http://p:3128", "NO_PROXY": "10.0.0.0/8"},
            "https://192.168.1.1/x",
            "http://p:3128",
            id="no-proxy-cidr-other-network",
        ),
        pytest.param(
            {"HTTP_PROXY": "http://p:3128", "NO_PROXY": "[::1]:8000"}, "http://[::1]:8000/x", None, id="no-proxy-ipv6"
        ),
        pytest.param(
            {"HTTPS_PROXY": "proxy.corp:3128"}, "https://api.otari.ai/x", "http://proxy.corp:3128", id="no-scheme"
        ),
        pytest.param(
            {"HTTPS_PROXY": "10.0.0.1:3128"}, "https://api.otari.ai/x", "http://10.0.0.1:3128", id="no-scheme-ip"
        ),
        pytest.param({"HTTPS_PROXY": "http://p:abc"}, "https://api.otari.ai/x", None, id="malformed"),
        pytest.param({"HTTPS_PROXY": "socks5://p:1080"}, "https://api.otari.ai/x", None, id="socks-ignored"),
    ],
)
def test_the_proxy_is_read_from_the_standard_variables(
    monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], url: str, expected: str | None
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert environment_proxy(url) == expected


def test_a_socks_proxy_is_named_by_its_scheme_alone(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "socks5://user:hunter2@p:1080")
    logger.addHandler(caplog.handler)
    try:
        assert environment_proxy("https://api.otari.ai/x") is None
    finally:
        logger.removeHandler(caplog.handler)

    assert [record.getMessage() for record in caplog.records] == [
        "Ignoring a socks5 proxy for an outbound request: only HTTP proxies are supported"
    ]


def test_a_malformed_proxy_is_ignored_without_its_value(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://user:hunter2@p:abc")
    logger.addHandler(caplog.handler)
    try:
        assert environment_proxy("https://api.otari.ai/x") is None
    finally:
        logger.removeHandler(caplog.handler)

    assert [record.getMessage() for record in caplog.records] == [
        "Ignoring a proxy setting for an outbound request that is not a URL"
    ]


@pytest.mark.asyncio
async def test_a_malformed_proxy_leaves_connect_otari_ai_unreachable_not_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://p:abc")
    unused = socket.create_server(("127.0.0.1", 0))
    port = unused.getsockname()[1]
    unused.close()

    with pytest.raises(PlatformProtocolError):
        await PlatformClient(f"http://127.0.0.1:{port}").request_code("gateway")


@pytest.mark.asyncio
async def test_connect_otari_ai_goes_through_the_proxy(
    monkeypatch: pytest.MonkeyPatch, proxy: tuple[str, list[str]]
) -> None:
    address, seen = proxy
    monkeypatch.setenv("HTTP_PROXY", address)

    with pytest.raises(PlatformProtocolError):
        await PlatformClient("http://otari.test").request_code("gateway")

    assert seen == ["POST http://otari.test/api/v1/connect/device HTTP/1.1"]


@pytest.mark.asyncio
async def test_the_update_check_goes_through_the_proxy(
    monkeypatch: pytest.MonkeyPatch, proxy: tuple[str, list[str]]
) -> None:
    address, seen = proxy
    monkeypatch.setenv("HTTP_PROXY", address)

    with pytest.raises(UpdateCheckFailedError, match="status 502"):
        await send_check("http://otari.test/api/v1/updates/check", version="0.0.0", install_id=uuid.uuid4())

    assert seen == ["POST http://otari.test/api/v1/updates/check HTTP/1.1"]


@pytest.mark.asyncio
async def test_feedback_tunnels_through_the_proxy(
    monkeypatch: pytest.MonkeyPatch, proxy: tuple[str, list[str]]
) -> None:
    address, seen = proxy
    monkeypatch.setenv("HTTPS_PROXY", address)
    # Never the real intake: were the proxy ignored, this would post to it.
    monkeypatch.setattr(
        feedback_delivery_adapter, "FEEDBACK_RECEIVER", "https://otari.test/api/v1/feedback/submissions"
    )

    with pytest.raises(FeedbackDeliveryError):
        await ReceiverFeedbackDeliveryAdapter().deliver(message="hi", reply_to=None, sender_id=None)

    assert seen == ["CONNECT otari.test:443 HTTP/1.1"]


@pytest.mark.asyncio
async def test_no_proxy_sends_connect_otari_ai_direct(
    monkeypatch: pytest.MonkeyPatch, proxy: tuple[str, list[str]]
) -> None:
    address, seen = proxy
    monkeypatch.setenv("HTTP_PROXY", address)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    # Nothing listens on the port the address names, so a direct call fails without reaching the proxy.
    unused = socket.create_server(("127.0.0.1", 0))
    port = unused.getsockname()[1]
    unused.close()

    with pytest.raises(PlatformProtocolError):
        await PlatformClient(f"http://127.0.0.1:{port}").request_code("gateway")

    assert seen == []
