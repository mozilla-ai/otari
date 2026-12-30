"""The video content fetch: a URL is pinned and refused when private, a Gemini Files URL keeps its key."""

import asyncio
import gzip
from collections.abc import AsyncIterator, Iterator
from functools import partial
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from any_llm import LLMProvider
from any_llm.exceptions import InvalidRequestError, ProviderError
from any_llm.types.video import VideoOutput
from google.genai._transformers import t_file_name

from gateway.services.inference import VideoJobService
from gateway.services.inference import _video_download as gateway_video
from gateway.services.inference._video_download import VideoDownloadDeadlineExceeded, VideoOutputTooLargeError
from gateway.services.providers import OwnedEndpointTransport
from gateway.services.web_retrieval_network import PinnedTransportError

_PRIVATE_URLS = [
    "http://169.254.169.254/latest/meta-data/",
    "http://127.0.0.1:8080/v.mp4",
    "http://[::1]/v.mp4",
    "http://10.0.0.7/v.mp4",
]
_FILES_URL = "https://generativelanguage.googleapis.com/v1beta/files/video_abc:download?alt=media"
_PUBLIC = "93.184.216.34"


@pytest.fixture(autouse=True)
def _public_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve every name publicly, so a test asks no DNS and a private URL is its own literal."""

    async def resolve(_self: Any, host: str, port: int) -> list[str]:
        return ["10.0.0.7"] if host == "llama.acme.internal" else [_PUBLIC]

    monkeypatch.setattr("gateway.services.web_retrieval_network.SystemAddressResolver.resolve", resolve)


class _Recorder(httpx.AsyncBaseTransport):
    """What ``httpx`` builds in a test: it records the address connected to, and connects to nothing.

    ``hosts`` are what is connected to (an IP, as the pinned transport connects),
    ``origins`` what each request was addressed to (host and port).
    """

    hosts: list[str] = []
    origins: list[tuple[str, int | None]] = []

    def __init__(self, *args: Any, stub_connections: bool = False, **kwargs: Any) -> None:
        self.stub_connections = stub_connections

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        _Recorder.origins.append((request.url.host, request.url.port))
        _Recorder.hosts.append(str(request.url.raw_host, "ascii"))
        if self.stub_connections:
            return httpx.Response(200, stream=_Body(b"mp4"), request=request)
        raise httpx.ConnectError("no connection is made in a test", request=request)

    async def aclose(self) -> None:
        return None


class _Stub(httpx.AsyncBaseTransport):
    """Answer every request without connecting anywhere."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_Body(b"mp4"), request=request)


class _Body(httpx.AsyncByteStream):
    def __init__(self, content: bytes) -> None:
        self._content = content

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._content


@pytest.fixture
def connections(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[_Recorder]]:
    """Every connection any transport opens is recorded and answered; every other destination refuses."""
    _Recorder.hosts = []
    _Recorder.origins = []
    with patch.object(httpx, "AsyncHTTPTransport", partial(_Recorder, stub_connections=True)):
        yield _Recorder


@pytest.fixture
def destinations(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[_Recorder]]:
    """Every connection is recorded and refused, so what a download reached is what it asked for."""
    _Recorder.hosts = []
    _Recorder.origins = []
    with patch.object(httpx, "AsyncHTTPTransport", partial(_Recorder, stub_connections=True)):
        yield _Recorder


@pytest.mark.asyncio
async def test_inline_data_is_decoded_without_a_fetch(connections: type[_Recorder]) -> None:
    assert await _download(VideoOutput(b64_data="aGk="), LLMProvider.OPENAI) == b"hi"
    assert connections.hosts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("data", ["aGk", "@@@@", "aGk\u00e9"])
async def test_inline_data_that_is_not_base64_is_the_providers_failure(data: str) -> None:
    with pytest.raises(ProviderError):
        await _download(VideoOutput(b64_data=data), LLMProvider.OPENAI)


@pytest.mark.asyncio
async def test_inline_data_wrapped_over_lines_is_decoded() -> None:
    assert await _download(VideoOutput(b64_data="aGVs\nbG8=\n"), LLMProvider.OPENAI) == b"hello"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "content"), [("aGVsbG8=", b"hello"), ("aGVs\nbG8=\n", b"hello"), ("aGVsbA==", b"hell")]
)
async def test_inline_data_up_to_the_limit_is_decoded(data: str, content: bytes) -> None:
    with patch.object(gateway_video, "MAX_OUTPUT_BYTES", len(content)):
        assert await _download(VideoOutput(b64_data=data), LLMProvider.OPENAI) == content


@pytest.mark.asyncio
@pytest.mark.parametrize("data", ["aGVsbG8=", "aGVsbG8h", "aGVs\nbG8h\n"])
async def test_inline_data_past_the_limit_is_refused_before_it_is_decoded(data: str) -> None:
    decode = patch("base64.b64decode", side_effect=AssertionError("decoded"))
    with patch.object(gateway_video, "MAX_OUTPUT_BYTES", 4), decode:
        with pytest.raises(VideoOutputTooLargeError, match="larger"):
            await _download(VideoOutput(b64_data=data), LLMProvider.OPENAI)


@pytest.mark.asyncio
async def test_the_providers_own_download_is_held_to_the_limit() -> None:
    async def fetch(*_args: Any, **_kwargs: Any) -> bytes:
        return b"hello"

    output = VideoOutput(url=_FILES_URL)
    with patch("gateway.services.inference._video_download.adownload_video", new=fetch):
        with patch.object(gateway_video, "MAX_OUTPUT_BYTES", 5):
            assert await _download(output, LLMProvider.GEMINI) == b"hello"
        with patch.object(gateway_video, "MAX_OUTPUT_BYTES", 4):
            with pytest.raises(VideoOutputTooLargeError, match="larger"):
                await _download(output, LLMProvider.GEMINI)


@pytest.mark.asyncio
async def test_a_download_past_its_total_deadline_says_so() -> None:
    class _Never(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(5)
            raise AssertionError("not cut off")

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Never(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with patch.object(httpx, "AsyncClient", make_client), patch.object(gateway_video, "_TOTAL_SECONDS", 0.05):
        with pytest.raises(VideoDownloadDeadlineExceeded):
            await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI)


@pytest.mark.asyncio
async def test_a_video_labelled_aws_chunked_is_served_as_sent() -> None:
    class _Labelled(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            headers = {"content-encoding": "aws-chunked"}
            return httpx.Response(200, headers=headers, stream=_Body(b"mp4"), request=request)

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Labelled(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with patch.object(httpx, "AsyncClient", make_client):
        assert await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI) == b"mp4"


@pytest.mark.asyncio
async def test_an_output_with_neither_data_nor_url_is_refused() -> None:
    with pytest.raises(InvalidRequestError):
        await _download(VideoOutput(), LLMProvider.OPENAI)


@pytest.mark.asyncio
async def test_a_url_the_gateway_may_reach_is_connected_to_at_the_address_checked(
    connections: type[_Recorder],
) -> None:
    # The recorder answers every request, so a redirect the client followed would be a second one.
    assert await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI) == b"mp4"
    assert connections.hosts == ["93.184.216.34"]
    assert connections.origins == [(_PUBLIC, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("url", _PRIVATE_URLS)
async def test_a_url_the_gateway_may_not_reach_is_refused_before_any_connection(
    connections: type[_Recorder], url: str
) -> None:
    with pytest.raises(PinnedTransportError):
        await _download(VideoOutput(url=url), LLMProvider.OPENAI)
    assert connections.hosts == []


@pytest.mark.asyncio
async def test_an_operator_provider_that_allows_private_hosts_still_refuses_a_metadata_address(
    connections: type[_Recorder],
) -> None:
    with pytest.raises(PinnedTransportError):
        await _download(VideoOutput(url=_PRIVATE_URLS[0]), LLMProvider.OPENAI, allow_private_hosts=True)
    assert connections.hosts == []


@pytest.mark.asyncio
async def test_an_operator_provider_that_allows_private_hosts_reaches_a_private_one_and_otherwise_refuses(
    connections: type[_Recorder],
) -> None:
    output = VideoOutput(url="http://llama.acme.internal/v.mp4")

    assert await _download(output, LLMProvider.OPENAI, allow_private_hosts=True) == b"mp4"
    assert connections.origins == [("10.0.0.7", None)]
    with pytest.raises(PinnedTransportError):
        await _download(output, LLMProvider.OPENAI)


def test_the_fetch_client_is_built_on_the_owned_endpoint_transport() -> None:
    built: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        built.append(kwargs)
        return real_client(transport=_Stub(), **{k: v for k, v in kwargs.items() if k != "transport"})

    async def run() -> bytes:
        with patch.object(httpx, "AsyncClient", make_client):
            return await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI)

    asyncio.run(run())
    assert isinstance(built[0]["transport"], OwnedEndpointTransport)
    assert built[0]["follow_redirects"] is False
    assert built[0]["follow_redirects"] is False


@pytest.mark.asyncio
async def test_a_google_files_output_is_asked_for_by_the_url_the_sdk_reads_its_name_from() -> None:
    asked: list[VideoOutput] = []

    async def fetch(_provider: Any, output: VideoOutput, **_kwargs: Any) -> bytes:
        asked.append(output)
        return b"mp4"

    with patch("gateway.services.inference._video_download.adownload_video", new=fetch):
        assert await _download(VideoOutput(url=_FILES_URL), LLMProvider.GEMINI, api_key="k") == b"mp4"

    assert [output.url for output in asked] == [_FILES_URL]
    # google-genai resolves the file it downloads by splitting the URL on ``files/``.
    assert t_file_name(_FILES_URL) == "video"
    assert asked[0].url is not None and "files/" in asked[0].url


@pytest.mark.asyncio
async def test_an_operator_gemini_instance_downloads_through_its_own_endpoint_whatever_its_api_base(
    destinations: type[_Recorder],
) -> None:
    """A proxy the operator put in front of Gemini serves the Files download too, so the SDK is what fetches it."""
    asked: list[VideoOutput] = []

    async def fetch(_provider: Any, output: VideoOutput, **kwargs: Any) -> bytes:
        asked.append(output)
        assert kwargs["api_base"] == "https://gemini.acme.example"
        return b"mp4"

    with patch("gateway.services.inference._video_download.adownload_video", new=fetch):
        content = await _download(
            VideoOutput(url=_FILES_URL),
            LLMProvider.GEMINI,
            api_base="https://gemini.acme.example",
            operator_instance=True,
        )

    assert content == b"mp4"
    assert [output.url for output in asked] == [_FILES_URL]
    assert destinations.hosts == []


@pytest.mark.asyncio
async def test_an_operator_gemini_instance_fetches_any_other_host_through_the_gateway(
    destinations: type[_Recorder],
) -> None:
    """Any host but Google's is fetched by the gateway, since the SDK's own fetch for one follows redirects."""
    other = "https://cdn.example/v.mp4"

    async def fetch(*_args: Any, **_kwargs: Any) -> bytes:
        raise AssertionError("the provider's own download must not be asked")

    with patch("gateway.services.inference._video_download.adownload_video", new=fetch):
        content = await _download(
            VideoOutput(url=other),
            LLMProvider.GEMINI,
            api_base="https://gemini.acme.example",
            operator_instance=True,
        )

    assert content == b"mp4"
    assert destinations.origins == [(_PUBLIC, None)]


@pytest.mark.asyncio
async def test_a_hosted_gemini_served_on_no_tenant_key_is_an_operator_instance() -> None:
    """A hosted Gemini is the deployment's, so its Files URL goes to the SDK rather than a plain fetch without a key.

    The route decides this from the job's record: a job not recorded as one an
    organization's credential ran is the deployment's, whatever serves it.
    """
    asked: list[VideoOutput] = []

    async def fetch(_provider: Any, output: VideoOutput, **_kwargs: Any) -> bytes:
        asked.append(output)
        return b"mp4"

    with patch("gateway.services.inference._video_download.adownload_video", new=fetch):
        assert await _download(VideoOutput(url=_FILES_URL), LLMProvider.GEMINI, operator_instance=True) == b"mp4"

    assert [output.url for output in asked] == [_FILES_URL]


@pytest.mark.asyncio
async def test_a_tenants_gemini_instance_does_not_reach_a_files_url_through_the_gateway(
    destinations: type[_Recorder],
) -> None:
    """A tenant's proxy is not told to download by URL, so only Google's own host makes the gateway fetch one."""

    async def fetch(*_args: Any, **_kwargs: Any) -> bytes:
        raise AssertionError("the provider's own download must not be asked")

    with patch("gateway.services.inference._video_download.adownload_video", new=fetch):
        assert (
            await _download(VideoOutput(url=_FILES_URL), LLMProvider.GEMINI, api_base="https://gemini.acme.example")
            == b"mp4"
        )

    assert destinations.origins == [(_PUBLIC, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "api_base"),
    [
        (LLMProvider.OPENAI, None),
        (LLMProvider.GEMINI, "https://gemini.acme.example"),
        (LLMProvider.VERTEXAI, None),
    ],
)
async def test_a_files_url_no_provider_download_serves_is_fetched_by_the_gateway(
    destinations: type[_Recorder], provider: LLMProvider, api_base: str | None
) -> None:
    async def fetch(*_args: Any, **_kwargs: Any) -> bytes:
        raise AssertionError("the provider's own download must not be asked")

    with patch("gateway.services.inference._video_download.adownload_video", new=fetch):
        assert await _download(VideoOutput(url=_FILES_URL), provider, api_base=api_base) == b"mp4"

    assert destinations.origins == [(_PUBLIC, None)]


@pytest.mark.asyncio
async def test_an_output_url_larger_than_a_video_can_be_is_not_read_whole() -> None:
    read: list[int] = []

    class _Endless(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_TooLong(read), request=request)

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Endless(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with (
        patch.object(httpx, "AsyncClient", make_client),
        patch.object(gateway_video, "MAX_OUTPUT_BYTES", _CHUNK * 4),
    ):
        with pytest.raises(VideoOutputTooLargeError, match="larger"):
            await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI)

    assert 1 < len(read) < _CHUNKS


@pytest.mark.asyncio
async def test_a_gzip_answer_that_unpacks_past_the_limit_is_refused() -> None:
    """The limit counts what a chunk decodes to, which a compressed answer can multiply."""
    unpacked = gzip.compress(b"x" * 64 * 1024 * 1024)

    class _Compressed(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_Body(unpacked), headers={"content-encoding": "gzip"}, request=request)

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Compressed(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with (
        patch.object(httpx, "AsyncClient", make_client),
        patch.object(gateway_video, "MAX_OUTPUT_BYTES", 1_000),
    ):
        with pytest.raises(VideoOutputTooLargeError, match="larger"):
            await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI)


@pytest.mark.asyncio
async def test_an_answer_with_two_encodings_is_refused() -> None:
    class _Twice(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            packed = gzip.compress(gzip.compress(b"mp4"))
            return httpx.Response(
                200, stream=_Body(packed), headers={"content-encoding": "gzip, gzip"}, request=request
            )

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Twice(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with patch.object(httpx, "AsyncClient", make_client):
        with pytest.raises(ProviderError, match="an encoding Otari does not read"):
            await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI)


class _Trickle(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            await asyncio.sleep(0.02)
            yield b"-"


@pytest.mark.asyncio
async def test_a_video_that_outlasts_its_deadline_is_a_read_timeout() -> None:
    class _Slow(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_Trickle(), request=request)

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Slow(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with (
        patch.object(httpx, "AsyncClient", make_client),
        patch.object(gateway_video, "_TOTAL_SECONDS", 0.2),
    ):
        with pytest.raises(httpx.ReadTimeout, match="longer than its deadline"):
            await asyncio.wait_for(_download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI), 5.0)


@pytest.mark.asyncio
async def test_the_fetch_asks_for_no_content_encoding() -> None:
    asked: list[httpx.Request] = []

    class _Recording(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            asked.append(request)
            return httpx.Response(200, stream=_Body(b"mp4"), request=request)

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Recording(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with patch.object(httpx, "AsyncClient", make_client):
        assert await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI) == b"mp4"

    assert asked[0].headers["accept-encoding"] == "identity"


@pytest.mark.asyncio
async def test_a_declared_length_past_the_limit_is_refused_before_the_body_is_read() -> None:
    read: list[int] = []

    class _Declared(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-length": str(gateway_video.MAX_OUTPUT_BYTES + 1)},
                stream=_TooLong(read),
                request=request,
            )

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Declared(), **{k: v for k, v in kwargs.items() if k != "transport"})

    with patch.object(httpx, "AsyncClient", make_client):
        with pytest.raises(ProviderError, match="larger"):
            await _download(VideoOutput(url="https://cdn.example/v.mp4"), LLMProvider.OPENAI)

    assert read == []


@pytest.mark.asyncio
async def test_a_refusal_never_says_which_url_was_fetched() -> None:
    """A signed output URL is a secret, so a failure names no part of it."""

    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=_Stub(), **{k: v for k, v in kwargs.items() if k != "transport"})

    signed = "https://cdn.example/v.mp4?X-Goog-Signature=secret-token"

    with (
        patch.object(httpx, "AsyncClient", make_client),
        patch.object(gateway_video, "MAX_OUTPUT_BYTES", 2),
    ):
        with pytest.raises(ProviderError) as raised:
            await _download(VideoOutput(url=signed), LLMProvider.OPENAI)

    assert "cdn.example" not in str(raised.value)
    assert "secret-token" not in str(raised.value)


_CHUNK = 1024 * 1024
_CHUNKS = 10


class _TooLong(httpx.AsyncByteStream):
    """A body of well past the cap, which the download must stop reading part way."""

    def __init__(self, read: list[int]) -> None:
        self.read = read

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(_CHUNKS):
            self.read.append(1)
            yield b"x" * _CHUNK


async def _download(
    output: VideoOutput,
    provider: LLMProvider,
    *,
    allow_private_hosts: bool = False,
    operator_instance: bool = False,
    **kwargs: object,
) -> bytes:
    kwargs.setdefault("api_key", "k")
    return await VideoJobService.download_output(
        output,
        provider,
        dict(kwargs),
        allow_private_hosts=allow_private_hosts,
        operator_instance=operator_instance,
    )
