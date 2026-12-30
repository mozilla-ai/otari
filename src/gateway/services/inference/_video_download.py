"""A provider's output URL is untrusted and can name the metadata service, so the fetch admits only
public addresses and follows no redirect.
"""

import base64
from collections.abc import Mapping
from typing import Any

import httpx
from any_llm import LLMProvider, adownload_video
from any_llm.exceptions import InvalidRequestError, ProviderError
from any_llm.types.video import VideoOutput

from gateway.services.providers import OwnedEndpointTransport
from gateway.services.url_safety import never_admitted_reason
from gateway.services.web_retrieval_network import (
    PINNED_TARGET_EXTENSION,
    ContentDecodingError,
    NetworkDeadline,
    NetworkDeadlineExceeded,
    NoCookieJar,
    PinnedAsyncHTTPTransport,
    PinnedTransportError,
    RetrievalTargetError,
    read_capped_decoded_body,
    validate_retrieval_target,
)

GOOGLE_FILES_HOST = "generativelanguage.googleapis.com"
# Gemini's Files API needs the provider key, and its SDK reads the file name out of the URL.
_GOOGLE_FILES_PROVIDER = LLMProvider.GEMINI
_TIMEOUT = httpx.Timeout(600.0, connect=5.0, pool=10.0)
# One deadline for the whole answer, so a trickle of bytes cannot hold it open past this.
_TOTAL_SECONDS = 600.0
# The endpoint names the output URL, and a video of no real length fits in this.
MAX_OUTPUT_BYTES = 256 * 1024 * 1024


class VideoOutputTooLargeError(ProviderError):
    """A video the provider holds is past the size this gateway downloads."""


class VideoDownloadDeadlineExceeded(httpx.ReadTimeout):
    """The whole download outran its deadline, so asking for another address would only start it over."""


async def _google_files_output(
    provider: LLMProvider, api_base: str | None, *, operator_instance: bool, output: VideoOutput
) -> VideoOutput | None:
    """The SDK serves any non-Google host with a plain client that follows redirects, so only a URL
    on Google's host is downloaded that way.
    """
    if provider is not _GOOGLE_FILES_PROVIDER or output.url is None:
        return None
    if not operator_instance and api_base is not None:
        return None
    try:
        if httpx.URL(output.url).host != GOOGLE_FILES_HOST:
            return None
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    await validate_retrieval_target(f"https://{GOOGLE_FILES_HOST}")
    return output


class _VideoTransport(OwnedEndpointTransport):
    """Private destinations are admitted only for a configured endpoint, never the metadata
    services; the client connects to the address it checked.
    """

    def __init__(self, *, allow_private_hosts: bool) -> None:
        super().__init__()
        self._allow_private_hosts = allow_private_hosts

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not self._allow_private_hosts:
            return await super().handle_async_request(request)
        try:
            target = await validate_retrieval_target(str(request.url), allow_private=True)
        except RetrievalTargetError as exc:
            raise PinnedTransportError(f"endpoint refused: {exc}") from None
        for address in target.addresses:
            if (reason := never_admitted_reason(address)) is not None:
                raise PinnedTransportError(f"endpoint refused: destination resolves to {reason}")
        request.extensions = {**request.extensions, PINNED_TARGET_EXTENSION: target}
        return await PinnedAsyncHTTPTransport.handle_async_request(self, request)


async def download_output(
    output: VideoOutput,
    provider: LLMProvider,
    kwargs: dict[str, Any],
    *,
    allow_private_hosts: bool = False,
    operator_instance: bool = False,
) -> bytes:
    if output.b64_data is not None:
        text = "".join(output.b64_data.split())
        if len(text) // 4 * 3 - text[-2:].count("=") > MAX_OUTPUT_BYTES:
            raise _too_large()
        try:
            # Strict, so a stray character fails rather than being dropped; whitespace is line wrapping.
            return base64.b64decode(text, validate=True)
        except ValueError as exc:  # binascii.Error, or non-ASCII input
            raise ProviderError("Video output's inline data is not valid base64.") from exc
    if output.url is None:
        raise InvalidRequestError("Video output has neither a URL nor inline data to download.")
    output_url = output.url
    api_base = _api_base(kwargs)
    ask = await _google_files_output(provider, api_base, operator_instance=operator_instance, output=output)
    if ask is not None:
        content = await adownload_video(provider, ask, **kwargs)
        if len(content) > MAX_OUTPUT_BYTES:
            raise _too_large()
        return content
    async with httpx.AsyncClient(
        transport=_VideoTransport(allow_private_hosts=allow_private_hosts),
        follow_redirects=False,
        timeout=_TIMEOUT,
        cookies=NoCookieJar(),
    ) as client:
        deadline = NetworkDeadline(_TOTAL_SECONDS)

        async def fetch() -> bytes:
            # No decoding is offered, so what arrives is what is counted as it arrives.
            request = client.build_request("GET", output_url, headers={"Accept-Encoding": "identity"})
            response = await client.send(request, stream=True)
            try:
                response.raise_for_status()
                if (declared := response.headers.get("content-length")) is not None and declared.isdigit():
                    if int(declared) > MAX_OUTPUT_BYTES:
                        raise _too_large()
                body = await read_capped_decoded_body(response, deadline=deadline, max_bytes=MAX_OUTPUT_BYTES)
            finally:
                await response.aclose()
            if body.truncated:
                raise _too_large()
            return body.content

        try:
            return await deadline.run(fetch)
        except NetworkDeadlineExceeded as exc:
            raise VideoDownloadDeadlineExceeded("the video took longer than its deadline") from exc
        except ContentDecodingError as exc:
            raise ProviderError("The video's address answered in an encoding Otari does not read.") from exc


def _too_large() -> VideoOutputTooLargeError:
    # The URL is a signed secret, so the reason names the limit and never the URL.
    return VideoOutputTooLargeError(
        f"The video is larger than {MAX_OUTPUT_BYTES // (1024 * 1024)} MiB, the largest Otari downloads."
    )


def _api_base(kwargs: Mapping[str, Any]) -> str | None:
    api_base = kwargs.get("api_base")
    return api_base if isinstance(api_base, str) else None
