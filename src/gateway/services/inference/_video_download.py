"""Fetching the bytes of a finished video from the URL its provider returned.

A provider's output URL is not the gateway's: a workspace that points the provider
at its own endpoint chooses what that endpoint reports, so the URL can name the
metadata service, a sidecar, or anything else the gateway can reach and the caller
cannot. The fetch therefore runs through the transport that admits only public
addresses and connects to the address it checked, and it follows no redirect.

One destination needs the provider's own download instead: Gemini's Files API
answers at ``generativelanguage.googleapis.com`` only to a request carrying the
provider's API key, and the download has to go through the endpoint the instance
is configured with. ``google-genai`` reads the file name out of the URL it is
given, so such a URL is passed to it as it is when the instance is one the
deployment ran the job on. Any other URL is an ordinary one and is fetched above,
whatever provider reported it: any-llm's own download for a host it does not
serve with the pinned client would follow redirects and reach an address no check
admitted.

A provider only the deployment can run is held to ``provider_allow_private_hosts``
instead, as every other operator-supplied endpoint is: a self-hosted server may
answer with an address the gateway reaches and a tenant does not.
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
    NoCookieJar,
    PinnedAsyncHTTPTransport,
    PinnedTransportError,
    RetrievalTargetError,
    validate_retrieval_target,
)

# Where Gemini's SDK downloads an output by its name with the provider's key.
GOOGLE_FILES_HOST = "generativelanguage.googleapis.com"
# The provider whose Files API needs the key, and whose SDK reads the name out of the URL.
_GOOGLE_FILES_PROVIDER = LLMProvider.GEMINI
_TIMEOUT = httpx.Timeout(600.0, connect=5.0, pool=10.0)


async def _google_files_output(
    provider: LLMProvider, api_base: str | None, *, operator_instance: bool, output: VideoOutput
) -> VideoOutput | None:
    """The output for Gemini's own download, else ``None``.

    Only a URL on Google's own host is asked for that way. The SDK serves any
    other host with a plain client that follows redirects, so such a URL stays an
    ordinary one and is fetched through the pinned transport. An instance the
    deployment ran the job on downloads from Google's host even where a proxy
    ``api_base`` sits in front of it; a tenant's Gemini does only where it names
    no address of its own.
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
    """The pinned transport, admitting a private destination only where a configured endpoint may name one.

    ``allow_private_hosts`` is the operator's ``provider_allow_private_hosts``, and
    only a provider the deployment configured is given it. Where it is on, every
    address a host resolves to is admitted except the ones never admitted at all
    (the metadata services and the like). Either way the client connects to the
    address this check admitted.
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
    """The output's bytes, through an address the gateway may reach.

    Inline data is decoded. A URL is fetched through the transport that admits only
    public addresses, except a Gemini Files URL on Google's host, which the
    provider's own download serves because it carries the provider's key. Only a
    provider the deployment ran the job on is trusted with ``allow_private_hosts``,
    and ``operator_instance`` says whether that provider is Gemini.
    """
    if output.b64_data is not None:
        try:
            # Strict, so a stray character fails rather than being dropped; whitespace is line wrapping.
            return base64.b64decode("".join(output.b64_data.split()), validate=True)
        except ValueError as exc:  # binascii.Error, or non-ASCII input
            raise ProviderError("Video output's inline data is not valid base64.") from exc
    if output.url is None:
        raise InvalidRequestError("Video output has neither a URL nor inline data to download.")
    api_base = _api_base(kwargs)
    ask = await _google_files_output(provider, api_base, operator_instance=operator_instance, output=output)
    if ask is not None:
        return await adownload_video(provider, ask, **kwargs)
    async with httpx.AsyncClient(
        transport=_VideoTransport(allow_private_hosts=allow_private_hosts),
        follow_redirects=False,
        timeout=_TIMEOUT,
        cookies=NoCookieJar(),
    ) as client:
        response = await client.get(output.url)
        response.raise_for_status()
    return response.content


def _api_base(kwargs: Mapping[str, Any]) -> str | None:
    api_base = kwargs.get("api_base")
    return api_base if isinstance(api_base, str) else None
