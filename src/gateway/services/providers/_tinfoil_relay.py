"""Relay a client's encrypted Tinfoil request to the enclave, reading only its headers and trailers.

The client attests the enclave itself and encrypts the request body to the
enclave's attested key (EHBP, the Encrypted HTTP Body Protocol), so this relay
holds nothing that decrypts a prompt or a completion. It swaps the caller's
credential for the deployment's Tinfoil key, and reads the model from
``X-Tinfoil-Model`` and the usage from ``X-Tinfoil-Usage-Metrics``, both of
which Tinfoil sends in plaintext for a proxy to meter on. The enclave refuses a
request whose model header disagrees with its body, so the header can be priced.

Before the key goes down a connection, the TLS key the server presented must be
the one a verified attestation names for that host, so the key reaches only an
attested enclave, and the response carries that attestation for the usage row.

A streamed response reports its usage in an HTTP trailer, after the last body
byte. httpx reads trailers off the wire and discards them, so the upstream leg
speaks HTTP/1.1 through h11, which hands them over.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import re
import ssl
import time
from collections import OrderedDict
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Literal
from urllib.parse import urlsplit

import h11
import httpx

from gateway.log_config import logger
from gateway.services.providers._tinfoil_enclave import (
    EnclaveEvidence,
    EnclaveVerificationError,
    TinfoilEnclaveVerifier,
    tls_public_key_fingerprint,
)


class TinfoilRelayError(Exception):
    """The enclave could not be reached, or it broke off its response."""


class TinfoilAnswerLostError(TinfoilRelayError):
    """The enclave received the whole request, and no answer to it arrived.

    Unlike a request that never reached it, this one may have been served and
    billed to the deployment, so it is charged rather than refunded.
    """

    def __init__(self, message: str, *, enclave: EnclaveEvidence) -> None:
        super().__init__(message)
        self.enclave = enclave


class TinfoilEnclaveUnverifiedError(TinfoilRelayError):
    """The server could not be verified as an attested enclave, so nothing was sent to it."""


class TinfoilAttestationQuestionError(Exception):
    """A client asked for the bundle of an enclave or repository this relay does not vouch for."""


@dataclass(frozen=True)
class TinfoilUsage:
    """What ``X-Tinfoil-Usage-Metrics`` reports about one request.

    Tinfoil writes it as ``key=value`` pairs, may add keys between existing
    ones, and leaves out a key it has nothing for, so it is read as a map.
    """

    HEADER = "X-Tinfoil-Usage-Metrics"

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str | None = None
    cached_prompt_tokens: int = 0
    web_search_calls: int = 0
    cost_usd: Decimal | None = None
    other_cost_usd: Decimal | None = None

    @classmethod
    def parse(cls, value: str | None) -> TinfoilUsage | None:
        """Read a usage header, or ``None`` when it is absent or does not report tokens."""
        if not value:
            return None
        fields: dict[str, str] = {}
        for pair in value.split(","):
            key, sep, item = pair.partition("=")
            if sep:
                if key.strip() in fields:
                    # A key reported twice is a report that cannot be trusted either way.
                    return None
                fields[key.strip()] = item.strip()
        prompt = _count(fields.get("prompt"))
        completion = _count(fields.get("completion"))
        if prompt is None or completion is None:
            return None
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=max(_count(fields.get("total")) or 0, prompt + completion),
            model=fields.get("model") or None,
            cached_prompt_tokens=_count(fields.get("cached_prompt_tokens")) or 0,
            web_search_calls=_count(fields.get("web_search_calls")) or 0,
            cost_usd=_dollars(fields.get("cost_usd")),
            other_cost_usd=_dollars(fields.get("other_cost_usd")),
        )


def _count(value: str | None) -> int | None:
    # ASCII digits only: ``str.isdigit`` also accepts superscripts, which ``int`` refuses.
    if value is None or not value.isascii() or not value.isdigit() or len(value) > 15:
        return None
    return int(value)


# A response nonce: 32 bytes as hex, which an answer carries only when it is encrypted to the client.
_RESPONSE_NONCE = re.compile(r"[0-9a-fA-F]{64}")
# A plain decimal: no exponent, sign or special value, and no more than a cost could be.
_DOLLARS = re.compile(r"[0-9]{1,6}(?:\.[0-9]{1,12})?")


def _dollars(value: str | None) -> Decimal | None:
    if value is None or not _DOLLARS.fullmatch(value):
        return None
    try:
        amount = Decimal(value)
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


@dataclass(frozen=True)
class EnclaveOrigin:
    """An enclave a client asked for in ``X-Tinfoil-Enclave-Url``, held to Tinfoil's inference routers.

    The client names the enclave it attested, and the relay dials it with the
    deployment's Tinfoil key, so the host is held to the routers Tinfoil lists
    at ``https://atc.tinfoil.sh/routers`` (``inference.tinfoil.sh`` and
    ``router-<n>.tinfoil.sh``) rather than to the whole domain: other names on
    it are websites served by third parties, which must never see the key.
    Only an https origin is accepted, with no credentials, no other port and
    no path.
    """

    HEADER = "X-Tinfoil-Enclave-Url"
    HOSTS = re.compile(r"(?:inference|router-[0-9]{1,3})\.tinfoil\.sh")

    host: str

    @classmethod
    def parse(cls, value: str | None) -> EnclaveOrigin | None:
        """The origin ``value`` names, or ``None`` when it is not a Tinfoil enclave this relay dials."""
        if not value:
            return None
        try:
            parts = urlsplit(value.strip())
            port = parts.port
        except ValueError:
            return None
        host = (parts.hostname or "").lower()
        if (
            parts.scheme != "https"
            or parts.username is not None
            or parts.password is not None
            or port not in (None, 443)
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
        ):
            return None
        if not cls.HOSTS.fullmatch(host):
            return None
        return cls(host=host)

    @property
    def url(self) -> str:
        return f"https://{self.host}"


@dataclass
class RelayedResponse:
    """The enclave's answer: its status and headers now, its body as it arrives, its trailers once it ends."""

    status_code: int
    headers: list[tuple[str, str]]
    """Every header the enclave sent, lowercased names, for the caller to choose from."""
    body: AsyncGenerator[bytes, None]
    enclave: EnclaveEvidence
    """The attestation the server's TLS key was verified against before the request was sent."""
    trailers: dict[str, str] = field(default_factory=dict)
    """Filled when ``body`` is exhausted; empty until then, and when the enclave sent none."""
    complete: bool = False
    """Whether the enclave finished the response, as opposed to the body being abandoned or cut off."""

    @property
    def sealed(self) -> bool:
        """Whether the enclave encrypted its answer to the client, which it marks with exactly one response nonce."""
        nonces = [value for name, value in self.headers if name == "ehbp-response-nonce"]
        return len(nonces) == 1 and bool(_RESPONSE_NONCE.fullmatch(nonces[0].strip()))

    @property
    def framed(self) -> bool:
        """Whether the response said where it ends, with a length or chunked framing."""
        encoding = (self.header("transfer-encoding") or "").lower()
        return self.header("content-length") is not None or "chunked" in encoding

    writer: asyncio.StreamWriter | None = field(default=None, repr=False)

    async def aclose(self) -> None:
        """Stop reading and close the connection, whether or not the body was ever read."""
        await self.body.aclose()
        if self.writer is not None:
            self.writer.close()

    def header(self, name: str) -> str | None:
        lowered = name.lower()
        return next((value for key, value in self.headers if key == lowered), None)

    @property
    def usage(self) -> TinfoilUsage | None:
        """The usage the enclave reported, in a header for a whole response or a trailer for a stream.

        Where it reported more than once and the reports differ, the largest is
        taken, so a second report can never lower what a request is charged.
        """
        name = TinfoilUsage.HEADER.lower()
        values = [value for key, value in self.headers if key == name]
        if name in self.trailers:
            values.append(self.trailers[name])
        reports = [report for report in map(TinfoilUsage.parse, values) if report is not None]
        return max(reports, key=lambda report: report.total_tokens, default=None)


class TinfoilRelay:
    """Sends one encrypted request to a Tinfoil enclave and streams its answer back, trailers included.

    Each request opens its own connection and closes it at the end of the
    response. ``port``, ``dial_address`` and ``ssl_context=False``, which dials
    without TLS, exist for tests, which stand in a local enclave and a
    ``verifier`` that vouches for it.
    """

    ATTESTATION_URL = "https://atc.tinfoil.sh/attestation"
    # How long a request whose upload failed waits for an answer the server may have sent early.
    EARLY_ANSWER_SECONDS = 2.0
    API_PREFIX = "/v1/"
    # A bundle is a few hundred KiB; anything far larger is not one.
    MAX_ATTESTATION_BYTES = 4 * 1024 * 1024
    # Long enough that a burst of clients costs one upstream fetch, short enough that a client
    # re-attesting after a key rotation is not handed the bundle it already rejected.
    ATTESTATION_CACHE_SECONDS = 10.0
    ATTESTATION_ERROR_CACHE_SECONDS = 5.0
    # The only repository a client may name, the code Tinfoil's SDKs verify the router against.
    ATTESTATION_REPOS = frozenset({"tinfoilsh/confidential-model-router"})
    _ATTESTATION_CACHE_SIZE = 16
    # At most this many fetches from Tinfoil per window for questions about a named enclave or
    # repository. The default question is left out: its own cache already allows one per window,
    # and it is the one an anonymous caller must not be able to crowd out.
    ATTESTATION_FETCHES_PER_WINDOW = 20
    ATTESTATION_WINDOW_SECONDS = 10.0
    # The routers Tinfoil publishes, the only enclaves a client may ask about by name.
    ROUTERS_URL = "https://atc.tinfoil.sh/routers"
    ROUTERS_CACHE_SECONDS = 300.0
    ROUTERS_ERROR_CACHE_SECONDS = 30.0
    MAX_ROUTERS_BYTES = 64 * 1024

    def __init__(
        self,
        *,
        connect_timeout: float = 10.0,
        read_timeout: float = 600.0,
        ssl_context: ssl.SSLContext | Literal[False] | None = None,
        port: int = 443,
        dial_address: str | None = None,
        attestation_client: httpx.AsyncClient | None = None,
        verifier: TinfoilEnclaveVerifier | None = None,
    ) -> None:
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._ssl_context: ssl.SSLContext | None = (
            None if ssl_context is False else ssl_context or _default_ssl_context()
        )
        self._port = port
        self._dial_address = dial_address
        self._attestation_client = attestation_client
        self._verifier = verifier or TinfoilEnclaveVerifier()
        # Each bound to the event loop that made it, so they are made again on another.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._own_client: httpx.AsyncClient | None = None
        self._attestations: OrderedDict[str, tuple[float, tuple[int, str | None, bytes]]] = OrderedDict()
        self._fetching: dict[str, asyncio.Future[tuple[int, str | None, bytes]]] = {}
        self._fetch_times: list[float] = []
        # Until when the router list may be used, and the list; the last one fetched outlives a failed refresh.
        self._routers: tuple[float, frozenset[str] | None] = (0.0, None)
        self._routers_known: frozenset[str] | None = None
        self._routers_fetching: asyncio.Future[frozenset[str] | None] | None = None

    def configure(self, *, connect_timeout: float, read_timeout: float) -> None:
        """Set how long a connection may take to open, and how long an enclave may go silent."""
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout

    async def send(
        self,
        origin: EnclaveOrigin,
        path: str,
        headers: Sequence[tuple[str, str]],
        body: bytes,
        *,
        deadline: float | None = None,
    ) -> RelayedResponse:
        """POST ``body`` to ``path`` under the enclave's API and return once its response headers arrive.

        ``deadline`` is the ``time.monotonic()`` by which the whole response must
        have arrived; past it the body raises, so a stream cannot outlive the
        budget hold it was admitted on.

        Raises:
            TinfoilEnclaveUnverifiedError: the server was not an attested enclave, and nothing was sent.
            TinfoilAnswerLostError: the enclave received the request and no answer arrived.
            TinfoilRelayError: the request never reached the enclave.
        """
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    self._dial_address or origin.host,
                    self._port,
                    ssl=self._ssl_context,
                    server_hostname=origin.host if self._ssl_context is not None else None,
                ),
                timeout=self._connect_timeout,
            )
        except Exception as exc:
            msg = f"could not connect to {origin.host}: {type(exc).__name__}"
            raise TinfoilRelayError(msg) from exc
        try:
            enclave = await self._verified_enclave(origin, writer)
        except BaseException:
            writer.close()
            raise
        connection = h11.Connection(h11.CLIENT)
        try:
            request = h11.Request(
                method="POST",
                target=f"{self.API_PREFIX}{path}",
                headers=[
                    ("Host", origin.host),
                    ("Content-Length", str(len(body))),
                    # A server sends trailers only to a client that says it reads them.
                    ("TE", "trailers"),
                    ("Connection", "close"),
                    *headers,
                ],
            )
            framed = [
                connection.send(request) or b"",
                connection.send(h11.Data(data=body)) or b"",
                connection.send(h11.EndOfMessage()) or b"",
            ]
        except h11.LocalProtocolError as exc:
            writer.close()
            msg = "the request could not be framed"
            raise TinfoilRelayError(msg) from exc
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            writer.close()
            msg = "the request outlasted its deadline before it was sent"
            raise TinfoilRelayError(msg)
        # A write puts bytes on the wire at once, so from here the enclave may have the
        # request: whatever goes wrong next is charged, never refunded.
        reading: asyncio.Future[object] | None = None
        written = False
        try:
            # Read while writing: a server may answer before it has read the whole body, refusing
            # it early, and close, and that answer must be read before the reset that follows it.
            # The read is waiting before the first byte goes out, so the answer wakes it on arrival.
            reading = asyncio.ensure_future(self._next_event(connection, reader, deadline))
            await asyncio.sleep(0)
            writer.writelines(framed)
            written = True
            try:
                await asyncio.wait_for(writer.drain(), timeout=remaining)
            except (ConnectionError, TimeoutError) as write_error:
                try:
                    event = await asyncio.wait_for(asyncio.shield(reading), self.EARLY_ANSWER_SECONDS)
                except Exception:
                    raise write_error from None
            else:
                event = await reading
            while isinstance(event, h11.InformationalResponse):
                event = await self._next_event(connection, reader, deadline)
            if not isinstance(event, h11.Response):
                msg = f"{origin.host} sent no response"
                raise TinfoilRelayError(msg)
        except BaseException as exc:
            if reading is not None and not reading.done():
                reading.cancel()
            writer.close()
            if not written:
                if not isinstance(exc, Exception):
                    raise
                msg = f"the request to {origin.host} was not sent: {type(exc).__name__}"
                raise TinfoilRelayError(msg) from exc
            if not isinstance(exc, Exception):
                # A cancellation after writing is still a request the enclave may serve, so the caller charges it.
                exc.tinfoil_delivered = True  # type: ignore[attr-defined]
                raise
            msg = f"{origin.host} sent no response: {type(exc).__name__}"
            raise TinfoilAnswerLostError(msg, enclave=enclave) from exc
        relayed = RelayedResponse(
            status_code=event.status_code,
            headers=[(name.decode("latin-1").lower(), value.decode("latin-1")) for name, value in event.headers],
            body=_empty(),
            enclave=enclave,
            writer=writer,
        )
        relayed.body = self._body(connection, reader, writer, relayed, deadline)
        return relayed

    async def _verified_enclave(self, origin: EnclaveOrigin, writer: asyncio.StreamWriter) -> EnclaveEvidence:
        """The attestation naming the TLS key this connection's server presented, before anything is written."""
        ssl_object = writer.get_extra_info("ssl_object")
        certificate = ssl_object.getpeercert(binary_form=True) if ssl_object is not None else None
        try:
            presented = tls_public_key_fingerprint(certificate) if certificate else None
            return await self._verifier.evidence(origin.host, presented)
        except EnclaveVerificationError as exc:
            raise TinfoilEnclaveUnverifiedError(str(exc)) from exc
        except ValueError as exc:
            msg = f"{origin.host} presented a certificate that could not be read"
            raise TinfoilEnclaveUnverifiedError(msg) from exc

    async def _body(
        self,
        connection: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        relayed: RelayedResponse,
        deadline: float | None,
    ) -> AsyncGenerator[bytes, None]:
        try:
            while True:
                event = await self._next_event(connection, reader, deadline)
                if isinstance(event, h11.Data):
                    yield bytes(event.data)
                elif isinstance(event, h11.EndOfMessage):
                    relayed.trailers = {
                        name.decode("latin-1").lower(): value.decode("latin-1") for name, value in event.headers
                    }
                    # Without a length or chunked framing, a response ends when the connection does,
                    # so a cut-off one would look whole.
                    relayed.complete = relayed.framed
                    return
                else:
                    msg = f"unexpected event from the enclave: {type(event).__name__}"
                    raise TinfoilRelayError(msg)
        except Exception as exc:
            if isinstance(exc, TinfoilRelayError):
                raise
            msg = f"the enclave broke off its response: {type(exc).__name__}"
            raise TinfoilRelayError(msg) from exc
        finally:
            writer.close()

    async def _next_event(
        self, connection: h11.Connection, reader: asyncio.StreamReader, deadline: float | None
    ) -> object:
        while True:
            event = connection.next_event()
            if event is not h11.NEED_DATA:
                return event
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                msg = "the response outlasted its deadline"
                raise TinfoilRelayError(msg)
            try:
                data = await asyncio.wait_for(
                    reader.read(65536),
                    timeout=self._read_timeout if remaining is None else min(self._read_timeout, remaining),
                )
            except TimeoutError as exc:
                past = deadline is not None and time.monotonic() >= deadline
                msg = "the response outlasted its deadline" if past else "the enclave stopped sending"
                raise TinfoilRelayError(msg) from exc
            connection.receive_data(data)

    async def attestation(self, request_body: bytes | None) -> tuple[int, str | None, bytes]:
        """Fetch Tinfoil's attestation bundle for a client, which verifies it itself.

        A bundle is public, and checked by the client against AMD's root and
        Sigstore's trust anchor, so a relay can withhold one but not forge one.
        A client asking for a specific enclave or repository POSTs a JSON body
        naming them, and only an enclave this relay dials and a repository in
        ``ATTESTATION_REPOS`` are asked about, so the questions are few and every
        answer is cached: ``ATTESTATION_CACHE_SECONDS`` for a bundle,
        ``ATTESTATION_ERROR_CACHE_SECONDS`` for a refusal, with one upstream
        fetch at a time per question. An answer larger than
        ``MAX_ATTESTATION_BYTES`` is refused.

        An enclave is asked about only when it is on the router list Tinfoil
        publishes, so a caller cannot spend the fetches on names nobody serves.

        Raises:
            TinfoilAttestationQuestionError: the client named another enclave or repository.
            TinfoilRelayError: the bundle could not be fetched.
        """
        payload = self._attestation_question(request_body)
        key = json.dumps(payload, sort_keys=True)
        self._bind_loop()
        if "enclaveUrl" in payload:
            routers = await self._published_routers()
            if routers is None:
                msg = "could not fetch Tinfoil's router list"
                raise TinfoilRelayError(msg)
            if payload["enclaveUrl"].removeprefix("https://") not in routers:
                msg = "enclaveUrl must name one of the routers Tinfoil publishes"
                raise TinfoilAttestationQuestionError(msg)
        cached = self._attestations.get(key)
        if cached is not None and cached[0] > time.monotonic():
            self._attestations.move_to_end(key)
            return cached[1]
        pending = self._fetching.get(key)
        if pending is not None:
            return await asyncio.shield(pending)
        if payload:
            now = time.monotonic()
            self._fetch_times = [at for at in self._fetch_times if at > now - self.ATTESTATION_WINDOW_SECONDS]
            if len(self._fetch_times) >= self.ATTESTATION_FETCHES_PER_WINDOW:
                if cached is not None:
                    return cached[1]
                msg = "too many attestation fetches; try again shortly"
                raise TinfoilRelayError(msg)
            self._fetch_times.append(now)
        future: asyncio.Future[tuple[int, str | None, bytes]] = asyncio.get_running_loop().create_future()
        self._fetching[key] = future
        try:
            answer = await self._fetch_attestation(payload)
        except BaseException as exc:
            # The waiters get the failure, not this caller's own cancellation.
            shared = exc if isinstance(exc, Exception) else TinfoilRelayError("the attestation fetch was abandoned")
            future.set_exception(shared)
            future.exception()  # Marked retrieved, so no waiter-less future logs it.
            raise
        else:
            future.set_result(answer)
            lifetime = self.ATTESTATION_CACHE_SECONDS if answer[0] == 200 else self.ATTESTATION_ERROR_CACHE_SECONDS
            self._attestations[key] = (time.monotonic() + lifetime, answer)
            self._attestations.move_to_end(key)
            while len(self._attestations) > self._ATTESTATION_CACHE_SIZE:
                self._attestations.popitem(last=False)
            return answer
        finally:
            self._fetching.pop(key, None)

    async def _published_routers(self) -> frozenset[str] | None:
        """The router hosts Tinfoil publishes, or ``None`` when no list has been fetched yet.

        Fetched at most once per ``ROUTERS_CACHE_SECONDS``, one fetch at a time; a
        failed refresh keeps the last list for ``ROUTERS_ERROR_CACHE_SECONDS``.
        """
        if self._routers[0] > time.monotonic():
            return self._routers[1]
        if self._routers_fetching is not None:
            return await asyncio.shield(self._routers_fetching)
        future: asyncio.Future[frozenset[str] | None] = asyncio.get_running_loop().create_future()
        self._routers_fetching = future
        routers: frozenset[str] | None
        try:
            routers = await self._fetch_routers()
        except Exception as exc:
            logger.warning("Could not fetch Tinfoil's router list: %s", exc)
            routers = self._routers_known
            self._routers = (time.monotonic() + self.ROUTERS_ERROR_CACHE_SECONDS, routers)
        else:
            self._routers_known = routers
            self._routers = (time.monotonic() + self.ROUTERS_CACHE_SECONDS, routers)
        finally:
            self._routers_fetching = None
            if not future.done():
                future.set_result(self._routers[1])
        return routers

    async def _fetch_routers(self) -> frozenset[str]:
        client = self._attestation_http_client()
        try:
            response = await client.get(self.ROUTERS_URL, follow_redirects=False)
        except httpx.HTTPError as exc:
            msg = f"could not fetch the router list: {type(exc).__name__}"
            raise TinfoilRelayError(msg) from exc
        if response.status_code != 200 or len(response.content) > self.MAX_ROUTERS_BYTES:
            msg = f"the router list answered {response.status_code}"
            raise TinfoilRelayError(msg)
        listed = response.json()
        if not isinstance(listed, list):
            msg = "the router list is not a list"
            raise TinfoilRelayError(msg)
        hosts = (EnclaveOrigin.parse(f"https://{item}") for item in listed if isinstance(item, str))
        return frozenset(origin.host for origin in hosts if origin is not None)

    def forget_attestations(self) -> None:
        """Drop every cached bundle, as after an enclave's key rotated and its bundle changed with it."""
        self._attestations.clear()

    def _attestation_question(self, request_body: bytes | None) -> dict[str, str]:
        """The enclave and repository a client asks about, normalized; refused unless this relay vouches for both."""
        if not request_body:
            return {}
        try:
            asked = json.loads(request_body)
        except ValueError as exc:
            msg = "An attestation request body must be JSON"
            raise TinfoilAttestationQuestionError(msg) from exc
        if not isinstance(asked, Mapping):
            msg = "An attestation request body must be a JSON object"
            raise TinfoilAttestationQuestionError(msg)
        payload: dict[str, str] = {}
        enclave = asked.get("enclaveUrl")
        if enclave:
            raw = enclave if isinstance(enclave, str) and "://" in enclave else f"https://{enclave}"
            origin = EnclaveOrigin.parse(raw) if isinstance(enclave, str) else None
            if origin is None:
                msg = "enclaveUrl must name one of Tinfoil's inference routers"
                raise TinfoilAttestationQuestionError(msg)
            payload["enclaveUrl"] = origin.url
        repo = asked.get("repo")
        if repo:
            if not isinstance(repo, str) or repo not in self.ATTESTATION_REPOS:
                msg = "repo must be Tinfoil's model router"
                raise TinfoilAttestationQuestionError(msg)
            payload["repo"] = repo
        return payload

    def _bind_loop(self) -> None:
        """Start the cache's per-loop state again when called from another event loop."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._own_client = None
            self._fetching.clear()
            self._routers_fetching = None

    def _attestation_http_client(self) -> httpx.AsyncClient:
        if self._attestation_client is not None:
            return self._attestation_client
        if self._own_client is None:
            self._own_client = httpx.AsyncClient(timeout=self._connect_timeout * 3, verify=_default_ssl_context())
        return self._own_client

    async def _fetch_attestation(self, payload: dict[str, str]) -> tuple[int, str | None, bytes]:
        client = self._attestation_http_client()
        try:
            request = client.build_request("POST" if payload else "GET", self.ATTESTATION_URL, json=payload or None)
            response = await client.send(request, stream=True, follow_redirects=False)
            try:
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    content += chunk
                    if len(content) > self.MAX_ATTESTATION_BYTES:
                        msg = "the attestation bundle is larger than any bundle should be"
                        raise TinfoilRelayError(msg)
            finally:
                with contextlib.suppress(Exception):
                    await response.aclose()
        except httpx.HTTPError as exc:
            msg = f"could not fetch the attestation bundle: {type(exc).__name__}"
            raise TinfoilRelayError(msg) from exc
        return response.status_code, response.headers.get("content-type"), bytes(content)


@functools.cache
def _default_ssl_context() -> ssl.SSLContext:
    """One verifying TLS context for every relay, since building one loads the CA store on the event loop."""
    return ssl.create_default_context()


async def _empty() -> AsyncGenerator[bytes, None]:
    return
    yield
