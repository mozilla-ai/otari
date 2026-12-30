"""The Tinfoil relay: what it reads off a usage report, which enclaves it dials, and how it relays a response."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import ssl
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import h11
import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from gateway.services.providers import (
    EnclaveEvidence,
    EnclaveOrigin,
    TinfoilAnswerLostError,
    TinfoilAttestationQuestionError,
    TinfoilEnclaveUnverifiedError,
    TinfoilEnclaveVerifier,
    TinfoilRelay,
    TinfoilRelayError,
    TinfoilUsage,
)
from gateway.services.providers._tinfoil_enclave import tls_public_key_fingerprint

ENCLAVE = EnclaveOrigin(host="inference.tinfoil.sh")
CIPHERTEXT = bytes(range(256)) * 4
EVIDENCE = EnclaveEvidence(
    host="inference.tinfoil.sh",
    tls_public_key="ac" * 32,
    hpke_public_key="3d" * 32,
    measurement_type="https://tinfoil.sh/predicate/sev-snp-guest/v2",
    measurement="2a" * 48,
    release_digest="65" * 32,
    release_tag=None,
    config_repo="tinfoilsh/confidential-model-router",
    verified_at="2026-12-01T09:00:00Z",
    verifier="tinfoil 0.15.0",
)


class VouchingVerifier(TinfoilEnclaveVerifier):
    """Vouches for whatever the relay dials, as a local enclave without TLS has no key to check."""

    async def evidence(self, host: str, tls_public_key: str | None) -> EnclaveEvidence:
        return EVIDENCE


class RefusingVerifier(TinfoilEnclaveVerifier):
    async def evidence(self, host: str, tls_public_key: str | None) -> EnclaveEvidence:
        from gateway.services.providers._tinfoil_enclave import EnclaveVerificationError

        msg = f"{host} presented a TLS key its attestation does not name"
        raise EnclaveVerificationError(msg)


def test_usage_is_read_as_a_map_with_the_optional_keys() -> None:
    usage = TinfoilUsage.parse(
        "prompt=74,completion=71,total=145,model=gpt-oss-120b,cached_prompt_tokens=64,"
        "uncached_prompt_tokens=10,web_search_calls=2,other_cost_usd=0.01,cost_usd=0.0537"
    )

    assert usage == TinfoilUsage(
        prompt_tokens=74,
        completion_tokens=71,
        total_tokens=145,
        model="gpt-oss-120b",
        cached_prompt_tokens=64,
        web_search_calls=2,
        cost_usd=Decimal("0.0537"),
        other_cost_usd=Decimal("0.01"),
    )


def test_usage_without_a_total_adds_its_parts() -> None:
    usage = TinfoilUsage.parse("completion=5,prompt=3")

    assert usage is not None
    assert usage.total_tokens == 8
    assert usage.cost_usd is None


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "prompt=3",
        "completion=5",
        "prompt=-1,completion=5",
        "prompt=x,completion=5",
        "garbage",
        "prompt=\u00b2,completion=5",
        "prompt=" + "9" * 5000 + ",completion=5",
    ],
)
def test_usage_that_reports_no_tokens_is_none(value: str | None) -> None:
    assert TinfoilUsage.parse(value) is None


@pytest.mark.parametrize("cost", ["NaN", "-1", "Infinity", "a lot"])
def test_a_cost_that_is_not_an_amount_is_dropped(cost: str) -> None:
    usage = TinfoilUsage.parse(f"prompt=1,completion=1,cost_usd={cost}")

    assert usage is not None
    assert usage.cost_usd is None


@pytest.mark.parametrize(
    ("value", "host"),
    [
        ("https://inference.tinfoil.sh", "inference.tinfoil.sh"),
        ("https://router-0.tinfoil.sh/", "router-0.tinfoil.sh"),
        ("https://router-12.tinfoil.sh", "router-12.tinfoil.sh"),
        ("https://Inference.Tinfoil.SH:443", "inference.tinfoil.sh"),
    ],
)
def test_an_enclave_on_tinfoils_domain_is_accepted(value: str, host: str) -> None:
    assert EnclaveOrigin.parse(value) == EnclaveOrigin(host=host)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "http://inference.tinfoil.sh",
        "https://inference.tinfoil.sh.example.com",
        "https://eviltinfoil.sh",
        "https://user:pass@inference.tinfoil.sh",
        "https://inference.tinfoil.sh:8443",
        "https://inference.tinfoil.sh/v1",
        "https://inference.tinfoil.sh?x=1",
        "https://169.254.169.254",
        "https://inference.tinfoil.sh:notaport",
        "inference.tinfoil.sh",
        # Tinfoil's own domain, but websites run by third parties, which must never see the key.
        "https://tinfoil.sh",
        "https://status.tinfoil.sh",
        "https://docs.tinfoil.sh",
        "https://router-x.tinfoil.sh",
        # Names that fail to encode, which once escaped the relay after the budget hold.
        "https://x..tinfoil.sh",
        "https://.tinfoil.sh",
        "https://" + "a" * 64 + ".tinfoil.sh",
    ],
)
def test_any_other_enclave_url_is_refused(value: str | None) -> None:
    assert EnclaveOrigin.parse(value) is None


Responder = Callable[[h11.Request, bytes], list[h11.Event]]


@asynccontextmanager
async def fake_enclave(
    respond: Responder,
    *,
    stall: float = 0,
    verifier: TinfoilEnclaveVerifier | None = None,
    tls: tuple[ssl.SSLContext, ssl.SSLContext] | None = None,
) -> AsyncIterator[tuple[TinfoilRelay, list[tuple[h11.Request, bytes]]]]:
    """A local HTTP/1.1 server standing in for an enclave, and a relay that dials it.

    ``stall`` keeps the connection open that long after the last event, as an enclave that stops sending would.
    ``tls`` is the server's context and the relay's, to serve over TLS rather than plaintext.
    """
    received: list[tuple[h11.Request, bytes]] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connection = h11.Connection(h11.SERVER)
        request: h11.Request | None = None
        body = b""
        while True:
            event = connection.next_event()
            if event is h11.NEED_DATA:
                connection.receive_data(await reader.read(65536))
                continue
            if isinstance(event, h11.Request):
                request = event
            elif isinstance(event, h11.Data):
                body += event.data
            elif isinstance(event, h11.EndOfMessage):
                break
            elif isinstance(event, h11.ConnectionClosed):
                # The relay hung up without sending a request, as it does to an enclave it will not trust.
                writer.close()
                return
        assert request is not None
        received.append((request, body))
        for event in respond(request, body):
            writer.write(connection.send(event) or b"")
            await writer.drain()
        await asyncio.sleep(stall)
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=tls[0] if tls else None)
    port = server.sockets[0].getsockname()[1]
    relay = TinfoilRelay(
        ssl_context=tls[1] if tls else False,
        port=port,
        dial_address="127.0.0.1",
        verifier=verifier or VouchingVerifier(),
    )
    try:
        yield relay, received
    finally:
        server.close()
        await server.wait_closed()


def _streamed(request: h11.Request, body: bytes) -> list[h11.Event]:
    return [
        h11.Response(
            status_code=200,
            headers=[
                ("Content-Type", "text/event-stream"),
                ("Ehbp-Response-Nonce", "ab" * 32),
                ("Trailer", "X-Tinfoil-Usage-Metrics"),
                ("Transfer-Encoding", "chunked"),
            ],
        ),
        h11.Data(data=b"sealed-1"),
        h11.Data(data=b"sealed-2"),
        h11.EndOfMessage(headers=[("X-Tinfoil-Usage-Metrics", "prompt=10,completion=20,total=30,cost_usd=0.001")]),
    ]


async def _drain(body: AsyncIterator[bytes]) -> bytes:
    return b"".join([chunk async for chunk in body])


@pytest.mark.asyncio
async def test_a_stream_is_relayed_byte_for_byte_and_its_trailer_read() -> None:
    async with fake_enclave(_streamed) as (relay, received):
        response = await relay.send(
            ENCLAVE,
            "chat/completions",
            [("Ehbp-Encapsulated-Key", "cd" * 32), ("Authorization", "Bearer tinfoil-key")],
            CIPHERTEXT,
        )
        assert response.usage is None
        relayed = await _drain(response.body)

    assert relayed == b"sealed-1sealed-2"
    assert response.status_code == 200
    assert response.complete
    assert response.header("Ehbp-Response-Nonce") == "ab" * 32
    assert response.usage == TinfoilUsage(
        prompt_tokens=10, completion_tokens=20, total_tokens=30, cost_usd=Decimal("0.001")
    )
    request, body = received[0]
    assert body == CIPHERTEXT
    assert request.target == b"/v1/chat/completions"
    sent = dict(request.headers)
    assert sent[b"host"] == b"inference.tinfoil.sh"
    assert sent[b"te"] == b"trailers"
    assert sent[b"ehbp-encapsulated-key"] == b"cd" * 32
    assert sent[b"authorization"] == b"Bearer tinfoil-key"


@pytest.mark.asyncio
async def test_a_header_h11_cannot_encode_is_a_relay_error_and_closes_the_connection() -> None:
    """A caller's own header arrives latin-1 decoded, and a value outside ASCII makes
    h11 raise on the way out. That is the same refusal as any other unframeable
    request: an error the route handles rather than one it has never seen."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        closed.set()
        if await asyncio.wait_for(reader.read(65536), timeout=10) == b"":
            writer.close()

    closed = asyncio.Event()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    relay = TinfoilRelay(ssl_context=False, port=port, dial_address="127.0.0.1", verifier=VouchingVerifier())
    try:
        with pytest.raises(TinfoilRelayError):
            await relay.send(ENCLAVE, "chat/completions", [("Accept", "text/plain; charset=caf\u00e9")], CIPHERTEXT)
        await asyncio.wait_for(closed.wait(), timeout=10)
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_a_whole_response_reports_usage_in_a_header() -> None:
    def respond(request: h11.Request, body: bytes) -> list[h11.Event]:
        return [
            h11.Response(
                status_code=200,
                headers=[("Content-Length", "6"), ("X-Tinfoil-Usage-Metrics", "prompt=1,completion=2")],
            ),
            h11.Data(data=b"sealed"),
            h11.EndOfMessage(),
        ]

    async with fake_enclave(respond) as (relay, _):
        response = await relay.send(ENCLAVE, "embeddings", [], b"x")
        assert response.usage == TinfoilUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3)
        assert await _drain(response.body) == b"sealed"


@pytest.mark.asyncio
async def test_a_refusal_is_relayed_unchanged() -> None:
    problem = json.dumps({"type": "urn:ietf:params:ehbp:error:key-config", "title": "stale key"}).encode()

    def respond(request: h11.Request, body: bytes) -> list[h11.Event]:
        return [
            h11.Response(
                status_code=422,
                headers=[("Content-Type", "application/problem+json"), ("Content-Length", str(len(problem)))],
            ),
            h11.Data(data=problem),
            h11.EndOfMessage(),
        ]

    async with fake_enclave(respond) as (relay, _):
        response = await relay.send(ENCLAVE, "responses", [], b"x")
        assert await _drain(response.body) == problem

    assert response.status_code == 422
    assert response.header("content-type") == "application/problem+json"
    assert response.usage is None


@pytest.mark.asyncio
async def test_a_stream_the_enclave_cuts_off_raises() -> None:
    def respond(request: h11.Request, body: bytes) -> list[h11.Event]:
        return [
            h11.Response(status_code=200, headers=[("Transfer-Encoding", "chunked")]),
            h11.Data(data=b"sealed-1"),
        ]

    async with fake_enclave(respond) as (relay, _):
        response = await relay.send(ENCLAVE, "chat/completions", [], b"x")
        with pytest.raises(TinfoilRelayError):
            await _drain(response.body)

    assert not response.complete


@pytest.mark.asyncio
async def test_an_unreachable_enclave_raises() -> None:
    relay = TinfoilRelay(ssl_context=False, port=1, dial_address="127.0.0.1", connect_timeout=1)

    with pytest.raises(TinfoilRelayError, match="could not connect"):
        await relay.send(ENCLAVE, "chat/completions", [], b"x")


PUBLISHED_ROUTERS = ["inference.tinfoil.sh", "router-0.tinfoil.sh", "router-1.tinfoil.sh", "router-2.tinfoil.sh"]


def _is_router_list(request: httpx.Request) -> bool:
    return str(request.url) == TinfoilRelay.ROUTERS_URL


@pytest.mark.asyncio
async def test_attestation_passes_on_only_the_enclave_and_repository() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if _is_router_list(request):
            return httpx.Response(200, json=PUBLISHED_ROUTERS)
        sent.append(request)
        return httpx.Response(200, json={"domain": "inference.tinfoil.sh"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    relay = TinfoilRelay(attestation_client=client)
    asked = json.dumps(
        {"enclaveUrl": "inference.tinfoil.sh", "repo": "tinfoilsh/confidential-model-router", "extra": "dropped"}
    )

    status_code, content_type, content = await relay.attestation(asked.encode())
    await relay.attestation(None)

    assert status_code == 200
    assert content_type == "application/json"
    assert json.loads(content) == {"domain": "inference.tinfoil.sh"}
    assert sent[0].method == "POST"
    assert str(sent[0].url) == TinfoilRelay.ATTESTATION_URL
    assert json.loads(sent[0].content) == {
        "enclaveUrl": "https://inference.tinfoil.sh",
        "repo": "tinfoilsh/confidential-model-router",
    }
    assert sent[1].method == "GET"


@pytest.mark.asyncio
async def test_an_unreachable_bundle_service_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    relay = TinfoilRelay(attestation_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    with pytest.raises(TinfoilRelayError):
        await relay.attestation(None)


@pytest.mark.asyncio
async def test_a_stream_past_its_deadline_raises() -> None:
    def respond(request: h11.Request, body: bytes) -> list[h11.Event]:
        return [h11.Response(status_code=200, headers=[("Transfer-Encoding", "chunked")]), h11.Data(data=b"sealed-1")]

    async with fake_enclave(respond, stall=2) as (relay, _):
        response = await relay.send(ENCLAVE, "chat/completions", [], b"x", deadline=time.monotonic() + 0.3)
        with pytest.raises(TinfoilRelayError, match="deadline"):
            await _drain(response.body)


@pytest.mark.asyncio
async def test_an_attestation_answer_is_kept_briefly_per_question() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if _is_router_list(request):
            return httpx.Response(200, json=PUBLISHED_ROUTERS)
        sent.append(request)
        return httpx.Response(200, json={"n": len(sent)})

    relay = TinfoilRelay(attestation_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    first = await relay.attestation(None)
    again = await relay.attestation(None)
    other = await relay.attestation(json.dumps({"enclaveUrl": "https://router-0.tinfoil.sh"}).encode())

    assert first == again
    assert json.loads(other[2]) == {"n": 2}
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_an_oversized_attestation_answer_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilRelay, "MAX_ATTESTATION_BYTES", 1024)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 4096)

    relay = TinfoilRelay(attestation_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    with pytest.raises(TinfoilRelayError, match="larger"):
        await relay.attestation(None)


@pytest.mark.asyncio
async def test_a_name_that_will_not_resolve_raises_the_relays_own_error() -> None:
    relay = TinfoilRelay(ssl_context=False, port=1, dial_address="bad..name", connect_timeout=1)

    with pytest.raises(TinfoilRelayError, match="could not connect"):
        await relay.send(ENCLAVE, "chat/completions", [], b"x")


@pytest.mark.asyncio
async def test_a_request_the_enclave_received_and_never_answered_is_lost_not_unreachable() -> None:
    async with fake_enclave(lambda request, body: [], stall=2) as (relay, received):
        relay._read_timeout = 0.3
        with pytest.raises(TinfoilAnswerLostError):
            await relay.send(ENCLAVE, "chat/completions", [], CIPHERTEXT)

    assert received[0][1] == CIPHERTEXT


@pytest.mark.asyncio
async def test_a_request_that_never_reached_the_enclave_is_not_lost() -> None:
    relay = TinfoilRelay(ssl_context=False, port=1, dial_address="127.0.0.1", connect_timeout=1)

    with pytest.raises(TinfoilRelayError) as raised:
        await relay.send(ENCLAVE, "chat/completions", [], b"x")

    assert not isinstance(raised.value, TinfoilAnswerLostError)


@pytest.mark.asyncio
async def test_closing_an_unread_answer_closes_its_connection() -> None:
    async with fake_enclave(_streamed) as (relay, _):
        response = await relay.send(ENCLAVE, "chat/completions", [], b"x")
        await response.aclose()

        assert response.writer is not None
        assert response.writer.is_closing()


def _counting_client(
    status_code: int = 200, routers: list[str] | None = None, router_lists: list[httpx.Request] | None = None
) -> tuple[httpx.AsyncClient, list[httpx.Request]]:
    """A stand-in for Tinfoil's attestation service and the bundle requests it got; `routers=[]` fails its list."""
    sent: list[httpx.Request] = []
    published = PUBLISHED_ROUTERS if routers is None else routers

    async def handler(request: httpx.Request) -> httpx.Response:
        if _is_router_list(request):
            if router_lists is not None:
                router_lists.append(request)
            return httpx.Response(200, json=published) if published else httpx.Response(503)
        sent.append(request)
        await asyncio.sleep(0.05)
        return httpx.Response(status_code, json={"n": len(sent)})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "asked",
    [
        {"enclaveUrl": "https://example.com"},
        {"enclaveUrl": "https://inference.tinfoil.sh/?a=1"},
        {"enclaveUrl": "https://status.tinfoil.sh"},
        {"enclaveUrl": 7},
        {"repo": "someone/else"},
        {"repo": ["tinfoilsh/confidential-model-router"]},
        {"repo": {"a": 1}},
        ["not", "an", "object"],
    ],
)
async def test_an_attestation_question_the_relay_does_not_vouch_for_is_refused_unasked(asked: object) -> None:
    client, sent = _counting_client()
    relay = TinfoilRelay(attestation_client=client)

    with pytest.raises(TinfoilAttestationQuestionError):
        await relay.attestation(json.dumps(asked).encode())

    assert sent == []


@pytest.mark.asyncio
async def test_spellings_of_one_question_share_an_answer() -> None:
    client, sent = _counting_client()
    relay = TinfoilRelay(attestation_client=client)

    await relay.attestation(json.dumps({"enclaveUrl": "https://inference.tinfoil.sh"}).encode())
    await relay.attestation(json.dumps({"enclaveUrl": "inference.tinfoil.sh"}).encode())
    await relay.attestation(json.dumps({"enclaveUrl": "https://Inference.Tinfoil.sh/"}).encode())

    assert len(sent) == 1


@pytest.mark.asyncio
async def test_a_burst_of_one_question_fetches_once() -> None:
    client, sent = _counting_client()
    relay = TinfoilRelay(attestation_client=client)

    answers = await asyncio.gather(*(relay.attestation(None) for _ in range(20)))

    assert len(sent) == 1
    assert len({answer[2] for answer in answers}) == 1


@pytest.mark.asyncio
async def test_a_refusal_is_kept_briefly_too() -> None:
    client, sent = _counting_client(status_code=500)
    relay = TinfoilRelay(attestation_client=client)

    first = await relay.attestation(None)
    again = await relay.attestation(None)

    assert first[0] == again[0] == 500
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_the_attestation_cache_stays_small(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilRelay, "_ATTESTATION_CACHE_SIZE", 2)
    client, _ = _counting_client()
    relay = TinfoilRelay(attestation_client=client)

    for host in ("inference", "router-0", "router-1", "router-2"):
        await relay.attestation(json.dumps({"enclaveUrl": f"https://{host}.tinfoil.sh"}).encode())

    assert len(relay._attestations) == 2


@pytest.mark.asyncio
async def test_fetches_for_named_enclaves_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilRelay, "ATTESTATION_FETCHES_PER_WINDOW", 2)
    client, sent = _counting_client()
    relay = TinfoilRelay(attestation_client=client)

    for n in range(2):
        await relay.attestation(json.dumps({"enclaveUrl": f"https://router-{n}.tinfoil.sh"}).encode())
    router_0 = json.dumps({"enclaveUrl": "https://router-0.tinfoil.sh"}, sort_keys=True)
    answered = relay._attestations[router_0][1]
    with pytest.raises(TinfoilRelayError, match="too many"):
        await relay.attestation(json.dumps({"enclaveUrl": "https://router-2.tinfoil.sh"}).encode())
    # A question already answered is still answered past the cap, even once its entry has aged.
    relay._attestations[router_0] = (0.0, answered)
    assert await relay.attestation(json.dumps({"enclaveUrl": "https://router-0.tinfoil.sh"}).encode()) == answered

    assert len(sent) == 2


@pytest.mark.asyncio
async def test_the_default_question_is_answered_whatever_else_was_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilRelay, "ATTESTATION_FETCHES_PER_WINDOW", 1)
    client, sent = _counting_client()
    relay = TinfoilRelay(attestation_client=client)
    await relay.attestation(json.dumps({"enclaveUrl": "https://router-0.tinfoil.sh"}).encode())

    status_code, _, _ = await relay.attestation(None)

    assert status_code == 200
    assert [request.method for request in sent] == ["POST", "GET"]


@pytest.mark.asyncio
async def test_an_enclave_tinfoil_does_not_publish_is_refused_unasked() -> None:
    client, sent = _counting_client()
    relay = TinfoilRelay(attestation_client=client)

    with pytest.raises(TinfoilAttestationQuestionError, match="routers Tinfoil publishes"):
        await relay.attestation(json.dumps({"enclaveUrl": "https://router-900.tinfoil.sh"}).encode())

    assert sent == []


@pytest.mark.asyncio
async def test_the_router_list_is_fetched_once_for_many_questions() -> None:
    router_lists: list[httpx.Request] = []
    client, _ = _counting_client(router_lists=router_lists)
    relay = TinfoilRelay(attestation_client=client)

    await asyncio.gather(
        *(relay.attestation(json.dumps({"enclaveUrl": f"https://{host}"}).encode()) for host in PUBLISHED_ROUTERS * 3)
    )

    assert len(router_lists) == 1


@pytest.mark.asyncio
async def test_without_a_router_list_only_the_default_question_is_answered() -> None:
    client, _ = _counting_client(routers=[])
    relay = TinfoilRelay(attestation_client=client)

    with pytest.raises(TinfoilRelayError, match="router list"):
        await relay.attestation(json.dumps({"enclaveUrl": "https://router-0.tinfoil.sh"}).encode())
    status_code, _, _ = await relay.attestation(None)

    assert status_code == 200


@pytest.mark.asyncio
async def test_a_failed_refresh_of_the_router_list_keeps_the_last_one() -> None:
    client, _ = _counting_client()
    relay = TinfoilRelay(attestation_client=client)
    await relay.attestation(json.dumps({"enclaveUrl": "https://router-0.tinfoil.sh"}).encode())

    relay._attestation_client, _ = _counting_client(routers=[])
    relay._routers = (0.0, relay._routers[1])
    status_code, _, _ = await relay.attestation(json.dumps({"enclaveUrl": "https://router-1.tinfoil.sh"}).encode())

    assert status_code == 200


def _enclave_tls(tmp_path: Path) -> tuple[ssl.SSLContext, ssl.SSLContext, str]:
    """A certificate for the enclave's name: a server context, a relay context trusting it, its key's fingerprint."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, ENCLAVE.host)])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(ENCLAVE.host)]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    certificate_pem = certificate.public_bytes(serialization.Encoding.PEM)
    (tmp_path / "cert.pem").write_bytes(certificate_pem)
    (tmp_path / "key.pem").write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
    client = ssl.create_default_context(cadata=certificate_pem.decode())
    fingerprint = tls_public_key_fingerprint(certificate.public_bytes(serialization.Encoding.DER))
    return server, client, fingerprint


def _attesting(tls_public_key: str) -> TinfoilEnclaveVerifier:
    return TinfoilEnclaveVerifier(attest=lambda host: replace(EVIDENCE, host=host, tls_public_key=tls_public_key))


@pytest.mark.asyncio
async def test_a_server_presenting_the_attested_tls_key_is_sent_the_request(tmp_path: Path) -> None:
    server, client, fingerprint = _enclave_tls(tmp_path)

    async with fake_enclave(_streamed, verifier=_attesting(fingerprint), tls=(server, client)) as (relay, received):
        response = await relay.send(ENCLAVE, "chat/completions", [], CIPHERTEXT)
        await _drain(response.body)

    assert received[0][1] == CIPHERTEXT
    assert response.enclave.tls_public_key == fingerprint


@pytest.mark.asyncio
async def test_a_server_presenting_another_tls_key_is_sent_nothing(tmp_path: Path) -> None:
    server, client, _ = _enclave_tls(tmp_path)

    async with fake_enclave(_streamed, verifier=_attesting("00" * 32), tls=(server, client)) as (relay, received):
        with pytest.raises(TinfoilEnclaveUnverifiedError, match="does not name"):
            await relay.send(ENCLAVE, "chat/completions", [("Authorization", "Bearer tinfoil-key")], CIPHERTEXT)
        await asyncio.sleep(0.1)

    assert received == []


@pytest.mark.asyncio
async def test_an_enclave_the_verifier_refuses_is_sent_nothing() -> None:
    async with fake_enclave(_streamed, verifier=RefusingVerifier()) as (relay, received):
        with pytest.raises(TinfoilEnclaveUnverifiedError):
            await relay.send(ENCLAVE, "chat/completions", [], CIPHERTEXT)
        await asyncio.sleep(0.1)

    assert received == []


@pytest.mark.asyncio
async def test_a_response_and_a_lost_answer_carry_the_attestation_they_were_sent_on() -> None:
    async with fake_enclave(_streamed) as (relay, _):
        response = await relay.send(ENCLAVE, "chat/completions", [], CIPHERTEXT)
        await _drain(response.body)
    assert response.enclave == EVIDENCE

    async with fake_enclave(lambda request, body: [], stall=2) as (relay, _):
        relay._read_timeout = 0.3
        with pytest.raises(TinfoilAnswerLostError) as raised:
            await relay.send(ENCLAVE, "chat/completions", [], CIPHERTEXT)
    assert raised.value.enclave == EVIDENCE


@pytest.mark.asyncio
async def test_a_request_past_its_deadline_before_sending_is_never_written() -> None:
    async with fake_enclave(_streamed) as (relay, received):
        with pytest.raises(TinfoilRelayError, match="before it was sent") as raised:
            await relay.send(ENCLAVE, "chat/completions", [], CIPHERTEXT, deadline=time.monotonic() - 1)
        await asyncio.sleep(0.1)

    assert not isinstance(raised.value, TinfoilAnswerLostError)
    assert received == []


@pytest.mark.asyncio
async def test_a_header_that_cannot_be_framed_sends_nothing() -> None:
    async with fake_enclave(_streamed) as (relay, received):
        with pytest.raises(TinfoilRelayError, match="framed") as raised:
            await relay.send(ENCLAVE, "chat/completions", [("content-type", "bad\nvalue")], CIPHERTEXT)
        await asyncio.sleep(0.1)

    assert not isinstance(raised.value, TinfoilAnswerLostError)
    assert received == []


@pytest.mark.asyncio
async def test_a_request_cancelled_once_written_is_marked_delivered() -> None:
    async with fake_enclave(lambda request, body: [], stall=2) as (relay, received):
        sending = asyncio.create_task(relay.send(ENCLAVE, "chat/completions", [], CIPHERTEXT))
        while not received:
            await asyncio.sleep(0.01)
        sending.cancel()
        with pytest.raises(asyncio.CancelledError) as raised:
            await sending

    assert raised.value.tinfoil_delivered is True  # type: ignore[attr-defined]


@asynccontextmanager
async def raw_enclave(answer: bytes, *, read_headers_only: bool) -> AsyncIterator[TinfoilRelay]:
    """A server that writes ``answer`` as raw bytes, having read either the request's headers or all of it."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        if not read_headers_only:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(reader.read(), timeout=0.5)
        writer.write(answer)
        await writer.drain()
        # A lingering close, as Go's net/http and nginx do after answering early: stop writing, then
        # read and discard for a moment, so the answer is not lost to a reset.
        writer.write_eof()
        with contextlib.suppress(Exception):
            async with asyncio.timeout(1):
                while await reader.read(65536):
                    pass
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield TinfoilRelay(ssl_context=False, port=port, dial_address="127.0.0.1", verifier=VouchingVerifier())
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_an_early_refusal_of_a_large_body_is_the_answer_not_a_lost_one() -> None:
    refusal = b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    async with raw_enclave(refusal, read_headers_only=True) as relay:
        response = await relay.send(ENCLAVE, "chat/completions", [], b"x" * (4 * 1024 * 1024))
        await _drain(response.body)

    assert response.status_code == 429


@pytest.mark.asyncio
async def test_a_response_without_framing_that_ends_is_not_called_complete() -> None:
    unframed = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\npartial"
    async with raw_enclave(unframed, read_headers_only=False) as relay:
        response = await relay.send(ENCLAVE, "chat/completions", [], b"x")
        await _drain(response.body)

    assert not response.complete


@pytest.mark.parametrize(
    "value",
    [
        "prompt=1,completion=1,prompt=999999",
        "prompt=999999,completion=1,prompt=1",
        "prompt=1,completion=1,completion=2",
    ],
)
def test_a_usage_report_with_a_repeated_key_is_not_trusted(value: str) -> None:
    assert TinfoilUsage.parse(value) is None


@pytest.mark.parametrize("cost", ["1E+999999", "-1", "NaN", "Infinity", "1e3", "12345678"])
def test_a_cost_that_is_not_a_plain_amount_is_not_read(cost: str) -> None:
    usage = TinfoilUsage.parse(f"prompt=10,completion=10,cost_usd={cost},other_cost_usd={cost}")

    assert usage is not None
    assert usage.cost_usd is None
    assert usage.other_cost_usd is None


def test_a_reported_total_below_its_parts_is_raised_to_them() -> None:
    usage = TinfoilUsage.parse("prompt=999,completion=999,total=1")

    assert usage is not None
    assert usage.total_tokens == 1998


def _usage_response(headers: list[tuple[str, str]], trailers: dict[str, str]) -> Any:
    from gateway.services.providers import RelayedResponse

    async def nothing() -> AsyncGenerator[bytes, None]:
        return
        yield

    response = RelayedResponse(status_code=200, headers=headers, body=nothing(), enclave=EVIDENCE)
    response.trailers = trailers
    return response


def test_the_largest_of_several_usage_reports_is_taken() -> None:
    name = "x-tinfoil-usage-metrics"
    response = _usage_response([(name, "prompt=1,completion=1")], {name: "prompt=500000,completion=500000"})

    assert response.usage.total_tokens == 1_000_000


def test_an_unreadable_usage_header_does_not_hide_the_trailer() -> None:
    name = "x-tinfoil-usage-metrics"
    response = _usage_response([(name, "pending")], {name: "prompt=7,completion=3"})

    assert response.usage.total_tokens == 10


@pytest.mark.asyncio
async def test_an_early_answer_is_read_while_the_upload_is_stuck() -> None:
    refusal = b"HTTP/1.1 413 Content Too Large\r\nContent-Length: 0\r\n\r\n"
    answered = asyncio.Event()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(refusal)
        await writer.drain()
        answered.set()
        # Never reads the body and never closes, so the upload stalls until the relay gives up on it.
        await asyncio.sleep(5)
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    relay = TinfoilRelay(ssl_context=False, port=port, dial_address="127.0.0.1", verifier=VouchingVerifier())
    try:
        response = await relay.send(
            ENCLAVE, "chat/completions", [], b"x" * (64 * 1024 * 1024), deadline=time.monotonic() + 1.0
        )
    finally:
        server.close()

    assert answered.is_set()
    assert response.status_code == 413


@pytest.mark.asyncio
async def test_the_attestation_fetch_follows_no_redirect() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(302, headers={"Location": "https://evil.example.com/bundle"})

    relay = TinfoilRelay(attestation_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    status_code, _, _ = await relay.attestation(None)

    assert status_code == 302
    assert [str(request.url) for request in sent] == [TinfoilRelay.ATTESTATION_URL]


@pytest.mark.asyncio
async def test_an_oversized_router_list_is_a_failed_fetch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if _is_router_list(request):
            return httpx.Response(200, json=PUBLISHED_ROUTERS + ["x" * 70_000])
        return httpx.Response(200, json={})

    relay = TinfoilRelay(attestation_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    with pytest.raises(TinfoilRelayError, match="router list"):
        await relay.attestation(json.dumps({"enclaveUrl": "https://router-0.tinfoil.sh"}).encode())


@pytest.mark.asyncio
async def test_a_refusal_is_asked_again_sooner_than_a_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TinfoilRelay, "ATTESTATION_CACHE_SECONDS", 60.0)
    monkeypatch.setattr(TinfoilRelay, "ATTESTATION_ERROR_CACHE_SECONDS", 0.2)
    refusing, refused_sent = _counting_client(status_code=500)
    serving, served_sent = _counting_client()
    refuser = TinfoilRelay(attestation_client=refusing)
    server = TinfoilRelay(attestation_client=serving)
    await refuser.attestation(None)
    await server.attestation(None)

    await asyncio.sleep(0.3)
    await refuser.attestation(None)
    await server.attestation(None)

    assert len(refused_sent) == 2
    assert len(served_sent) == 1


def test_forgetting_attestations_empties_the_cache() -> None:
    relay = TinfoilRelay()
    relay._attestations["{}"] = (time.monotonic() + 60, (200, "application/json", b"{}"))

    relay.forget_attestations()

    assert not relay._attestations
