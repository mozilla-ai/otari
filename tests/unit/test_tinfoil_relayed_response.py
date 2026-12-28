"""The Tinfoil relay's streamed answer: its settlement runs once however the response ends, and by its deadline."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

import pytest
from starlette.types import Message

from gateway.api.routes.tinfoil import RelayedStreamingResponse
from gateway.services.providers import EnclaveEvidence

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


class Finish:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self) -> None:
        self.calls += 1


def _scope(spec_version: str) -> dict[str, Any]:
    return {"type": "http", "asgi": {"spec_version": spec_version}, "method": "POST", "path": "/"}


@pytest.mark.asyncio
async def test_a_client_gone_before_the_body_starts_still_settles() -> None:
    started = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal started
        started = True
        yield b"sealed"

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        # The client is gone while the headers go out, so the body is cancelled before it starts.
        await asyncio.sleep(1)

    finish = Finish()
    response = RelayedStreamingResponse(
        body(), finish=finish, deadline=time.monotonic() + 30, status_code=200, headers={}
    )

    await response(_scope("2.0"), receive, send)

    assert not started
    assert finish.calls == 1


@pytest.mark.asyncio
async def test_a_client_that_stops_reading_is_cut_off_at_the_deadline() -> None:
    async def body() -> AsyncIterator[bytes]:
        while True:
            yield b"sealed" * 1024

    async def receive() -> dict[str, Any]:
        await asyncio.sleep(60)
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            # A full socket buffer: the write never completes.
            await asyncio.sleep(60)

    finish = Finish()
    response = RelayedStreamingResponse(
        body(), finish=finish, deadline=time.monotonic() + 0.2, status_code=200, headers={}
    )

    started = time.monotonic()
    await response(_scope("2.4"), receive, send)

    assert time.monotonic() - started < 2
    assert finish.calls == 1


@pytest.mark.asyncio
async def test_a_completed_response_settles_once() -> None:
    async def body() -> AsyncIterator[bytes]:
        yield b"sealed-1"
        yield b"sealed-2"

    sent: list[Message] = []

    async def receive() -> dict[str, Any]:
        await asyncio.sleep(60)
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    finish = Finish()
    response = RelayedStreamingResponse(
        body(), finish=finish, deadline=time.monotonic() + 30, status_code=200, headers={}
    )

    await response(_scope("2.4"), receive, send)

    assert b"".join(message.get("body", b"") for message in sent) == b"sealed-1sealed-2"
    assert finish.calls == 1


@pytest.mark.asyncio
async def test_a_usage_report_just_behind_the_last_chunk_is_still_read() -> None:
    from gateway.api.routes.tinfoil import _UpstreamPump
    from gateway.services.providers import RelayedResponse

    response: RelayedResponse

    async def body() -> AsyncGenerator[bytes, None]:
        yield b"sealed-1"
        await asyncio.sleep(0.2)
        response.trailers = {"x-tinfoil-usage-metrics": "prompt=10,completion=5"}
        response.complete = True

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")
    await pump.chunks().__anext__()  # The client read the first chunk, then left.

    await pump.drain(2.0)

    assert response.complete
    assert response.usage is not None
    assert response.usage.total_tokens == 15


@pytest.mark.asyncio
async def test_a_client_that_leaves_while_the_trailer_is_on_its_way_is_billed_on_it() -> None:
    from gateway.api.routes.tinfoil import _UpstreamPump
    from gateway.services.providers import RelayedResponse

    response: RelayedResponse

    async def body() -> AsyncGenerator[bytes, None]:
        yield b"data: [DONE]"
        # Waiting on the enclave for the trailer, which is when a client that has [DONE] hangs up.
        await asyncio.sleep(0.3)
        response.trailers = {"x-tinfoil-usage-metrics": "prompt=10,completion=5"}
        response.complete = True

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")

    async def client() -> None:
        async for _chunk in pump.chunks():
            pass

    forwarding = asyncio.ensure_future(client())
    await asyncio.sleep(0.05)
    # Starlette cancels the response when its client disconnects.
    forwarding.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await forwarding

    await pump.drain(2.0)

    assert response.complete
    assert response.usage is not None
    assert response.usage.total_tokens == 15


@pytest.mark.asyncio
async def test_the_wait_for_usage_ends_at_its_timeout() -> None:
    from gateway.api.routes.tinfoil import _UpstreamPump
    from gateway.services.providers import RelayedResponse

    async def body() -> AsyncGenerator[bytes, None]:
        while True:
            await asyncio.sleep(1)
            yield b"sealed"

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")
    started = time.monotonic()

    await pump.drain(0.1)
    await pump.stop()

    assert time.monotonic() - started < 1
    assert not response.complete


@pytest.mark.asyncio
async def test_finishing_a_left_answer_settles_on_usage_that_arrives_late() -> None:
    from gateway.api.routes.tinfoil import _finish, _UpstreamPump
    from gateway.services.providers import RelayedResponse

    response: RelayedResponse

    async def body() -> AsyncGenerator[bytes, None]:
        yield b"sealed-1"
        await asyncio.sleep(0.2)
        response.trailers = {"x-tinfoil-usage-metrics": "prompt=10,completion=5"}
        response.complete = True

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")
    await pump.chunks().__anext__()
    settled_on: list[Any] = []

    async def settle() -> None:
        settled_on.append(response.usage)

    await _finish(
        response, pump, deadline=time.monotonic() + 30, grace=2.0, settle=settle, label="tinfoil:gpt-oss-120b"
    )

    assert settled_on[0] is not None
    assert settled_on[0].total_tokens == 15


@pytest.mark.asyncio
async def test_the_wait_for_usage_reads_no_more_than_its_bound() -> None:
    from gateway.api.routes.tinfoil import _UpstreamPump
    from gateway.services.providers import RelayedResponse

    async def body() -> AsyncGenerator[bytes, None]:
        while True:
            yield b"x" * 65536
            await asyncio.sleep(0.001)

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")
    started = time.monotonic()

    await pump.drain(2.0)
    await pump.stop()

    assert time.monotonic() - started < 1.5
    assert not response.complete


@pytest.mark.asyncio
async def test_a_settlement_settles_once() -> None:
    from contextlib import nullcontext
    from decimal import Decimal

    from gateway.services.inference import TinfoilSettlement

    calls: list[str] = []

    async def reconcile(cost: Decimal, tokens: int) -> None:
        calls.append("reconcile")

    async def refund() -> None:
        calls.append("refund")

    async def discard() -> None:
        calls.append("discard")

    class Charge:
        async def settle(self, *args: Any, **kwargs: Any) -> None:
            calls.append("charge")

    class Writer:
        async def put(self, row: Any) -> None:
            return None

    def settlement() -> TinfoilSettlement:
        return TinfoilSettlement(
            Charge(),  # type: ignore[arg-type]
            reconcile=reconcile,
            refund=refund,
            savepoint=lambda: nullcontext(),
            discard=discard,
            price_tools=_never_priced,
            label="tinfoil:gpt-oss-120b",
            hold=Decimal(1),
            hold_tokens=1,
            log_writer=Writer(),  # type: ignore[arg-type]
        )

    charged = settlement()
    await charged.charge(Decimal(1), tokens=1)
    await charged.charge(Decimal(1), tokens=1)
    await charged.refund()
    refunded = settlement()
    await refunded.refund()
    await refunded.charge(Decimal(1), tokens=1)

    assert calls == ["charge", "reconcile", "refund"]


@pytest.mark.asyncio
async def test_an_answer_that_ends_while_the_queue_is_full_still_ends() -> None:
    from gateway.api.routes.tinfoil import _UpstreamPump
    from gateway.services.providers import RelayedResponse

    # One the client takes, then enough to fill the queue: the answer ends with the queue full.
    sent = [f"chunk-{index}".encode() for index in range(_UpstreamPump._QUEUED_CHUNKS + 1)]
    ended = asyncio.Event()

    async def body() -> AsyncGenerator[bytes, None]:
        for chunk in sent:
            yield chunk
        ended.set()

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")
    chunks = pump.chunks()
    received = [await chunks.__anext__()]
    # The client pauses until the enclave's answer has ended, with the queue full behind it.
    await asyncio.wait_for(ended.wait(), 2.0)

    async def rest() -> None:
        received.extend([chunk async for chunk in chunks])

    try:
        await asyncio.wait_for(rest(), 2.0)
    finally:
        await pump.stop()

    assert received == sent


@pytest.mark.asyncio
async def test_an_answer_the_client_took_whole_before_hanging_up_counts_delivered() -> None:
    from gateway.api.routes.tinfoil import _finish, _UpstreamPump
    from gateway.services.providers import RelayedResponse

    response: RelayedResponse

    async def body() -> AsyncGenerator[bytes, None]:
        yield b"data: [DONE]"
        await asyncio.sleep(0.2)
        response.trailers = {"x-tinfoil-usage-metrics": "prompt=10,completion=5"}
        response.complete = True

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")
    chunks = pump.chunks()
    await chunks.__anext__()

    async def wants_the_next() -> None:
        await chunks.__anext__()

    # The client sent the chunk on and asked for the next, then hung up while the trailer was on its way.
    waiting = asyncio.ensure_future(wants_the_next())
    await asyncio.sleep(0.05)
    waiting.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await waiting

    delivered = await _finish(
        response, pump, deadline=time.monotonic() + 30, grace=2.0, settle=_settle_nothing, label="tinfoil:gpt-oss-120b"
    )

    assert delivered


@pytest.mark.asyncio
async def test_an_answer_left_with_chunks_unsent_is_not_delivered() -> None:
    from gateway.api.routes.tinfoil import _finish, _UpstreamPump
    from gateway.services.providers import RelayedResponse

    response: RelayedResponse

    async def body() -> AsyncGenerator[bytes, None]:
        yield b"sealed-1"
        yield b"sealed-2"
        response.trailers = {"x-tinfoil-usage-metrics": "prompt=10,completion=5"}
        response.complete = True

    response = RelayedResponse(status_code=200, headers=[], body=body(), enclave=EVIDENCE)
    pump = _UpstreamPump(response, "tinfoil:gpt-oss-120b")
    await pump.chunks().__anext__()  # The client took one chunk and left before sending it on.
    await asyncio.sleep(0.05)

    delivered = await _finish(
        response, pump, deadline=time.monotonic() + 30, grace=2.0, settle=_settle_nothing, label="tinfoil:gpt-oss-120b"
    )

    assert response.complete
    assert not delivered


async def _never_priced(*args: Any) -> Any:
    raise AssertionError


async def _settle_nothing() -> None:
    return None
