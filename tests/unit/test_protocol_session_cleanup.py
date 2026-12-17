"""Cancelling a protocol sandbox request while its cleanup DELETE runs still ends the session."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from gateway.adapters.code_execution_adapter import ProtocolCodeExecutionAdapter

SANDBOX_URL = "http://sandbox:8080"


class _Transport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.delete_started = asyncio.Event()
        self.release_delete = asyncio.Event()
        self.deleted = asyncio.Event()
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/sessions":
            return httpx.Response(200, json={"session_id": "s1"})
        if request.method == "DELETE" and request.url.path == "/sessions/s1":
            self.delete_started.set()
            await self.release_delete.wait()
            self.deleted.set()
            return httpx.Response(204)
        return httpx.Response(404)


def _patch_client(monkeypatch: pytest.MonkeyPatch, transport: _Transport) -> None:
    original_init = httpx.AsyncClient.__init__

    def patched_init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = transport
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)


@pytest.mark.asyncio
async def test_cancelling_while_the_cleanup_delete_is_in_flight_still_destroys_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _Transport()
    _patch_client(monkeypatch, transport)

    async def request() -> None:
        async with ProtocolCodeExecutionAdapter(SANDBOX_URL).open_session(timeout_s=5, session_ttl_s=30):
            pass

    task = asyncio.create_task(request())
    await asyncio.wait_for(transport.delete_started.wait(), 5)
    task.cancel()
    await asyncio.sleep(0.05)
    transport.release_delete.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    await asyncio.wait_for(transport.deleted.wait(), 1)
    assert transport.closed
