"""The pass-through tail settles or refunds a reservation on every exit.

A client that hangs up cancels the request task, so the provider call and the
settlement after it can each be interrupted. The reservation is placed before
dispatch, so leaving it alone holds the estimate against the user until the TTL
sweep reclaims it, and refunding it after the provider answered gives back a hold
the provider's bill kept.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from any_llm.constants import LLMProvider
from fastapi import Response
from starlette.applications import Starlette
from starlette.requests import Request

from gateway.api.routes._passthrough import run_passthrough
from gateway.core.config import GatewayConfig
from gateway.services.budgets import ReservationHandle
from gateway.services.inference import PassthroughBilling, ReportedUsage
from gateway.services.provider_kwargs import ResolvedProvider

_HELD = Decimal("1.25")
_SETTLED = Decimal("0.40")

_SCAFFOLD = "gateway.api.routes._passthrough"


def _request() -> Request:
    app = Starlette()
    app.state.unavailable_model_reporter = SimpleNamespace(report=lambda *_args, **_kwargs: None)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/embeddings",
            "raw_path": b"/v1/embeddings",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
            "app": app,
        },
        receive,
    )


class _StubDb:
    """The request session, which these requests never open a savepoint on."""

    def begin_nested(self) -> Any:  # pragma: no cover - only a deployment-paid dispatch opens one
        raise AssertionError("no deployment charge in these requests")

    async def rollback(self) -> None:  # pragma: no cover - no handler here rolls back
        raise AssertionError("no handler rolls back here")


async def _nothing(*_args: object, **_kwargs: object) -> None:
    return None


async def _lookup(*_args: object, **_kwargs: object) -> object:
    return None


def _patch_scaffold(monkeypatch: pytest.MonkeyPatch, refund: Callable[..., Awaitable[None]]) -> None:
    """Stand in for every call the scaffold makes around the provider call, ``refund`` included."""

    async def reserve(*_args: object, **_kwargs: object) -> ReservationHandle:
        return ReservationHandle(
            user_id="user-1", estimate=_HELD, reserved=True, strategy="for_update", scope_ceilings=()
        )

    async def workspace(*_args: object, **_kwargs: object) -> uuid.UUID:
        return uuid.uuid4()

    async def organization(*_args: object, **_kwargs: object) -> uuid.UUID:
        return uuid.uuid4()

    patches: dict[str, Any] = {
        "refund_reservation": refund,
        "reserve_budget": reserve,
        "resolve_workspace_id": workspace,
        "organization_for_workspace_id": organization,
        "check_rate_limit": _nothing,
        "country_gate_for": _nothing,
        "resolve_request_allowlist": _nothing,
        "organization_key_refusal": lambda *_a, **_k: None,
        "ensure_provider_country": lambda *_a, **_k: None,
        "model_provider_port_on": lambda *_a, **_k: object(),
        "serve_on_hosted_provider": _nothing,
        "release_session": _nothing,
        "track_request": lambda *_a, **_k: None,
        "record_attempt": lambda *_a, **_k: None,
        "resolve_model_pricing": _lookup,
        "resolve_provider_selector": lambda *_a, **_k: ResolvedProvider(
            instance="openai",
            provider=LLMProvider.OPENAI,
            model="text-embedding-3-small",
            kwargs={"api_key": "sk-test"},
        ),
    }
    for name, replacement in patches.items():
        monkeypatch.setattr(f"{_SCAFFOLD}.{name}", replacement)


def _request_args(
    call_provider: Callable[[ResolvedProvider], Awaitable[object]],
    log_writer: Any = None,
) -> dict[str, Any]:
    api_key = SimpleNamespace(
        id="key-1",
        user_id="user-1",
        exclude_from_budget=False,
        reject_user_mismatch=None,
        is_service_key=False,
    )
    return {
        "endpoint": "/v1/embeddings",
        "raw_request": _request(),
        "response": Response(),
        "auth_result": (api_key, False),
        "db": _StubDb(),
        "config": GatewayConfig(),
        "log_writer": SimpleNamespace(put=_nothing) if log_writer is None else log_writer,
        "model": "openai/text-embedding-3-small",
        "user": None,
        "budgets": SimpleNamespace(),
        "lookup_pricing": False,
        "billing": PassthroughBilling(
            report=lambda _result: ReportedUsage(input_tokens=10), meter=None, reports_tokens=True
        ),
        "estimate": lambda _pricing: _HELD,
        "call_provider": call_provider,
    }


@pytest.mark.asyncio
async def test_a_disconnect_during_the_provider_call_releases_the_budget_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refunded: list[ReservationHandle] = []

    async def refund(_db: object, handle: ReservationHandle) -> None:
        refunded.append(handle)

    _patch_scaffold(monkeypatch, refund)

    async def call_provider(_resolved: ResolvedProvider) -> object:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await run_passthrough(**_request_args(call_provider))

    assert [handle.estimate for handle in refunded] == [_HELD]


@pytest.mark.asyncio
async def test_a_disconnect_after_the_provider_answered_settles_the_spend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refunded: list[ReservationHandle] = []
    settled: list[Decimal] = []

    async def refund(_db: object, handle: ReservationHandle) -> None:
        refunded.append(handle)

    async def reconcile(_db: object, _handle: ReservationHandle, cost: object, **_kwargs: object) -> None:
        settled.append(Decimal(str(cost)))

    _patch_scaffold(monkeypatch, refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", reconcile)
    monkeypatch.setattr(
        f"{_SCAFFOLD}.price_usage", lambda *_args, **_kwargs: SimpleNamespace(cost=_SETTLED, meters={}, lines=[])
    )

    async def call_provider(_resolved: ResolvedProvider) -> object:
        return object()

    async def put(_row: object) -> None:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await run_passthrough(**_request_args(call_provider, log_writer=SimpleNamespace(put=put)))

    assert refunded == []
    assert settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_settlement_error_on_a_served_request_refunds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refunded: list[ReservationHandle] = []

    async def refund(_db: object, handle: ReservationHandle) -> None:
        refunded.append(handle)

    async def reconcile(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("settlement row is gone")

    _patch_scaffold(monkeypatch, refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", reconcile)

    async def call_provider(_resolved: ResolvedProvider) -> object:
        return object()

    with pytest.raises(RuntimeError):
        await run_passthrough(**_request_args(call_provider))

    # The request was served, so a settle that failed must not give its hold back: the
    # sweep reclaims it, and the spend it stood for is still owed.
    assert refunded == []
