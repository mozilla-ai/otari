"""The pass-through tail settles or refunds a reservation on every exit.

A client that hangs up cancels the request task, so the provider call and the
settlement after it can each be interrupted. The reservation is placed before
dispatch, so leaving it alone holds the estimate against the user until the TTL
sweep reclaims it, and refunding it after the provider answered gives back a hold
the provider's bill kept. Every request here was served, so every one of them
settles, whether the interruption lands mid-settle, mid-charge or mid-refund.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import anyio
import pytest
from any_llm.constants import LLMProvider
from fastapi import HTTPException, Response, status
from starlette.applications import Starlette
from starlette.requests import Request

from gateway.api.routes import _passthrough as _passthrough_module
from gateway.api.routes._passthrough import PassthroughOutcome, StoppedBeforeSendingError, run_passthrough
from gateway.core.config import GatewayConfig
from gateway.models.usage import UsageLog
from gateway.services.budgets import ZERO, ReservationHandle
from gateway.services.inference import PassthroughBilling, ReportedUsage
from gateway.services.provider_kwargs import ResolvedProvider
from gateway.services.upstream_redaction import PASSTHROUGH_PROVIDER_ERROR_DETAIL

_HELD = Decimal("1.25")
_SETTLED = Decimal("0.40")

_SCAFFOLD = "gateway.api.routes._passthrough"
_RESERVATION = "reservation-1"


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
    """The request session, which these requests only roll back to recover from a failure."""

    def __init__(self) -> None:
        self.rollbacks = 0

    def begin_nested(self) -> Any:
        return _Savepoint()

    async def rollback(self) -> None:
        self.rollbacks += 1


class _Savepoint:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


async def _nothing(*_args: object, **_kwargs: object) -> None:
    return None


async def _lookup(*_args: object, **_kwargs: object) -> object:
    return None


async def _committed(*_args: object, **_kwargs: object) -> bool:
    return True


class _Ledger:
    """What the budget service would have written, as the scaffold asks it to.

    ``settle`` stands in for :func:`reconcile_reservation` and ``refund`` for
    :func:`refund_reservation`, which one request reaches at most once between
    them: the one it becomes terminal with is the one recorded.
    """

    def __init__(self) -> None:
        self.settled: list[Decimal] = []
        self.refunded: list[Decimal] = []

    async def settle(
        self,
        _db: object,
        handle: ReservationHandle,
        cost: object,
        *,
        on_claim: Callable[[], Awaitable[None]] | None = None,
        **_kwargs: object,
    ) -> None:
        self.settled = [Decimal(str(cost))]
        # The real settle runs this inside the transaction that claims the reservation.
        if on_claim is not None:
            await on_claim()

    async def refund(self, _db: object, handle: ReservationHandle) -> None:
        self.refunded.append(handle.estimate)


class _Charge:
    """A deployment charge that records what it settled at, and waits for the test before it settles.

    By default it funds the call without holding anything, as an adapter that places no hold does,
    so what those tests follow is the charge and the reservation. ``holds`` makes it hold the
    estimate it is asked for, so a test can follow the release beside them.
    """

    def __init__(self, *, holds: bool = False) -> None:
        # Named on a hold the scaffold cannot end, so its log line reads as a real charge's.
        self.organization_id = uuid.uuid4()
        self.starting = asyncio.Event()
        # Not ``release``: that name is the hold's release on the same object.
        self.gate = asyncio.Event()
        self.settled: list[Decimal | None] = []
        # The key each charge carried, so a charge written again after a rollback is checked
        # to be the same one rather than a second.
        self.keys: list[str | None] = []
        self.holds = holds
        # What each release gave back, so a hold an adapter keeps is checked to be ended again
        # by the fallback rather than left claimed.
        self.released: list[Decimal] = []

    async def hold(self, amount: Decimal, **_kwargs: object) -> Decimal:
        return amount if self.holds else ZERO

    async def release(self, amount: Decimal, **_kwargs: object) -> None:
        self.released.append(amount)

    async def settle(
        self,
        cost: Decimal | None,
        *,
        savepoint: Callable[[], Any],
        key: str | None = None,
        **_kwargs: object,
    ) -> None:
        # The charge is in flight from here, so a cancellation now lands inside it.
        self.starting.set()
        await self.gate.wait()
        async with savepoint():
            self.settled.append(cost)
            self.keys.append(key)


def _patch_ledger(monkeypatch: pytest.MonkeyPatch, ledger: _Ledger) -> None:
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", ledger.settle)


def _patch_scaffold(monkeypatch: pytest.MonkeyPatch, refund: Callable[..., Awaitable[None]]) -> None:
    """Stand in for every call the scaffold makes around the provider call, ``refund`` included."""

    async def reserve(*_args: object, **_kwargs: object) -> ReservationHandle:
        return ReservationHandle(
            user_id="user-1",
            estimate=_HELD,
            reserved=True,
            strategy="for_update",
            reservation_id=_RESERVATION,
            scope_ceilings=(),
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
        "load_request_provider_filter": _nothing,
        "country_gate_for": _nothing,
        "resolve_request_allowlist": _nothing,
        "organization_key_refusal": lambda *_a, **_k: None,
        "ensure_provider_country": lambda *_a, **_k: None,
        "model_provider_port_on": lambda *_a, **_k: object(),
        "serve_on_hosted_provider": _nothing,
        # The stub session's reads commit, so the hold it wrote has landed before the call.
        "release_session": _committed,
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
    db: Any = None,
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
        "db": _StubDb() if db is None else db,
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


def _priced(monkeypatch: pytest.MonkeyPatch) -> None:
    charged = SimpleNamespace(cost=_SETTLED, meters={}, lines=[], token_rates={})
    monkeypatch.setattr(_passthrough_module, "price_usage", lambda *_args, **_kwargs: charged)


async def _answer(_resolved: ResolvedProvider) -> object:
    return object()


async def _echo_provider(resolved: ResolvedProvider) -> object:
    """A result the scaffold can relabel, for a request whose alias rewrites its model."""
    return resolved


def _held(call: Callable[[], Coroutine[Any, Any, Any]]) -> tuple[asyncio.Task[Any], asyncio.Event, asyncio.Event]:
    """Run ``call`` as the request task, plus the two events a step it reaches holds on.

    The two are for the test to hand to the step it wants to catch mid-way: one
    it sets when the step has started, and one it sets to let the step finish.
    """
    return asyncio.ensure_future(call()), asyncio.Event(), asyncio.Event()


@pytest.mark.asyncio
async def test_a_disconnect_during_the_provider_call_releases_the_budget_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    calling, called, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def call_provider(_resolved: ResolvedProvider) -> object:
        called.set()
        await calling.wait()
        await release.wait()
        return object()

    request, _, _ = _held(lambda: run_passthrough(**_request_args(call_provider)))
    await called.wait()
    request.cancel()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == [_HELD]
    assert ledger.settled == []


@pytest.mark.asyncio
async def test_a_disconnect_during_the_usage_write_settles_the_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    _priced(monkeypatch)
    writing, written, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def put(_row: object) -> None:
        writing.set()
        await written.wait()
        await release.wait()
        raise RuntimeError("the log pool is exhausted")

    request, _, _ = _held(lambda: run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put))))
    await writing.wait()
    request.cancel()
    written.set()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_disconnect_while_a_failed_call_is_recorded_still_refunds_the_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scope cancel fires again at every checkpoint, so the refund after a provider error is shielded too."""
    ledger = _Ledger()

    async def refund(db: object, handle: ReservationHandle) -> None:
        # The real refund commits, which is a checkpoint a cancelled scope fires at.
        await asyncio.sleep(0)
        await ledger.refund(db, handle)

    _patch_scaffold(monkeypatch, refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", ledger.settle)
    writing, release = asyncio.Event(), asyncio.Event()

    async def put(_row: object) -> bool:
        writing.set()
        await release.wait()
        return True

    async def failing_provider(_resolved: ResolvedProvider) -> object:
        raise RuntimeError("the provider is down")

    scopes: list[anyio.CancelScope] = []

    async def request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await run_passthrough(**_request_args(failing_provider, log_writer=SimpleNamespace(put=put)))

    asking = asyncio.ensure_future(request())
    await writing.wait()
    scopes[0].cancel()
    release.set()
    await asking

    assert scopes[0].cancelled_caught is True
    assert ledger.refunded == [_HELD]
    assert ledger.settled == []


def _slow_settle(ledger: _Ledger, settling: asyncio.Event, release: asyncio.Event) -> Callable[..., Awaitable[None]]:
    """A settle that reports it started and waits for the test to let it finish."""

    async def settle(
        db: object,
        handle: ReservationHandle,
        cost: object,
        *,
        on_claim: Callable[[], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> None:
        settling.set()
        await release.wait()
        await _Ledger.settle(ledger, db, handle, cost, on_claim=on_claim, **kwargs)

    return settle


@pytest.mark.asyncio
async def test_a_disconnect_while_the_reservation_settles_finishes_the_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _Ledger()
    settling, release = asyncio.Event(), asyncio.Event()
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", _slow_settle(ledger, settling, release))
    _priced(monkeypatch)

    request, _, _ = _held(lambda: run_passthrough(**_request_args(_answer)))
    await settling.wait()
    request.cancel()
    await asyncio.sleep(0)
    # The disconnect waits for the charge instead of cutting the settle short.
    assert not request.done()
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_disconnect_by_canceling_the_scope_settles_the_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that hangs up cancels the request's scope, which is not the same as ``task.cancel()``."""
    ledger = _Ledger()
    settling, release = asyncio.Event(), asyncio.Event()
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", _slow_settle(ledger, settling, release))
    _priced(monkeypatch)
    scopes: list[anyio.CancelScope] = []

    async def request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await run_passthrough(**_request_args(_answer))

    asking = asyncio.ensure_future(request())
    await settling.wait()
    scopes[0].cancel()
    release.set()
    await asking

    assert scopes[0].cancelled_caught is True
    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_second_disconnect_while_the_reservation_settles_still_lets_it_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _Ledger()
    settling, release = asyncio.Event(), asyncio.Event()
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", _slow_settle(ledger, settling, release))
    _priced(monkeypatch)

    request, _, _ = _held(lambda: run_passthrough(**_request_args(_answer)))
    await settling.wait()
    request.cancel()
    await asyncio.sleep(0)
    request.cancel()
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_disconnect_while_the_deployment_charge_settles_still_charges_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The charge runs inside the shielded settlement, so a cancellation there finishes it."""
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    _priced(monkeypatch)
    charge = _Charge()

    async def admit(*_args: object, **_kwargs: object) -> _Charge:
        return charge

    async def hosted(_config: object, _port: object, resolved: ResolvedProvider, **_kwargs: object) -> ResolvedProvider:
        return resolved

    monkeypatch.setattr(_passthrough_module, "admit_deployment_paid", admit)
    monkeypatch.setattr(_SCAFFOLD + ".billing_port_on", lambda *_a, **_k: None)
    monkeypatch.setattr(_SCAFFOLD + ".log_gateway_rejection", _nothing)
    monkeypatch.setattr(_SCAFFOLD + ".serve_on_hosted_provider", hosted)
    request, _, _ = _held(lambda: run_passthrough(**_request_args(_echo_provider)))
    await charge.starting.wait()
    request.cancel()
    await asyncio.sleep(0)
    # The disconnect waits for the charge instead of dropping it with the session.
    assert not request.done()
    charge.gate.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert charge.settled == [_SETTLED]
    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_failed_reservation_settle_rolls_back_and_records_the_held_estimate(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ledger = _Ledger()
    attempts: list[Decimal] = []

    async def settle(
        db: object,
        handle: ReservationHandle,
        cost: object,
        *,
        on_claim: Callable[[], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> None:
        attempts.append(Decimal(str(cost)))
        if len(attempts) == 1:
            raise RuntimeError("settlement row is gone")
        await _Ledger.settle(ledger, db, handle, cost, on_claim=on_claim, **kwargs)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _priced(monkeypatch)
    db = _StubDb()

    with caplog.at_level("ERROR"):
        outcome = await run_passthrough(**_request_args(_answer, db=db))

    # The request was served, so a settle that failed still records what it was priced at, and
    # the session is rolled back first or the second write could not run at all. It settled, so
    # the caller is answered the call it already paid for rather than an error for it.
    assert isinstance(outcome, PassthroughOutcome)
    assert db.rollbacks == 1
    assert ledger.refunded == []
    assert attempts == [_SETTLED, _SETTLED]
    assert ledger.settled == [_SETTLED]
    assert "recording" in caplog.text


def _hosted(monkeypatch: pytest.MonkeyPatch, charge: _Charge) -> None:
    """Serve the request deployment-paid, through ``charge``, which is what settlement charges."""

    async def admit(*_args: object, **_kwargs: object) -> _Charge:
        return charge

    async def hosted(_config: object, _port: object, resolved: ResolvedProvider, **_kwargs: object) -> ResolvedProvider:
        return resolved

    monkeypatch.setattr(_passthrough_module, "admit_deployment_paid", admit)
    monkeypatch.setattr(_SCAFFOLD + ".billing_port_on", lambda *_a, **_k: None)
    monkeypatch.setattr(_SCAFFOLD + ".log_gateway_rejection", _nothing)
    monkeypatch.setattr(_SCAFFOLD + ".serve_on_hosted_provider", hosted)


@pytest.mark.asyncio
async def test_a_failed_settle_charges_the_deployment_again_under_the_same_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rollback drops the charge's savepoint, so the fallback rewrites it under the call's key."""
    ledger = _Ledger()
    charge = _Charge()
    charge.gate.set()
    attempts = 0

    async def settle(
        db: object,
        handle: ReservationHandle,
        cost: object,
        *,
        on_claim: Callable[[], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement row is gone")
        await _Ledger.settle(ledger, db, handle, cost, on_claim=on_claim, **kwargs)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _priced(monkeypatch)
    _hosted(monkeypatch, charge)

    outcome = await run_passthrough(**_request_args(_echo_provider))

    # Settled on the fallback, so the answer is returned rather than an error for a paid call.
    assert isinstance(outcome, PassthroughOutcome)
    # Charged before the reconcile that failed, then charged again once the fallback replaced it,
    # so the organization pays for a request the rollback would have left free. Both carry the
    # call's key, so the port charges the second one only if the first left no charge behind.
    assert charge.settled == [_SETTLED, _SETTLED]
    assert len(charge.keys) == 2
    assert charge.keys[0] == charge.keys[1]
    assert charge.keys[0]


@pytest.mark.asyncio
async def test_a_failed_settle_records_the_scoped_hold_when_the_user_held_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user with no budget holds nothing, so the estimate alone would settle it at zero."""
    ledger = _Ledger()
    scoped = Decimal("1.75")

    async def reserve(*_args: object, **_kwargs: object) -> ReservationHandle:
        return ReservationHandle(
            user_id="user-1",
            estimate=Decimal(0),
            reserved=False,
            strategy="for_update",
            scoped_estimate=scoped,
            scope_ceilings=(),
        )

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reserve_budget", reserve)

    # The rate cannot price the answer, so pricing never ran and the holds are all it owes.
    def price(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("the rate's rules do not fit these facts")

    monkeypatch.setattr(_passthrough_module, "price_usage", price)
    settled: list[Decimal] = []

    async def record(_db: object, handle: ReservationHandle, cost: object, **_kwargs: object) -> None:
        settled.append(Decimal(str(cost)))

    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", record)

    outcome = await run_passthrough(**_request_args(_answer))

    assert isinstance(outcome, PassthroughOutcome)
    # The answer was never priced, so the fallback settles at what its scoped ceiling held rather
    # than at the user's zero.
    assert settled == [scoped]


def _fail_then(
    failing: Callable[..., Awaitable[None]], recording: Callable[..., Awaitable[None]]
) -> Callable[..., Awaitable[None]]:
    """A settle that fails the first time it is asked and records every later one."""
    calls = 0

    async def settle(*args: object, **kwargs: object) -> None:
        nonlocal calls
        calls += 1
        await (failing if calls == 1 else recording)(*args, **kwargs)

    return settle


@pytest.mark.asyncio
async def test_a_pricing_error_on_a_served_request_records_the_held_estimate_and_its_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rate cannot price the answer, so the request owes what it held, and its row still lands."""
    ledger = _Ledger()

    def price(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("the rate's rules do not fit these facts")

    _patch_ledger(monkeypatch, ledger)
    monkeypatch.setattr(f"{_SCAFFOLD}.price_usage", price)
    db = _StubDb()
    rows: list[UsageLog] = []

    async def put(row: object) -> None:
        assert isinstance(row, UsageLog)
        rows.append(row)

    outcome = await run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put), db=db))

    assert isinstance(outcome, PassthroughOutcome)
    assert db.rollbacks == 1
    assert ledger.refunded == []
    assert ledger.settled == [_HELD]
    # A served request whose rate cannot price it still lands the answer's row, carrying what
    # the fallback settled it at.
    assert [(row.status, row.cost) for row in rows] == [("success", _HELD)]


@pytest.mark.asyncio
async def test_a_failed_usage_write_still_settles_the_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _Ledger()
    _patch_ledger(monkeypatch, ledger)
    _priced(monkeypatch)

    async def put(_row: object) -> None:
        raise RuntimeError("the log pool is exhausted")

    await run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put)))

    assert ledger.refunded == []
    assert ledger.settled == [_SETTLED]


@pytest.mark.asyncio
async def test_a_failed_refund_late_in_the_provider_call_leaves_the_hold_for_the_sweep(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nothing was served, so a refund that fails charges nothing: the hold waits for the sweep."""
    ledger = _Ledger()
    refunding, failed, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def refund(_db: object, handle: ReservationHandle) -> None:
        refunding.set()
        await failed.wait()
        await release.wait()
        raise RuntimeError("the reservation row is gone")

    _patch_scaffold(monkeypatch, refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", ledger.settle)
    calling, release_call = asyncio.Event(), asyncio.Event()

    async def call_provider(_resolved: ResolvedProvider) -> object:
        calling.set()
        await release_call.wait()
        return object()

    request, _, _ = _held(lambda: run_passthrough(**_request_args(call_provider)))
    await calling.wait()
    request.cancel()
    release_call.set()
    await refunding.wait()
    failed.set()
    await asyncio.sleep(0)
    release.set()

    with caplog.at_level("ERROR"):
        with pytest.raises(asyncio.CancelledError):
            await request

    assert ledger.settled == []
    assert ledger.refunded == []
    assert "waits for the sweep" in caplog.text


@pytest.mark.asyncio
async def test_a_disconnect_during_the_provider_call_releases_the_deployment_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deployment's hold goes back beside the refund, so a hang-up claims neither one."""
    ledger = _Ledger()
    charge = _Charge(holds=True)
    _patch_ledger(monkeypatch, ledger)
    _hosted(monkeypatch, charge)
    calling, release = asyncio.Event(), asyncio.Event()

    async def call_provider(_resolved: ResolvedProvider) -> object:
        calling.set()
        await release.wait()
        return object()

    request = asyncio.ensure_future(run_passthrough(**_request_args(call_provider)))
    await calling.wait()
    request.cancel()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert ledger.refunded == [_HELD]
    assert ledger.settled == []
    # Nothing was served, so the estimate the deployment held comes back with the reservation.
    assert charge.released == [_HELD]
    assert charge.settled == []


@pytest.mark.asyncio
async def test_a_failed_settle_releases_the_deployment_hold_again_after_its_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rollback undoes the release the settle wrote, so the fallback owes the same release."""
    ledger = _Ledger()
    charge = _Charge(holds=True)
    charge.gate.set()
    attempts = 0

    async def settle(
        db: object,
        handle: ReservationHandle,
        cost: object,
        *,
        on_claim: Callable[[], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement row is gone")
        await _Ledger.settle(ledger, db, handle, cost, on_claim=on_claim, **kwargs)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _priced(monkeypatch)
    _hosted(monkeypatch, charge)

    outcome = await run_passthrough(**_request_args(_echo_provider))

    assert isinstance(outcome, PassthroughOutcome)
    # Released on the way to the settle that failed, and released again on the fallback that
    # replaced it, whose commit is the one that lands.
    assert charge.released == [_HELD, _HELD]


@pytest.mark.asyncio
async def test_a_settle_that_cannot_be_recorded_at_all_is_answered_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither the settle nor the fallback recorded the charge, so the request is not answered as served."""
    ledger = _Ledger()

    async def settle(_db: object, _handle: ReservationHandle, _cost: object, **_kwargs: object) -> None:
        raise RuntimeError("settlement row is gone")

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _priced(monkeypatch)

    with pytest.raises(HTTPException) as refused:
        await run_passthrough(**_request_args(_answer))

    assert refused.value.status_code == 502
    assert ledger.refunded == []
    assert ledger.settled == []


@pytest.mark.asyncio
async def test_a_disconnect_during_the_fallback_still_releases_charges_and_settles_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recovery is one shielded unit, so a hang-up inside it leaves nothing half done.

    A cancellation that reached between the charge and the settle would keep the charge and lose
    the hold release, and one that reached the rollback would skip the recovery entirely. Neither
    may happen: the recovery runs to its end and the drop is raised once it has.
    """
    ledger = _Ledger()
    charge = _Charge(holds=True)
    charge.gate.set()
    recovering, release = asyncio.Event(), asyncio.Event()
    attempts = 0

    async def settle(
        db: object,
        handle: ReservationHandle,
        cost: object,
        *,
        on_claim: Callable[[], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement row is gone")
        # The fallback's own settle is what the test holds open to send the disconnect into.
        recovering.set()
        await release.wait()
        await _Ledger.settle(ledger, db, handle, cost, on_claim=on_claim, **kwargs)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _priced(monkeypatch)
    _hosted(monkeypatch, charge)

    request = asyncio.ensure_future(run_passthrough(**_request_args(_echo_provider)))
    await recovering.wait()
    request.cancel()
    await asyncio.sleep(0)
    # The recovery finishes before the disconnect is raised.
    assert not request.done()
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    # The request was served and settled: the organization is charged once, the release is
    # written twice (once per settle, the first undone by the rollback), and the spend is recorded.
    assert charge.settled == [_SETTLED, _SETTLED]
    assert charge.released == [_HELD, _HELD]
    assert ledger.settled == [_SETTLED]
    assert ledger.refunded == []


@pytest.mark.asyncio
async def test_a_writer_that_refuses_the_row_is_not_read_as_having_taken_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full queue drops the row, so the settle that failed must still land one for the request."""
    ledger = _Ledger()
    rows: list[UsageLog] = []
    refusals = 0

    async def put(row: object) -> bool:
        nonlocal refusals
        assert isinstance(row, UsageLog)
        # The first put is the settle's, which a full queue refuses without raising; a writer
        # that raises nothing is still a writer that took nothing.
        refusals += 1
        if refusals == 1:
            return False
        rows.append(row)
        return True

    attempts = 0

    async def settle(_db: object, _handle: ReservationHandle, _cost: object, **_kwargs: object) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement row is gone")
        ledger.settled.append(_SETTLED)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _priced(monkeypatch)

    await run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put)))

    # The refused row is not the request's only record, so the fallback writes one that lands.
    assert [(row.status, row.cost) for row in rows] == [("success", _SETTLED)]


def _exempt_key(*, holds: bool = False) -> _Charge:
    """A request on a budget-exempt key, deployed paid, whose legs hold nothing.

    The adapters in these tests hold nothing unless asked, which is what an exempt key looks
    like: no user spend, no scoped ceiling, and only the deployment's own hold to charge against.
    """
    return _Charge(holds=holds)


@pytest.mark.asyncio
async def test_an_exempt_key_with_no_price_still_charges_the_deployment_its_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing holds, so the budget legs owe zero and only the deployment charge is left."""

    async def reserve(*_args: object, **_kwargs: object) -> ReservationHandle:
        return ReservationHandle(
            user_id="user-1",
            estimate=ZERO,
            reserved=False,
            strategy="for_update",
            scope_ceilings=(),
            counts_toward_budget=False,
        )

    def price(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("the rate's rules do not fit these facts")

    ledger = _Ledger()
    charge = _exempt_key()
    charge.gate.set()
    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reserve_budget", reserve)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", ledger.settle)
    monkeypatch.setattr(_passthrough_module, "price_usage", price)
    _hosted(monkeypatch, charge)

    outcome = await run_passthrough(**_request_args(_answer))

    assert isinstance(outcome, PassthroughOutcome)
    # The user leg owes nothing, so it settles at zero and adds no spend.
    assert ledger.settled == [ZERO]
    # The organization still owes what the deployment paid for the call.
    assert charge.settled == [_HELD]


@pytest.mark.asyncio
async def test_an_answer_whose_report_fails_still_returns_the_settled_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No row exists to build, so the request must not be answered 500 for an answer it paid for."""
    ledger = _Ledger()
    rows: list[UsageLog] = []

    async def put(row: object) -> bool:
        assert isinstance(row, UsageLog)
        rows.append(row)
        return True

    def report(_result: object) -> ReportedUsage:
        raise RuntimeError("the provider's usage is unreadable")

    async def reserve(*_args: object, **_kwargs: object) -> ReservationHandle:
        # No ledger id, so the settle writes no reservation row and needs no session of its own.
        return ReservationHandle(
            user_id="user-1", estimate=_HELD, reserved=True, strategy="for_update", scope_ceilings=()
        )

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reserve_budget", reserve)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", ledger.settle)
    args = _request_args(_answer, log_writer=SimpleNamespace(put=put))
    args["billing"] = PassthroughBilling(report=report, meter=None, reports_tokens=True)

    outcome = await run_passthrough(**args)

    assert isinstance(outcome, PassthroughOutcome)
    assert ledger.settled == [_HELD]
    assert ledger.refunded == []
    # A success row for the answer that was returned, priced at what it settled at, with no
    # token counts, because the provider reported none the gateway could read.
    assert [(row.status, row.cost, row.prompt_tokens, row.completion_tokens) for row in rows] == [
        ("success", _HELD, None, None)
    ]


@pytest.mark.asyncio
async def test_a_row_taken_unpriced_settles_at_zero_when_its_settle_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An accepted row with no cost was unpriced, so the normal path settles it at zero."""
    ledger = _Ledger()
    rows: list[UsageLog] = []
    attempts = 0

    async def put(row: object) -> bool:
        assert isinstance(row, UsageLog)
        rows.append(row)
        return True

    async def settle(_db: object, _handle: ReservationHandle, cost: object, **_kwargs: object) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement row is gone")
        ledger.settled.append(Decimal(str(cost)))

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    # A rate with nothing to say about the answer leaves the row it accepted unpriced.
    monkeypatch.setattr(_passthrough_module, "price_usage", lambda *_args, **_kwargs: None)

    outcome = await run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put)))

    assert isinstance(outcome, PassthroughOutcome)
    # The row stays unpriced, and the budget leg matches it at zero rather than booking an
    # estimate the charge never saw.
    assert [(row.status, row.cost) for row in rows] == [("success", None)]
    assert ledger.settled == [ZERO]


@pytest.mark.asyncio
async def test_a_bring_your_own_key_request_that_fails_to_settle_records_what_its_user_owes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deployment paid nothing, so the row and the outcome carry the user's hold, not the estimate."""
    rows: list[UsageLog] = []
    settled: list[Decimal] = []
    # Larger than what the user held, which only a deployment-paid call is ever worth.
    admitted_at = _HELD + Decimal("1.00")

    async def record(_db: object, _handle: ReservationHandle, cost: object, **_kwargs: object) -> None:
        settled.append(Decimal(str(cost)))

    async def put(row: object) -> bool:
        assert isinstance(row, UsageLog)
        rows.append(row)
        return True

    _patch_scaffold(monkeypatch, _Ledger().refund)
    # The rate raises before the settle reaches its reservation, so the recovery is the first
    # settle asked; it lands, and the fallback lands the row beside it.
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", record)

    # Nothing prices the answer, so the hold is all the request can be shown to be worth.
    def price(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("the rate's rules do not fit these facts")

    monkeypatch.setattr(_passthrough_module, "price_usage", price)
    args = _request_args(_answer, log_writer=SimpleNamespace(put=put))
    args["estimate"] = lambda _pricing: admitted_at

    # The request is served on its own credential, so no deployment charge backs it.
    outcome = await run_passthrough(**args)

    assert isinstance(outcome, PassthroughOutcome)
    # The user is charged what it held, not the larger estimate the call was admitted on.
    assert settled == [_HELD]
    assert [(row.status, row.cost) for row in rows] == [("success", _HELD)]
    assert outcome.cost == _HELD


@pytest.mark.asyncio
async def test_a_pricing_answer_with_no_cost_settles_the_wallet_at_zero_when_the_writer_refuses_its_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pricing ran and answered nothing, so both legs settle at zero, whether or not the row landed."""
    ledger = _Ledger()
    charge = _Charge(holds=True)
    charge.gate.set()
    rows: list[UsageLog] = []
    attempts = 0

    async def settle(_db: object, _handle: ReservationHandle, cost: object, **_kwargs: object) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement row is gone")
        ledger.settled.append(Decimal(str(cost)))

    async def put(row: object) -> bool:
        assert isinstance(row, UsageLog)
        rows.append(row)
        # The settle's own write is the full queue the writer refuses; the recovery's lands.
        return len(rows) > 1

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    # A rate with nothing to say about the answer prices it at no cost, which the normal path
    # settles on both legs at zero.
    monkeypatch.setattr(_passthrough_module, "price_usage", lambda *_args, **_kwargs: None)
    _hosted(monkeypatch, charge)

    outcome = await run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put)))

    assert isinstance(outcome, PassthroughOutcome)
    # The refused row was not taken, so the recovery wrote the one that landed, and it is
    # unpriced like the answer rather than carrying the estimate the recovery settled.
    assert [(row.status, row.cost) for row in rows] == [("success", None), ("success", None)]
    # Neither leg is charged for an answer the rate priced at no cost. The recovery charges the
    # deployment under the call's key at zero, which is what a port that never saw the first
    # charge records, and the user's spend settles at zero beside it.
    assert ledger.settled == [ZERO]
    assert charge.settled[0] in (None, ZERO)
    assert charge.settled[1] == ZERO
    assert len(set(charge.keys)) == 1
    # The outcome reports the price the rate gave, which is none, matching the row.
    assert outcome.cost is None


@pytest.mark.asyncio
async def test_a_refused_request_refunds_through_a_cancelled_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scope cancelled while the refusal refunds must not strand the holds it gives back."""
    ledger = _Ledger()
    charge = _exempt_key(holds=True)
    scopes: list[anyio.CancelScope] = []
    refunding = asyncio.Event()

    async def refund(_db: object, handle: ReservationHandle) -> None:
        refunding.set()
        # The refusal is raised from inside a scope that is cancelled as the refund runs.
        scopes[0].cancel()
        await asyncio.sleep(0)
        ledger.refunded.append(handle.estimate)

    async def call_provider(_resolved: ResolvedProvider) -> object:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="refused")

    _patch_scaffold(monkeypatch, refund)
    _hosted(monkeypatch, charge)

    async def request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await run_passthrough(**_request_args(call_provider))

    await request()

    assert refunding.is_set()
    # The caller may go on after a refusal, so the cancellation is what ends the request.
    assert scopes[0].cancelled_caught
    # Both holds went back, and the scope counted a cancellation rather than anything left behind.
    assert charge.released == [_HELD]
    assert ledger.refunded == [_HELD]
    assert scopes[0].cancel_called is True


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_a_failed_call_whose_refund_fails_raises_that_failure_unless_it_was_cancelled(
    monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    async def refund(_db: object, _handle: ReservationHandle) -> None:
        if cancelled:
            request.cancel()
            await asyncio.sleep(0)
        raise RuntimeError("the reservation row is gone")

    async def failing_provider(_resolved: ResolvedProvider) -> object:
        raise ValueError("the provider is down")

    _patch_scaffold(monkeypatch, refund)
    request = asyncio.ensure_future(run_passthrough(**_request_args(failing_provider)))

    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await request


@pytest.mark.asyncio
async def test_a_scope_cancelled_while_the_reservation_is_refused_ends_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def reserve(*_args: object, **_kwargs: object) -> ReservationHandle:
        scope.cancel()
        await asyncio.sleep(0)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="refused")

    _patch_scaffold(monkeypatch, _nothing)
    monkeypatch.setattr(f"{_SCAFFOLD}.reserve_budget", reserve)

    with anyio.CancelScope() as scope:
        await run_passthrough(**_request_args(_nothing))

    assert scope.cancelled_caught


@pytest.mark.asyncio
async def test_a_cancellation_during_a_job_start_still_runs_the_hook_that_records_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job's record is written with the answer, so a cancelled start still records its render."""
    ledger = _Ledger()
    charge = _Charge(holds=True)
    charge.gate.set()
    settling, release = asyncio.Event(), asyncio.Event()
    recorded: list[object] = []

    async def settle(
        db: object,
        handle: ReservationHandle,
        cost: object,
        *,
        on_claim: Callable[[], Awaitable[None]] | None = None,
        **kwargs: object,
    ) -> None:
        settling.set()
        await release.wait()
        await _Ledger.settle(ledger, db, handle, cost, on_claim=on_claim, **kwargs)

    hook_running, hook_can_finish = asyncio.Event(), asyncio.Event()

    async def on_served(outcome: PassthroughOutcome[object]) -> None:
        hook_running.set()
        await hook_can_finish.wait()
        recorded.append(outcome)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)
    _hosted(monkeypatch, charge)
    args = _request_args(_answer)
    args["billing"] = PassthroughBilling(
        report=lambda _result: ReportedUsage(), meter=None, reports_tokens=False, bills_on_completion=True
    )
    args["keep_hold"] = timedelta(minutes=15)
    args["on_served"] = on_served

    request = asyncio.ensure_future(run_passthrough(**args))
    await settling.wait()
    request.cancel()
    await asyncio.sleep(0)
    # The cancellation waits for the settle, so the hook that records the job still runs.
    release.set()
    await hook_running.wait()
    request.cancel()
    await asyncio.sleep(0)
    assert not request.done()
    hook_can_finish.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    # The hook ran once, with the settled outcome, so the job a cancelled start rendered is
    # recorded and its hold reaches the read or the sweep.
    (outcome,) = recorded
    # The record carries the hold the start placed, so the job's read or the sweep can end it.
    assert isinstance(outcome, PassthroughOutcome)
    assert outcome.held == _HELD
    assert outcome.hold_id
    # A job billed on completion settles its reservation at zero, and keeps its hold for the job.
    assert ledger.settled == [ZERO]
    assert charge.released == []


@pytest.mark.asyncio
async def test_a_recovery_that_fails_writes_a_row_without_the_databases_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure a settle raises can carry a statement's bound parameters, so its row says none."""
    ledger = _Ledger()
    rows: list[UsageLog] = []
    secret = "password=postgres://user:swordfish@db"

    async def put(row: object) -> bool:
        assert isinstance(row, UsageLog)
        rows.append(row)
        return True

    async def settle(*_args: object, **_kwargs: object) -> None:
        # Both the settle and the recovery fail, so the request lands an error row rather than a
        # settled one.
        raise RuntimeError(secret)

    _patch_scaffold(monkeypatch, ledger.refund)
    monkeypatch.setattr(f"{_SCAFFOLD}.reconcile_reservation", settle)

    def price(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError(secret)

    monkeypatch.setattr(_passthrough_module, "price_usage", price)

    with pytest.raises(HTTPException) as refused:
        await run_passthrough(**_request_args(_answer, log_writer=SimpleNamespace(put=put)))

    assert refused.value.status_code == 502
    expected = ("error", PASSTHROUGH_PROVIDER_ERROR_DETAIL)
    assert [(row.status, row.error_message) for row in rows] == [expected]
    assert secret not in (rows[0].error_message or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("released", [True, False])
async def test_a_call_stopped_before_sending_and_cancelled_ends_cancelled(
    monkeypatch: pytest.MonkeyPatch, released: bool
) -> None:
    ledger = _Ledger()
    refunding, release = asyncio.Event(), asyncio.Event()

    async def refund(db: object, handle: ReservationHandle) -> None:
        refunding.set()
        await release.wait()
        await ledger.refund(db, handle)

    _patch_scaffold(monkeypatch, refund)
    charge = _Charge(holds=True)
    if not released:

        async def fails(_amount: Decimal, **_kwargs: object) -> None:
            raise RuntimeError("the funds service is down")

        monkeypatch.setattr(charge, "release", fails)
    _hosted(monkeypatch, charge)

    async def stop(_resolved: ResolvedProvider) -> object:
        raise StoppedBeforeSendingError

    request = asyncio.ensure_future(run_passthrough(**_request_args(stop)))
    await refunding.wait()
    request.cancel()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await request
    assert ledger.refunded == [_HELD]


@pytest.mark.asyncio
@pytest.mark.parametrize("released", [True, False])
async def test_a_call_stopped_before_sending_fails_if_its_deployment_hold_stays(
    monkeypatch: pytest.MonkeyPatch, released: bool
) -> None:
    ledger = _Ledger()
    _patch_scaffold(monkeypatch, ledger.refund)
    charge = _Charge(holds=True)
    if not released:
        monkeypatch.setattr(charge, "release", AsyncMock(side_effect=RuntimeError("the funds service is down")))
    _hosted(monkeypatch, charge)

    async def stop(_resolved: ResolvedProvider) -> object:
        raise StoppedBeforeSendingError

    with pytest.raises(HTTPException) as refused:
        await run_passthrough(**_request_args(stop))
    assert isinstance(refused.value, StoppedBeforeSendingError) is released
    assert refused.value.status_code == (409 if released else 503)
    assert ledger.refunded == [_HELD]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row", "fate"), [(_RESERVATION, "waits for the sweep"), (None, "no ledger row, so no sweep gives its hold back")]
)
async def test_a_refund_that_fails_logs_whether_the_sweep_gives_the_hold_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, row: str | None, fate: str
) -> None:
    async def refused(_resolved: ResolvedProvider) -> object:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="refused")

    _patch_scaffold(monkeypatch, AsyncMock(side_effect=RuntimeError("the reservation row is gone")))
    held = ReservationHandle(
        user_id="user-1",
        estimate=_HELD,
        reserved=True,
        strategy="for_update",
        reservation_id=row,
        scope_ceilings=(),
    )
    monkeypatch.setattr(f"{_SCAFFOLD}.reserve_budget", AsyncMock(return_value=held))

    with caplog.at_level("ERROR"), pytest.raises(HTTPException):
        await run_passthrough(**_request_args(refused))

    assert fate in caplog.text
