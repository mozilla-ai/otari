"""Unit tests for the vision side-call billing order in ``resolve_request_context``.

The vision describe call happens inside ``normalize_messages``, so by the time
the reservation top-up runs its cost is already incurred. These tests pin the
guarantee documented on ``_log_vision_side_call``: the side-call is billed
even when the top-up rejects with 402, while the main reservation is still
refunded. The row and the spend commit are settled apart, so a retry after
either fails never writes the row a second time.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from any_llm.types.completion import CompletionUsage
from fastapi import HTTPException, Request, Response
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

import gateway.api.routes._pipeline as pipeline
from _unavailable_model_support import reporter_with_null_listener
from gateway.api.routes import chat
from gateway.container import build_container
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import ProviderAttachmentRefusedError
from gateway.log_config import logger as gateway_logger
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services import pricing_service
from gateway.services.budgets import ReservationHandle, estimate_tokens
from gateway.services.content_normalizer import attach_vision_usage
from gateway.services.tools import WorkspaceCodeExecutionPolicies
from gateway.types.key_scope import KeyScopeSet
from gateway.types.normalization_target import NormalizationTarget

_VISION_USAGE = CompletionUsage(prompt_tokens=200, completion_tokens=50, total_tokens=250)


class _Recorder:
    """Captures the billing and settlement primitives the pipeline invoked."""

    def __init__(self) -> None:
        self.usage_logged: list[dict[str, Any]] = []
        self.reserve_calls: list[dict[str, Any]] = []
        self.reconciled: list[float] = []
        self.refunded = 0

    def install(self, monkeypatch: pytest.MonkeyPatch, *, topup_status: int | None) -> None:
        async def fake_verify(*args: Any, **kwargs: Any) -> tuple[Any, bool]:
            # allowed_models mirrors the real APIKey column (None = unrestricted); the
            # pipeline's model-access check reads it. workspace_id mirrors the
            # same column resolve_workspace_id reads for organization-scoped
            # provider keys (otari#643); a fixed value is fine, nothing here
            # exercises that resolution.
            return SimpleNamespace(
                id="key-1",
                user_id="user-1",
                allowed_models=None,
                exclude_from_budget=False,
                reject_user_mismatch=None,
                is_service_key=False,
                workspace_id=uuid.uuid4(),
                scopes=KeyScopeSet.unscoped(is_service_key=False),
            ), False

        async def fake_find_pricing(*args: Any, **kwargs: Any) -> None:
            return None

        # The key inherits (allowed_models None); the resolver would otherwise hit
        # the DB for the user default. This is a pure unit test, so stub it
        # unrestricted like the other DB-touching helpers.
        async def fake_resolve_allowlist(*args: Any, **kwargs: Any) -> None:
            return None

        # Same reason: the preamble resolves the already-known workspace's
        # organization to pick up any rate override. None means "no override",
        # which is what this test's deployment-wide pricing assumes.
        async def fake_organization_for_workspace_id(*args: Any, **kwargs: Any) -> None:
            return None

        async def fake_reserve(*args: Any, **kwargs: Any) -> ReservationHandle:
            self.reserve_calls.append(kwargs)
            return ReservationHandle(
                user_id="user-1", estimate=Decimal(0), reserved=True, strategy="for_update", scope_ceilings=()
            )

        async def fake_increase(*args: Any, **kwargs: Any) -> None:
            if topup_status is not None:
                raise HTTPException(status_code=topup_status, detail="budget exceeded")

        async def fake_log_usage(**kwargs: Any) -> float:
            self.usage_logged.append(kwargs)
            return 0.01

        async def fake_reconcile(db: Any, handle: Any, actual_cost: float) -> None:
            self.reconciled.append(actual_cost)

        async def fake_refund(db: Any, handle: Any) -> None:
            self.refunded += 1

        async def fake_check_rate_limit(request: Any, user_id: str) -> None:
            return None

        async def fake_minute_limits(*_args: object, **_kwargs: object) -> None:
            return None

        monkeypatch.setattr(pipeline, "verify_api_key_or_master_key", fake_verify)
        monkeypatch.setattr(pipeline, "check_rate_limit", fake_check_rate_limit)
        # The preamble prices through the request's price memo, which resolves here.
        monkeypatch.setattr(pricing_service, "resolve_model_pricing", fake_find_pricing)
        monkeypatch.setattr(pipeline, "resolve_request_allowlist", fake_resolve_allowlist)
        monkeypatch.setattr(pipeline, "organization_for_workspace_id", fake_organization_for_workspace_id)
        monkeypatch.setattr(pipeline, "reserve_budget", fake_reserve)
        monkeypatch.setattr(pipeline, "_budget_minute_limits", fake_minute_limits)
        monkeypatch.setattr(pipeline, "increase_reservation", fake_increase)
        monkeypatch.setattr(pipeline, "log_usage", fake_log_usage)
        monkeypatch.setattr(pipeline, "reconcile_reservation", fake_reconcile)
        monkeypatch.setattr(pipeline, "refund_reservation", fake_refund)


async def _normalize_with_vision(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
    return 5000, _VISION_USAGE


Normalizer = Callable[[NormalizationTarget], Awaitable[tuple[int, CompletionUsage | None]]]


async def _normalize_then_fail(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
    """Captions an image, then fails on a later attachment, as a file the caller cannot read does."""
    target.vision_spend.add(_VISION_USAGE)
    raise HTTPException(status_code=404, detail="file not found")


async def _resolve(
    config: GatewayConfig,
    normalize: Normalizer = _normalize_with_vision,
    db: Any = None,
) -> pipeline.RequestContext:
    app = SimpleNamespace(
        state=SimpleNamespace(
            container=build_container(config=GatewayConfig()), unavailable_model_reporter=reporter_with_null_listener()
        )
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": f"{API_ROOT}/chat/completions",
            "headers": [],
            "app": app,
        }
    )
    return await pipeline.resolve_request_context(
        adapter=chat._ADAPTER,
        raw_request=request,
        response=Response(),
        db=cast(AsyncSession, object() if db is None else db),
        uow=cast(UnitOfWork, object()),
        config=config,
        log_writer=cast(Any, object()),
        model="openai:gpt-4",
        user_id_from_request=None,
        estimate_prompt_chars=_PROMPT_CHARS,
        estimate_max_output_tokens=None,
        master_key_user_required_detail="user required",
        user_forbidden_detail="forbidden",
        code_execution_policies=cast(WorkspaceCodeExecutionPolicies, object()),
        model_provider=cast(ModelProviderPort, object()),
        normalize_messages=normalize,
        declared=pipeline.DeclaredTools(
            guardrails=None,
            guardrail_targets=tuple,
            tools=None,
            mcp_servers=None,
            mcp_server_ids=None,
            max_tool_iterations=None,
            tools_header=None,
        ),
    )


_PROMPT_CHARS = 100


def _config() -> GatewayConfig:
    return GatewayConfig(require_pricing=False, vision_describe_model="openai:gpt-4o-mini")


@pytest.mark.asyncio
async def test_vision_side_call_billed_even_when_topup_rejects_402(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vision cost is already incurred, so a 402 from the reservation
    top-up must not skip its usage-log row or its committed spend; the main
    reservation is still refunded.
    """
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=402)

    with pytest.raises(HTTPException) as exc_info:
        await _resolve(_config())

    assert exc_info.value.status_code == 402
    assert len(recorder.usage_logged) == 1
    logged = recorder.usage_logged[0]
    assert logged["model"] == "gpt-4o-mini"
    assert logged["provider"] == "openai"
    assert logged["usage_override"] is _VISION_USAGE
    assert recorder.reconciled == [0.01]
    assert recorder.refunded == 1


@pytest.mark.asyncio
async def test_vision_side_call_billed_on_successful_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)

    ctx = await _resolve(_config())

    assert ctx.user_id == "user-1"
    assert len(recorder.usage_logged) == 1
    # Its clock rules are read when the request started, not when the row is written.
    assert recorder.usage_logged[0]["request_facts"].at == ctx.price_facts.at is not None
    assert recorder.reconciled == [0.01]
    assert recorder.refunded == 0


@pytest.mark.asyncio
async def test_reservation_uses_the_resolved_provider_for_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)

    await _resolve(_config())

    assert len(recorder.reserve_calls) == 1
    call = recorder.reserve_calls[0]
    scope = call.pop("scope")
    assert call == {
        "model": "gpt-4",
        "pricing_provider": "openai",
        "strategy": "for_update",
        "counts_toward_budget": True,
        # The preamble resolves the caller's organization once and hands it to the
        # reservation, so the free-model shortcut prices at the same rate the
        # request settles at. None here is the stub above saying "no override".
        "organization_id": None,
        # Priced for the gate already, so the free-model check is answered, not looked up.
        "model_is_free": False,
        # The completion path is the one reserve site with the config object to
        # hand, so it is the one that passes the deployment's own reservation TTL
        # rather than letting the ledger fall back to its module default.
        "reservation_ttl_sec": 900,
        # The token hold, built from the same prompt size and output bound the
        # dollar estimate is priced from, so the two describe one request.
        "estimated_tokens": estimate_tokens(
            prompt_chars=_PROMPT_CHARS,
            max_output_tokens=None,
            default_output_tokens=_config().budget_estimate_default_output_tokens,
        ),
        # The output allowance a refusal names, left out here because the stub
        # above prices nothing, so a lower output limit could not shrink the estimate.
        "reserved_output_tokens": None,
    }
    # The scoped ceilings narrow on the same resolved provider the pricing does,
    # and bill to the key that authenticated the request.
    assert scope.provider_instance == "openai"
    assert scope.api_key is not None and scope.api_key.id == "key-1"


def _refusing_after_a_describe() -> Normalizer:
    """A pass that captioned the image and then refused the request for a later block."""

    async def normalize(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
        refusal = ProviderAttachmentRefusedError("the later block cannot be served")
        refusal.vision_usage = _VISION_USAGE
        raise refusal

    return normalize


def _dropping_mid_upload(claimed: asyncio.Event) -> Normalizer:
    """A pass that captioned the image, then is cancelled while an upload is in flight."""

    async def normalize(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
        claimed.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            # What ``normalize_request_messages`` does: the upload had already been
            # paid for, so the usage rides out on the instance and is raised again.
            attach_vision_usage(exc, _VISION_USAGE)
            raise
        raise AssertionError("the pass should have been cancelled")

    return normalize


@pytest.mark.asyncio
async def test_a_refusal_is_returned_and_refunded_when_billing_the_describe_call_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Billing runs before the refund, so its failure must not skip the refund or replace the refusal."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)

    async def failing_log_usage(**kwargs: Any) -> float:
        raise RuntimeError("the usage row could not be written")

    monkeypatch.setattr(pipeline, "log_usage", failing_log_usage)

    with pytest.raises(HTTPException) as exc_info:
        await _resolve(_config(), _refusing_after_a_describe())

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "the later block cannot be served"
    assert recorder.refunded == 1
    assert recorder.reconciled == []


@pytest.mark.asyncio
async def test_a_dropped_request_bills_the_describe_call_before_it_refunds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client that disconnects during the upload cancels the pass, and its describe call stays billed."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    order: list[str] = []

    async def fake_reconcile(db: Any, handle: Any, actual_cost: float) -> None:
        recorder.reconciled.append(actual_cost)
        order.append("billed")

    async def fake_refund(db: Any, handle: Any) -> None:
        recorder.refunded += 1
        order.append("refunded")

    monkeypatch.setattr(pipeline, "reconcile_reservation", fake_reconcile)
    monkeypatch.setattr(pipeline, "refund_reservation", fake_refund)

    claimed = asyncio.Event()
    task = asyncio.create_task(_resolve(_config(), _dropping_mid_upload(claimed)))
    await claimed.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert order == ["billed", "refunded"]
    assert len(recorder.usage_logged) == 1
    assert recorder.usage_logged[0]["usage_override"] is _VISION_USAGE


@pytest.mark.asyncio
async def test_a_failed_describe_row_is_retried_as_a_402_refusal_ends_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed describe row is retried as the request ends, so its spend lands before the refund."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=402)
    calls: list[str] = []

    async def flaky_log_usage(**kwargs: Any) -> float:
        calls.append(kwargs["model"])
        if len(calls) == 1:
            raise RuntimeError("the usage row could not be written")
        recorder.usage_logged.append(kwargs)
        return 0.01

    monkeypatch.setattr(pipeline, "log_usage", flaky_log_usage)

    # A 402 from the top-up then ends the request through the refusal handler.
    with pytest.raises(HTTPException) as exc_info:
        await _resolve(_config())

    assert exc_info.value.status_code == 402
    assert calls == ["gpt-4o-mini", "gpt-4o-mini"]
    assert len(recorder.usage_logged) == 1
    assert recorder.reconciled == [0.01]
    assert recorder.refunded == 1


def _counting_reconcile(
    monkeypatch: pytest.MonkeyPatch, on_first: Callable[[], Awaitable[None]] | None = None
) -> list[float]:
    """Count a describe spend commit, optionally doing something on the first one before it raises."""
    calls: list[float] = []

    async def reconcile(db: Any, handle: Any, actual_cost: float) -> None:
        calls.append(actual_cost)
        if on_first is not None and len(calls) == 1:
            await on_first()
        return None

    monkeypatch.setattr(pipeline, "reconcile_reservation", reconcile)
    return calls


@pytest.mark.asyncio
async def test_a_cancel_during_the_describe_spend_commit_bills_one_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A drop that lands inside the spend commit waits for the bill rather than starting a second one."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    inside = asyncio.Event()
    commits: list[float] = []

    async def slow_commit(db: Any, handle: Any, actual_cost: float) -> None:
        commits.append(actual_cost)
        inside.set()
        # The commit is in flight when the drop lands, as an UPDATE on the wire is.
        await asyncio.sleep(0.05)
        recorder.reconciled.append(actual_cost)

    monkeypatch.setattr(pipeline, "reconcile_reservation", slow_commit)

    task = asyncio.create_task(_resolve(_config()))
    await inside.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(recorder.usage_logged) == 1
    assert commits == [0.01]


@pytest.mark.asyncio
async def test_a_failed_describe_spend_commit_is_retried_without_a_second_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row is already written when the commit fails, so the retry commits the spend alone."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=402)
    calls: list[float] = []

    async def reconcile(db: Any, handle: Any, actual_cost: float) -> None:
        calls.append(actual_cost)
        if len(calls) == 1:
            raise RuntimeError("the spend update could not be committed")
        recorder.reconciled.append(actual_cost)

    monkeypatch.setattr(pipeline, "reconcile_reservation", reconcile)

    with pytest.raises(HTTPException) as exc_info:
        await _resolve(_config())

    assert exc_info.value.status_code == 402
    # One row for the describe call, and the spend it priced committed once by the retry.
    assert len(recorder.usage_logged) == 1
    assert calls == [0.01, 0.01]
    assert recorder.reconciled == [0.01]


@pytest.mark.asyncio
async def test_a_served_request_retries_a_describe_spend_that_failed_to_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request that is served still owes the describe spend its failed commit dropped."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    calls: list[float] = []

    async def reconcile(db: Any, handle: Any, actual_cost: float) -> None:
        calls.append(actual_cost)
        if len(calls) == 1:
            raise RuntimeError("the spend update could not be committed")
        recorder.reconciled.append(actual_cost)

    monkeypatch.setattr(pipeline, "reconcile_reservation", reconcile)

    ctx = await _resolve(_config())

    assert ctx.settled_vision is not None
    await ctx.settled_vision()
    assert len(recorder.usage_logged) == 1
    assert calls == [0.01, 0.01]
    assert recorder.reconciled == [0.01]
    # The retry ends the request's setup, so the hold it was holding is released
    # there too, as the failure handler at setup would have released it.
    assert recorder.refunded == 1


@pytest.mark.asyncio
async def test_a_served_request_whose_retry_keeps_failing_releases_the_hold_and_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A served retry that keeps failing settles the request: the hold is released and nothing is served."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)

    async def always_failing_log_usage(**kwargs: Any) -> float:
        raise RuntimeError("the usage row could not be written")

    monkeypatch.setattr(pipeline, "log_usage", always_failing_log_usage)

    ctx = await _resolve(_config())

    assert ctx.settled_vision is not None
    with pytest.raises(HTTPException) as refused:
        await ctx.settled_vision()
    assert refused.value.status_code == 503
    assert recorder.refunded == 1


@pytest.mark.asyncio
async def test_a_drop_during_the_served_retry_still_releases_the_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """The served retry is shielded, so a client that drops inside it waits for the release it owes."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    releasing = asyncio.Event()
    finished = asyncio.Event()

    async def failing_log_usage(**kwargs: Any) -> float:
        raise RuntimeError("the usage row could not be written")

    async def refund(db: Any, handle: Any) -> None:
        # The release is on the wire when the cancel lands, and must still finish.
        releasing.set()
        await asyncio.sleep(0.05)
        recorder.refunded += 1
        finished.set()

    monkeypatch.setattr(pipeline, "log_usage", failing_log_usage)
    monkeypatch.setattr(pipeline, "refund_reservation", refund)

    ctx = await _resolve(_config())
    settle = ctx.settled_vision
    assert settle is not None

    async def retry() -> None:
        await settle()

    task: asyncio.Task[None] = asyncio.create_task(retry())
    await releasing.wait()
    task.cancel()

    with pytest.raises(HTTPException) as refused:
        await task
    assert refused.value.status_code == 503
    assert finished.is_set()
    assert recorder.refunded == 1


@pytest.mark.asyncio
async def test_a_drop_during_a_failing_bill_is_not_served(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bill's own failure is raised before the cancel it caught, so the drop still ends the request."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    inside = asyncio.Event()

    async def failing_log_usage(**kwargs: Any) -> float:
        inside.set()
        await asyncio.sleep(0.05)
        raise RuntimeError("the usage row could not be written")

    monkeypatch.setattr(pipeline, "log_usage", failing_log_usage)

    task = asyncio.create_task(_resolve(_config()))
    await inside.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert recorder.refunded == 1


@pytest.mark.asyncio
async def test_a_database_error_billing_the_side_calls_is_logged_without_its_row(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The normalization error still propagates, and the log names the database error, never its parameters."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)

    async def failing_log_usage(**kwargs: Any) -> float:
        raise OperationalError("INSERT INTO usage_logs", {"api_key": "sk-leaked"}, Exception("sk-leaked"))

    monkeypatch.setattr(pipeline, "log_usage", failing_log_usage)
    db = SimpleNamespace(rollback=AsyncMock())
    gateway_logger.addHandler(caplog.handler)
    try:
        with pytest.raises(HTTPException) as exc_info:
            await _resolve(_config(), _normalize_then_fail, db=db)
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert exc_info.value.status_code == 404
    # The aborted transaction is rolled back, so the refund that follows can run.
    db.rollback.assert_awaited_once()
    assert recorder.refunded == 1
    (record,) = [r for r in caplog.records if "vision describe calls" in r.getMessage()]
    assert "OperationalError" in record.getMessage()
    assert "sk-leaked" not in caplog.text
    assert record.exc_info is None
