"""Unit tests for the vision side-call billing order in ``resolve_request_context``.

The vision describe call happens inside ``normalize_messages``, so by the time
the reservation top-up runs its cost is already incurred. These tests pin the
guarantee documented on ``_bill_vision_side_call``: the side-call is billed
even when the top-up rejects with 402, while the main reservation is still
refunded; a commit the request is dropped during still finishes; and a
describe row the writer refuses is charged once, not twice.
"""

import asyncio
import uuid
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from any_llm import LLMProvider
from any_llm.types.completion import CompletionUsage
from fastapi import HTTPException, Request, Response
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

import gateway.api.routes._pipeline as pipeline
from _unavailable_model_support import reporter_with_null_listener
from gateway.api.routes import chat
from gateway.container import build_container
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.error_codes import BUDGET_EXCEEDED, error_headers
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger as gateway_logger
from gateway.models.pricing import ModelPricing
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.services import pricing_service
from gateway.services.budgets import KeyRefusalHint, ReservationHandle, estimate_tokens
from gateway.services.catalog import ModelLimits
from gateway.services.pricing_service import ResolvedPricing
from gateway.services.routing import CompiledPlan
from gateway.services.tools import WorkspaceCodeExecutionPolicies
from gateway.types.attempt import Attempt
from gateway.types.key_scope import KeyScopeSet
from gateway.types.normalization_target import NormalizationTarget
from gateway.types.session_principal import SessionPrincipal

_VISION_USAGE = CompletionUsage(prompt_tokens=200, completion_tokens=50, total_tokens=250)
# The describe model's rate, chosen so the call's 200 prompt and 50 output tokens cost exactly a cent.
_DESCRIBE_PROMPT_RATE = Decimal("0.00001")
_DESCRIBE_OUTPUT_RATE = Decimal("0.00016")


class _Recorder:
    """Captures the billing and settlement primitives the pipeline invoked."""

    def __init__(self) -> None:
        self.usage_logged: list[dict[str, Any]] = []
        self.reserve_calls: list[dict[str, Any]] = []
        self.increase_calls: list[dict[str, Any]] = []
        self.reconciled: list[float] = []
        # The handle each reconcile was asked to settle, so an empty one tells the side-call from the request.
        self.reconciled_handles: list[Any] = []
        self.refunded = 0

    def install(
        self, monkeypatch: pytest.MonkeyPatch, *, topup_status: int | None, refuse_first_reserve: bool = False
    ) -> None:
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
                metadata_=None,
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
            if refuse_first_reserve and len(self.reserve_calls) == 1:
                raise HTTPException(status_code=403, detail="budget exceeded", headers=error_headers(BUDGET_EXCEEDED))
            return ReservationHandle(
                user_id="user-1", estimate=Decimal(0), reserved=True, strategy="for_update", scope_ceilings=()
            )

        async def fake_increase(*args: Any, **kwargs: Any) -> None:
            self.increase_calls.append(kwargs)
            if topup_status is not None:
                raise HTTPException(status_code=topup_status, detail="budget exceeded")

        async def fake_log_usage(**kwargs: Any) -> float:
            self.usage_logged.append(kwargs)
            return 0.01

        async def fake_reconcile(db: Any, handle: Any, actual_cost: float, *, actual_tokens: int = 0) -> None:
            self.reconciled.append(actual_cost)
            self.reconciled_handles.append(handle)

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


async def _normalize_then_fail(target: NormalizationTarget) -> tuple[int, CompletionUsage | None]:
    """Captions an image, then fails on a later attachment, as a file the caller cannot read does."""
    target.vision_spend.add(_VISION_USAGE)
    raise HTTPException(status_code=404, detail="file not found")


class _UsageRowWriter:
    """A usage-log writer that keeps every row it writes and refuses the ones whose model names a miss."""

    def __init__(self, *, refused_models: set[str] | None = None) -> None:
        self.refused_models = refused_models or set()
        self.rows: list[Any] = []

    async def put(self, log: Any) -> bool:
        self.rows.append(log)
        return log.model not in self.refused_models

    async def after_commit(self, logs: list[Any]) -> None:
        pass

    def model_calls(self, model: str) -> list[Any]:
        return [row for row in self.rows if row.model == model]


async def _resolve(
    config: GatewayConfig,
    normalize: Any = _normalize_with_vision,
    db: Any = None,
    log_writer: Any = None,
    session_principal: SessionPrincipal | None = None,
    uow: Any = None,
    code_execution_policies: Any = None,
    tools: list[dict[str, Any]] | None = None,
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
        uow=cast(UnitOfWork, AsyncMock() if uow is None else uow),
        config=config,
        log_writer=cast(Any, object() if log_writer is None else log_writer),
        model="openai:gpt-4",
        user_id_from_request=None,
        estimate_prompt_chars=_PROMPT_CHARS,
        estimate_max_output_tokens=None,
        master_key_user_required_detail="user required",
        user_forbidden_detail="forbidden",
        code_execution_policies=cast(
            WorkspaceCodeExecutionPolicies, object() if code_execution_policies is None else code_execution_policies
        ),
        model_provider=cast(ModelProviderPort, object()),
        normalize_messages=normalize,
        session_principal=session_principal,
        declared=pipeline.DeclaredTools(
            guardrails=None,
            guardrail_targets=tuple,
            tools=tools,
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
async def test_a_sessions_describe_call_is_billed_in_the_sessions_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    workspace_id = uuid.uuid4()
    principal = SessionPrincipal(user_id="user-1", workspace_id=workspace_id, allowed_models=None)

    await _resolve(_config(), session_principal=principal)

    (logged,) = recorder.usage_logged
    assert logged["api_key_id"] is None
    assert logged.get("workspace_id") == workspace_id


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
        # Neither a CLI key nor a deployment that knows its dashboard address.
        "key_refusal_hint": KeyRefusalHint(cli_key=False, dashboard_url=None),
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


@pytest.mark.asyncio
async def test_a_replacement_head_is_held_at_its_own_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Automatic routing replaces a refused head, and the replacement's token hold is its own.

    The dollar estimate is repriced for the candidate, and the token count is what a token ceiling is gated
    on: keeping the refused head's count gates the replacement against a size it never had, and a model the
    catalog gives a smaller output is charged for output it cannot write.
    """
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None, refuse_first_reserve=True)
    limits = {"gpt-4": 4_096, "gpt-5": 64}

    def fake_limits(_config: Any, _catalog: Any, model_key: str, _organization_id: Any = None, **_kwargs: Any) -> Any:
        _provider, _, model_id = model_key.partition(":")
        return ModelLimits(context_window=None, max_output_tokens=limits.get(model_id))

    plan = CompiledPlan(
        policy_name="catalog",
        attempts=[
            Attempt(position=1, instance="openai", provider=LLMProvider.OPENAI, model="gpt-4"),
            Attempt(position=2, instance="openai", provider=LLMProvider.OPENAI, model="gpt-5"),
        ],
        automatic=cast(Any, SimpleNamespace(forget=lambda _head: None)),
    )
    monkeypatch.setattr(pipeline, "ModelLimits", SimpleNamespace(of=fake_limits))
    monkeypatch.setattr(pipeline, "AutomaticRouter", SimpleNamespace(accepts=lambda *_args: False))
    monkeypatch.setattr(pipeline, "_compile_request_plan", AsyncMock(return_value=plan))

    ctx = await _resolve(_config())

    assert [call["model"] for call in recorder.reserve_calls] == ["gpt-4", "gpt-5"]
    # The second hundred-character prompt, twenty-five tokens, plus the replacement's own sixty-four.
    assert recorder.reserve_calls[1]["estimated_tokens"] == 25 + 64
    assert ctx.reservation is not None


@pytest.mark.asyncio
async def test_vision_side_calls_are_billed_when_normalization_fails_after_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A describe call that ran is owed even when the attachment after it refuses the request."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)

    with pytest.raises(HTTPException) as exc_info:
        await _resolve(_config(), _normalize_then_fail)

    assert exc_info.value.status_code == 404
    assert len(recorder.usage_logged) == 1
    assert recorder.usage_logged[0]["usage_override"] == _VISION_USAGE
    assert recorder.reconciled == [0.01]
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


@pytest.mark.asyncio
async def test_a_request_dropped_while_its_describe_call_is_billed_still_owes_that_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client's connection goes while the failing describe call is being committed.

    The describe row is out, so the call is owed. The drop cancels the request, and the commit is
    shielded from it: it runs to its end, so the row and its spend agree, and the drop then unwinds.
    """
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    started = asyncio.Event()
    finish = asyncio.Event()
    committed: list[float] = []

    async def slow_reconcile(db: Any, handle: Any, actual_cost: float, *, actual_tokens: int = 0) -> None:
        if not handle.reserved:
            # The describe side-call's own handle: the commit the drop lands in, slow but not cancelled.
            started.set()
            await finish.wait()
            committed.append(actual_cost)
            return
        recorder.refunded += 1

    monkeypatch.setattr(pipeline, "reconcile_reservation", slow_reconcile)
    dropping = asyncio.ensure_future(_resolve(_config(), _normalize_then_fail))
    await started.wait()
    dropping.cancel()
    finish.set()

    with pytest.raises(asyncio.CancelledError):
        await dropping

    # The row is out and the call is owed, so its spend landed before the drop unwound.
    assert recorder.usage_logged[0]["usage_override"] == _VISION_USAGE
    assert committed == [0.01]


@pytest.mark.asyncio
async def test_a_request_dropped_while_its_successful_describe_call_is_billed_still_owes_that_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same drop on a normalization that succeeds: the describe commit still runs to its end."""
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    started = asyncio.Event()
    finish = asyncio.Event()
    committed: list[float] = []

    async def slow_reconcile(db: Any, handle: Any, actual_cost: float, *, actual_tokens: int = 0) -> None:
        if not handle.reserved:
            started.set()
            await finish.wait()
            committed.append(actual_cost)
            return
        recorder.refunded += 1

    monkeypatch.setattr(pipeline, "reconcile_reservation", slow_reconcile)
    dropping = asyncio.ensure_future(_resolve(_config()))
    await started.wait()
    dropping.cancel()
    finish.set()

    with pytest.raises(asyncio.CancelledError):
        await dropping

    assert recorder.usage_logged[0]["usage_override"] == _VISION_USAGE
    assert committed == [0.01]


@pytest.mark.asyncio
async def test_a_served_request_charges_its_describe_calls_once_when_their_row_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A describe row the writer refuses is still charged, once, by the side-call's own reconcile.

    A writer that cannot write a row answers ``False`` and raises nothing, so the row is lost. The side-call
    settles its cost at once, from the price it computed rather than the row, so the request's later release
    must not charge it a second time.
    """
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    writer = _UsageRowWriter(refused_models={"gpt-4o-mini"})

    async def describe_rate(db: Any, provider: str | None, model: str, **_kwargs: Any) -> ResolvedPricing | None:
        # The request's own model prices at nothing here; only the describe call has a rate to settle at.
        if (provider, model) != ("openai", "gpt-4o-mini"):
            return None
        return ResolvedPricing(
            ModelPricing(
                model_key="openai:gpt-4o-mini",
                input_price_per_million=_DESCRIBE_PROMPT_RATE * 1_000_000,
                output_price_per_million=_DESCRIBE_OUTPUT_RATE * 1_000_000,
            ),
            "deployment",
        )

    async def key_workspace(_db: Any, _api_key_id: str | None) -> uuid.UUID:
        return uuid.uuid4()

    # The real usage path, billed through the writer: a refused put loses the row, so the cost it computed is all
    # the caller has to charge, and this pins that it returns one.
    monkeypatch.setattr(pipeline, "log_usage", pipeline._cost_only(pipeline.record_usage))
    monkeypatch.setattr(pipeline, "resolve_model_pricing", describe_rate)
    monkeypatch.setattr(pipeline, "workspace_for_key_id", key_workspace)
    ctx = await _resolve(_config(), log_writer=writer)

    # The writer ran a write for the describe row and refused it, and the side-call charged the cost it computed.
    assert len(writer.model_calls("gpt-4o-mini")) == 1
    assert writer.model_calls("gpt-4o-mini")[0].cost == Decimal("0.0100")
    (side_call,) = recorder.reconciled_handles
    assert side_call.reserved is False
    assert recorder.reconciled == [Decimal("0.0100")]
    # Served, so its release refunds the main hold it never spent, and charges the describe cost no second time.
    await pipeline.release_reservation(ctx)
    assert recorder.refunded == 1
    assert recorder.reconciled == [Decimal("0.0100")]


@pytest.mark.parametrize(
    "failure",
    [asyncio.CancelledError(), OperationalError("SELECT", {}, Exception("down"))],
    ids=["cancelled", "database"],
)
@pytest.mark.asyncio
async def test_an_interrupted_code_execution_policy_read_gives_the_hold_back(
    monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")
    uow = AsyncMock()
    policies = SimpleNamespace(for_request=AsyncMock(side_effect=failure))

    with pytest.raises(type(failure)):
        await _resolve(_config(), uow=uow, code_execution_policies=policies, tools=[{"type": "otari_code_execution"}])

    uow.abandon.assert_awaited_once()
    assert recorder.refunded == 1


@pytest.mark.parametrize(
    ("failure", "raised"),
    [
        (asyncio.CancelledError(), asyncio.CancelledError),
        (OperationalError("UPDATE", {}, Exception("down")), HTTPException),
    ],
    ids=["cancelled", "database"],
)
@pytest.mark.asyncio
async def test_an_interrupted_attachment_top_up_gives_the_hold_back_on_a_usable_session(
    monkeypatch: pytest.MonkeyPatch, failure: BaseException, raised: type[BaseException]
) -> None:
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)
    monkeypatch.setattr(pipeline, "increase_reservation", AsyncMock(side_effect=failure))
    uow = AsyncMock()

    with pytest.raises(raised):
        await _resolve(_config(), uow=uow)

    uow.abandon.assert_awaited_once()
    assert recorder.refunded == 1


@pytest.mark.parametrize("price", [Decimal(5), Decimal(0)], ids=["charged-by-the-organization", "free"])
@pytest.mark.asyncio
async def test_the_attachment_top_up_judges_free_by_the_rate_the_request_pays(
    monkeypatch: pytest.MonkeyPatch, price: Decimal
) -> None:
    recorder = _Recorder()
    recorder.install(monkeypatch, topup_status=None)

    async def organization_rate(*_args: Any, **_kwargs: Any) -> ResolvedPricing:
        return ResolvedPricing(
            ModelPricing(model_key="openai:gpt-4", input_price_per_million=price, output_price_per_million=price),
            "organization",
        )

    monkeypatch.setattr(pricing_service, "resolve_model_pricing", organization_rate)

    await _resolve(_config())

    (topup,) = recorder.increase_calls
    assert topup["model_is_free"] is (price == 0)
