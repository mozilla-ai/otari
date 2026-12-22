"""What the session list says a session failed with, and how often, each failed request counted once."""

import uuid
from collections.abc import AsyncIterator, Collection
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the metadata)
from gateway.api.deps import NoSessionOwners
from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.traces import TracesRepositories
from gateway.services.traces import SpanContent, TraceService
from gateway.types.traces import ModelLabel, SessionErrors, SpanRecord, TraceFilter, TraceScope, TraceWrite

pytestmark = pytest.mark.asyncio

_T0 = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
_WORKSPACE = uuid.uuid4()


def _no_window(provider: str | None, model: str, organization_id: uuid.UUID | None) -> int | None:
    return None


def _no_names(model_ids: Collection[str]) -> dict[str, ModelLabel]:
    return {}


@pytest_asyncio.fixture
async def store() -> AsyncIterator[TraceService]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            uow = UnitOfWork(session)
            yield TraceService(
                uow, TracesRepositories.on(uow), SpanContent.disabled(), NoSessionOwners(), _no_window, _no_names
            )
    finally:
        await engine.dispose()


def _request(request_id: str, *calls: SpanRecord, step_outcome: str = "error") -> tuple[SpanRecord, ...]:
    step = SpanRecord(
        span_id=request_id,
        kind="step",
        origin="gateway",
        name="request",
        outcome=step_outcome,
        error_class="status_402" if step_outcome == "error" else None,
        start_time=_T0,
        end_time=_T0 + timedelta(seconds=1),
        request_id=request_id,
    )
    return (step, *calls)


def _call(span_id: str, request_id: str, **fields: object) -> SpanRecord:
    values: dict[str, object] = {
        "span_id": span_id,
        "kind": "llm",
        "origin": "gateway",
        "name": "chat",
        "outcome": "error",
        "parent_span_id": request_id,
        "start_time": _T0,
        "end_time": _T0 + timedelta(seconds=1),
        "request_id": request_id,
    }
    return SpanRecord(**(values | fields))  # type: ignore[arg-type]


def _session(trace_id: str, *spans: SpanRecord) -> TraceWrite:
    return TraceWrite(
        workspace_id=_WORKSPACE,
        trace_id=trace_id,
        user_id=None,
        api_key_id=None,
        session_source="harness",
        harness="claude-code",
        spans=spans,
    )


async def test_a_session_names_its_failures_by_kind_each_request_counted_once_recovered_ones_last(
    store: TraceService,
) -> None:
    funds = {"error_class": "status_402", "error_code": "insufficient_funds", "error_reason": "wallet_empty"}
    await store.write(
        (
            _session(
                "s1",
                *_request("r1", _call("c1", "r1", **funds)),
                *_request("r2", _call("c2", "r2", **funds)),
                *_request(
                    "r3",
                    _call("c3", "r3", error_class="status_429", recovered=True),
                    _call("c3b", "r3", error_class="status_429", recovered=True),
                    _call("c3c", "r3", outcome="ok"),
                    step_outcome="ok",
                ),
                *_request("r4", _call("c4", "r4", outcome="cancelled", error_class="client_disconnected")),
            ),
        )
    )

    page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0)

    [summary] = page.items
    assert page.errors[(_WORKSPACE, "s1")] == (
        SessionErrors(
            kind="llm",
            error_class="status_402",
            error_code="insufficient_funds",
            error_reason="wallet_empty",
            count=2,
        ),
        SessionErrors(kind="step", error_class="status_402", error_code=None, error_reason=None, count=1),
        SessionErrors(
            kind="llm", error_class="status_429", error_code=None, error_reason=None, count=1, recovered=True
        ),
    )
    # r1 and r2 fail once each; r4's cancelled call leaves its failed step to count.
    assert summary.error_count == 3


async def test_a_session_that_failed_nowhere_names_no_failures(store: TraceService) -> None:
    await store.write((_session("ok", *_request("r1", _call("c1", "r1", outcome="ok"), step_outcome="ok")),))

    page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0)

    assert page.errors == {}


async def test_a_tool_error_follows_a_failure_that_fails_the_session(store: TraceService) -> None:
    tools = tuple(_call(f"t{n}", "r1", kind="tool", name="Bash", error_class="tool_error") for n in range(3))
    await store.write(
        (_session("s1", *_request("r1", *tools, _call("c1", "r1", error_class="status_400", error_code="x"))),)
    )

    page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0)

    assert [(group.kind, group.count) for group in page.errors[(_WORKSPACE, "s1")]] == [("llm", 1), ("tool", 3)]


async def test_partial_pricing_counts_both_fallbacks_but_only_the_known_difference(store: TraceService) -> None:
    route = {"otari.routing.move": "fallback", "otari.routing.first_choice_cost": 0.125}
    priced = _call("c1", "r1", outcome="ok", attributes=route, cost_snapshot=Decimal("0.375"))
    unknown = _call("c2", "r2", outcome="ok", attributes=route)
    await store.write(
        (_session("mixed", *_request("r1", priced, step_outcome="ok"), *_request("r2", unknown, step_outcome="ok")),)
    )

    page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0)

    [summary] = page.items
    assert summary.fallback_count == 2
    assert summary.unpriced_count == 1
    assert summary.routing_extra_cost == Decimal("0.25")


async def test_an_exhausted_retry_is_not_a_recovery(store: TraceService) -> None:
    await store.write(
        (
            _session(
                "failed",
                *_request(
                    "r",
                    _call("one", "r", error_class="status_429", recovered=True),
                    _call("two", "r", error_class="status_503"),
                ),
            ),
        )
    )
    page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0)
    assert [(item.error_class, item.recovered) for item in page.errors[(_WORKSPACE, "failed")]] == [
        ("status_503", False)
    ]


async def test_legacy_readers_see_only_compatible_fields_while_new_readers_restore_them() -> None:
    from gateway.models.traces import TraceSpan
    from gateway.services.traces._service import _span_record, _span_values

    span = _call(
        "c",
        "r",
        outcome="cancelled",
        attributes={
            "otari.routing.policy": "default",
            "otari.routing.first_choice": "p:m",
            "otari.stream.cut_by": "client",
        },
    )
    row = TraceSpan(**_span_values(_session("s", span), span, {}))
    assert row.outcome == "unknown"
    assert row.attributes == {"otari.routing.policy": "default"}
    restored = _span_record(row)
    assert restored.outcome == "cancelled"
    assert restored.attributes == span.attributes


async def test_a_failed_tool_cannot_hide_a_failed_request_step() -> None:
    from gateway.services.traces._service import _growth

    spans = _request("r", _call("c", "r", kind="tool", name="MCP"))
    assert _growth((_WORKSPACE, "s"), list(spans), _T0).failing_errors == 1
    assert _growth((_WORKSPACE, "s"), [spans[1]], _T0).failing_errors == 0


async def test_an_answer_without_gateway_completion_never_proves_recovery(store: TraceService) -> None:
    def attempts(request_id: str) -> tuple[SpanRecord, ...]:
        return (
            _call(f"{request_id}-1", request_id, error_class="status_503", recovered=True),
            _call(f"{request_id}-2", request_id, outcome="ok"),
        )

    await store.write(
        (
            _session("failed", *_request("a", *attempts("a"))),
            _session("missing", *attempts("b")),
        )
    )
    page = await store.search(TraceScope.deployment(), TraceFilter(), limit=10, offset=0)
    assert [(item.kind, item.recovered) for item in page.errors[(_WORKSPACE, "failed")]] == [("step", False)]
    assert not page.errors.get((_WORKSPACE, "missing"))
