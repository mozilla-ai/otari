"""Code a model's provider ran in its own container is billed per container session, as an estimate."""

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from any_llm.types.messages import MessageResponse, MessageStreamEvent
from openai.types.responses import Response
from pydantic import TypeAdapter

from gateway.api.routes._pipeline import ToolContext
from gateway.api.routes.messages import _messages_stream_usage, _MessagesAdapter
from gateway.api.routes.responses import _ResponsesAdapter
from gateway.core.config import GatewayConfig
from gateway.core.usage import GatewayUsage, provider_code_executions_of
from gateway.services.pricing import ToolRate, charge_tool_calls, tool_rate_lookup
from gateway.services.tool_usage import ToolUsageTally
from gateway.services.tools import CODE_INTERPRETER_CALL_ID_PREFIX, anthropic_code_execution_is_free
from gateway.streaming import merge_stream_usage, summed_stream_usage

# Recorded live on 2026-12-16 against Anthropic's Messages API and OpenAI's Responses API, ids scrubbed.
_FIXTURES = Path(__file__).parents[1] / "fixtures" / "native_tools"


def _fixture(path: str) -> Any:
    return json.loads((_FIXTURES / path).read_text())


def test_the_tally_counts_provider_code_sessions_under_their_own_label() -> None:
    tally = ToolUsageTally()
    tally.record_result("code_execution", "stdout")
    tally.record_provider_code_executions("anthropic", 2, deployment_paid=False)
    tally.record_provider_code_executions("anthropic", 0, deployment_paid=False)

    assert tally.meters() == {"code_execution": {"billed": 3, "errors": 0}}
    [own, provider] = sorted(tally.label_calls(), key=lambda entry: entry.label or "")
    assert (own.label, own.calls) == (None, 1)
    assert (provider.label, provider.rate_keys, provider.calls, provider.unreported_calls) == (
        "anthropic:code_execution",
        ("anthropic:code_execution",),
        2,
        2,
    )
    assert provider.deployment_paid is False
    lookup = tool_rate_lookup(provider)
    assert lookup is not None
    assert lookup.rate_keys == ("anthropic:code_execution",)


def test_a_provider_code_line_is_an_estimate_per_session_and_part_of_the_model_call() -> None:
    tally = ToolUsageTally()
    tally.record_result("code_execution", "stdout", deployment_paid=True)
    tally.record_provider_code_executions("anthropic", 2, deployment_paid=True)
    calls = tally.label_calls()
    rates = {
        lookup: ToolRate(lookup.rate_keys[0], Decimal("0.01"), "deployment")
        for entry in calls
        if (lookup := tool_rate_lookup(entry)) is not None
    }

    charges = charge_tool_calls(calls, rates)

    provider = next(line for line in charges.lines if line["label"] == "anthropic:code_execution")
    assert (provider["meter"], provider["units"], provider["cost"]) == ("code_execution_calls", 2, 0.02)
    assert provider["per"] == "session"
    assert provider["estimate"] is True
    own = next(line for line in charges.lines if line["label"] == "otari:code_execution")
    assert "per" not in own
    assert "estimate" not in own
    assert charges.deployment_paid_tools == {"otari:code_execution": (1, Decimal("0.01"))}


def test_a_messages_response_that_ran_code_carries_one_container_session() -> None:
    """Anthropic reports no code execution count in usage, but names the container the code ran in."""
    result = MessageResponse.model_validate(_fixture("anthropic/code_execution_billed_response.json"))

    usage = _MessagesAdapter().extract_usage(result)

    assert usage is not None
    assert provider_code_executions_of(usage) == 1


def test_a_messages_response_that_ran_no_code_carries_no_session() -> None:
    result = MessageResponse.model_validate(_fixture("anthropic/code_execution_unused_response.json"))

    usage = _MessagesAdapter().extract_usage(result)

    assert usage is not None
    assert provider_code_executions_of(usage) == 0


def test_the_gateways_own_sandbox_named_as_the_container_is_not_a_provider_session() -> None:
    """A gateway tool loop reports the sandbox Otari ran the code in under the same ``container`` field."""
    result = MessageResponse.model_validate(
        {
            **_fixture("anthropic/code_execution_billed_response.json"),
            "container": {"id": "otari_cntr_0123", "expires_at": "2026-12-16T14:00:00Z"},
        }
    )

    usage = _MessagesAdapter().extract_usage(result)

    assert usage is not None
    assert provider_code_executions_of(usage) == 0


def test_a_messages_stream_reads_the_session_off_its_final_delta() -> None:
    recorded = _fixture("anthropic/code_execution_billed_events.json")
    events = TypeAdapter(list[MessageStreamEvent]).validate_python(
        [event for event in recorded if event["type"].startswith("message_")]
    )

    merged: Any = GatewayUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    for event in events:
        if (reported := _messages_stream_usage(event)) is not None:
            merged = merge_stream_usage(merged, reported)

    assert provider_code_executions_of(merged) == 1


def test_two_rounds_billed_separately_add_their_sessions() -> None:
    one = GatewayUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2, provider_code_executions=1)

    assert provider_code_executions_of(summed_stream_usage(one, one)) == 2


def _code_call(item_id: str, container_id: str) -> dict[str, Any]:
    return {"type": "code_interpreter_call", "id": item_id, "container_id": container_id, "status": "completed"}


def test_a_responses_response_carries_one_session_per_container_openai_ran_code_in() -> None:
    """OpenAI reports nothing about code_interpreter in usage, so its calls' containers are counted."""
    recorded = Response.model_validate(_fixture("openai/code_interpreter_billed_response.json"))
    result = SimpleNamespace(
        usage=recorded.usage,
        output=[
            *recorded.output,
            _code_call("ci_2", "cntr_fixture"),
            _code_call("ci_3", "cntr_other"),
            _code_call(f"{CODE_INTERPRETER_CALL_ID_PREFIX}abc", "cntr_gateway"),
        ],
    )

    usage = _ResponsesAdapter().extract_usage(result)  # type: ignore[arg-type]

    assert usage is not None
    assert provider_code_executions_of(usage) == 2


def test_a_responses_stream_reads_the_sessions_off_its_terminal_response() -> None:
    recorded = Response.model_validate(_fixture("openai/code_interpreter_billed_response.json"))
    completed = SimpleNamespace(type="response.completed", response=recorded)

    usage = _ResponsesAdapter().extract_stream_usage(completed)  # type: ignore[arg-type]

    assert usage is not None
    assert provider_code_executions_of(usage) == 1


@pytest.mark.parametrize(
    ("tools", "free"),
    [
        ([{"type": "code_execution_20260120"}, {"type": "web_fetch_20260209", "name": "web_fetch"}], True),
        ([{"type": "web_search_20260301", "name": "web_search"}], True),
        ([{"type": "web_fetch_20250910", "name": "web_fetch"}], False),
        ([{"type": "web_search_20250305", "name": "web_search"}], False),
        ([{"type": "function", "function": {"name": "web_fetch_20260209"}}], False),
        (None, False),
    ],
)
def test_anthropic_charges_no_code_execution_beside_its_newer_web_tools(
    tools: list[dict[str, Any]] | None, free: bool
) -> None:
    assert anthropic_code_execution_is_free(tools) is free


@pytest.mark.parametrize(
    ("forwarded", "free"),
    [([{"type": "web_fetch_20260209", "name": "web_fetch"}], True), ([{"type": "web_fetch_20250910"}], False)],
)
def test_the_request_marks_its_tally_by_the_web_tools_it_forwards(forwarded: list[dict[str, Any]], free: bool) -> None:
    tool_ctx = ToolContext(
        config=GatewayConfig(),
        mcp_server_configs=None,
        use_sandbox=False,
        sandbox_tool_entry=None,
        code_execution_port=None,
        remaining_user_tools=[{"type": "code_execution_20260120", "name": "code_execution"}, *forwarded],
        max_tool_iterations=10,
        tools_header=None,
    )

    assert tool_ctx.tally.provider_code_execution_free is free


def test_provider_stream_code_containers_counts_only_completed_provider_items() -> None:
    from gateway.services.tools import CODE_INTERPRETER_CALL_ID_PREFIX, provider_stream_code_containers

    def event(kind: str, **item: Any) -> Any:
        return SimpleNamespace(type=kind, item={"type": "code_interpreter_call", **item})

    completed = event("response.output_item.done", id="ci_1", status="completed", container_id="cntr_abc")
    no_status = event("response.output_item.done", id="ci_5", container_id="cntr_nostatus")
    in_progress = event("response.output_item.done", id="ci_2", status="in_progress", container_id="cntr_running")
    failed = event("response.output_item.done", id="ci_3", status="failed", container_id="cntr_failed")
    own_sandbox = event(
        "response.output_item.done",
        id=CODE_INTERPRETER_CALL_ID_PREFIX + "1",
        status="completed",
        container_id="cntr_own",
    )
    added = event("response.output_item.added", id="ci_4", status="completed", container_id="cntr_added")
    other_item = SimpleNamespace(
        type="response.output_item.done", item={"type": "message", "id": "msg_1", "container_id": "cntr_msg"}
    )

    assert provider_stream_code_containers(completed) == {"cntr_abc"}
    assert provider_stream_code_containers(no_status) == {"cntr_nostatus"}
    assert provider_stream_code_containers(in_progress) == set()
    assert provider_stream_code_containers(failed) == set()
    assert provider_stream_code_containers(own_sandbox) == set()
    assert provider_stream_code_containers(added) == set()
    assert provider_stream_code_containers(other_item) == set()


def test_folded_code_containers_survives_copy_without_reaching_the_client() -> None:
    from openai.types.responses import ResponseUsage

    from gateway.core.usage import fold_code_sessions, folded_code_containers, folded_code_sessions

    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 15,
        }
    )
    assert folded_code_containers(usage) == frozenset()
    fold_code_sessions(usage, {"cntr_1", "cntr_2"})

    assert folded_code_sessions(usage) == 2
    assert folded_code_containers(usage) == frozenset({"cntr_1", "cntr_2"})
    assert folded_code_containers(usage.model_copy()) == frozenset({"cntr_1", "cntr_2"})
    assert "_otari_code_containers" not in usage.model_dump()


def test_folded_completed_code_containers_stay_apart_from_the_folded_count() -> None:
    import copy

    from openai.types.responses import ResponseUsage

    from gateway.core.usage import (
        fold_code_sessions,
        folded_code_containers,
        folded_code_sessions,
        folded_completed_code_containers,
    )

    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 15,
        }
    )
    assert folded_completed_code_containers(usage) == frozenset()
    fold_code_sessions(usage, {"cntr_failed", "cntr_done"})
    assert folded_completed_code_containers(usage) == frozenset()

    fold_code_sessions(usage, {"cntr_failed", "cntr_done"}, completed={"cntr_done"})
    assert folded_code_sessions(usage) == 2
    assert folded_code_containers(usage) == frozenset({"cntr_failed", "cntr_done"})
    assert folded_completed_code_containers(usage) == frozenset({"cntr_done"})
    assert folded_completed_code_containers(usage.model_copy()) == frozenset({"cntr_done"})
    assert folded_completed_code_containers(copy.deepcopy(usage)) == frozenset({"cntr_done"})
    assert "_otari_completed_code_containers" not in usage.model_dump()


def test_provider_stream_code_containers_ignores_failed_items_on_attached_response() -> None:
    from gateway.services.tools import provider_stream_code_containers

    failed_event = SimpleNamespace(
        type="response.failed",
        response=SimpleNamespace(
            output=[
                {
                    "type": "code_interpreter_call",
                    "id": "ci_failed",
                    "status": "failed",
                    "container_id": "cntr_failed",
                },
                {
                    "type": "code_interpreter_call",
                    "id": "ci_running",
                    "status": "in_progress",
                    "container_id": "cntr_running",
                },
            ],
            usage=None,
        ),
    )
    mixed_event = SimpleNamespace(
        type="response.incomplete",
        response=SimpleNamespace(
            output=[
                {
                    "type": "code_interpreter_call",
                    "id": "ci_failed",
                    "status": "failed",
                    "container_id": "cntr_failed",
                },
                {
                    "type": "code_interpreter_call",
                    "id": "ci_done",
                    "status": "completed",
                    "container_id": "cntr_done",
                },
            ],
            usage=None,
        ),
    )

    assert provider_stream_code_containers(failed_event) == set()
    assert provider_stream_code_containers(mixed_event) == {"cntr_done"}
