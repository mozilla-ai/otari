"""Unit tests for the credential-agnostic attempt walker (issue #463).

The walk advances through every provider failure before lock-in, but stops for
gateway-side refusals and a tool loop that has already produced an assistant
response. The tests pin that boundary, ordering, and exhausted-plan status.
"""

import asyncio
import errno
import logging
import os
import ssl
import uuid
from typing import Any, Literal, cast

import httpx
import httpx2
import pytest
from any_llm import LLMProvider
from any_llm.exceptions import ContextLengthExceededError, UnsupportedParameterError
from fastapi import HTTPException
from openai import APIError as OpenAIAPIError

from _unavailable_model_support import reporter_with_null_listener
from gateway.api.routes._attempts import (
    ALL_ATTEMPTS_FAILED_DETAIL,
    ALL_ATTEMPTS_TIMED_OUT_DETAIL,
    EMPTY_PLAN_DETAIL,
    LOCKED_IN_DETAIL,
    CandidateCannotServe,
    all_attempts_rejected_detail,
    classify_local_attempt_error,
    failure_cause,
    no_attempt_served_detail,
    prompt_too_long_for_every_attempt_detail,
    request_too_large_for_every_attempt_detail,
    structured_output_failed_for_every_attempt_detail,
    walk_attempts,
)
from gateway.core.error_codes import (
    ALL_CANDIDATES_REJECTED,
    CONTEXT_LENGTH_EXCEEDED,
    REQUEST_TOO_LARGE,
    STRUCTURED_OUTPUT_FAILED,
    UPSTREAM_RATE_LIMITED,
    error_code_of,
)
from gateway.log_config import logger as gateway_logger
from gateway.services.mcp_loop import MaxToolIterationsExceeded
from gateway.services.sandbox_backend import SandboxNotReachableError, SandboxUnavailableError
from gateway.services.web_retrieval_network import PinnedTransportError
from gateway.types.attempt import Attempt


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://upstream")
    return httpx.HTTPStatusError(str(status), request=request, response=httpx.Response(status, request=request))


def _openai_stream_error(message: str = "provider reported an error") -> OpenAIAPIError:
    """The shape the OpenAI SDK raises for an error event on a stream that opened with a 200: no status."""
    return OpenAIAPIError(message, httpx2.Request("POST", "http://upstream"), body=None)


def _attempt(position: int, model: str, *, instance: str = "openai", **overrides: Any) -> Attempt:
    defaults: dict[str, Any] = {
        "position": position,
        "instance": instance,
        "provider": LLMProvider.OPENAI,
        "model": model,
        "kwargs": {"api_key": "sk-test"},
    }
    defaults.update(overrides)
    return Attempt(**defaults)


async def _walk(attempts: list[Attempt], behaviors: list[Any], **overrides: Any) -> tuple[Attempt, Any]:
    """Walk ``attempts`` where ``behaviors[i]`` is raised (if an exception) or
    returned for attempt ``i``.
    """
    calls: list[dict[str, Any]] = []

    async def run_attempt(attempt: Attempt, call_kwargs: dict[str, Any], mark_locked_in: Any) -> Any:
        calls.append(call_kwargs)
        behavior = behaviors[attempt.position - 1]
        if overrides.get("lock_in"):
            mark_locked_in()
        if isinstance(behavior, BaseException):
            raise behavior
        return behavior

    chosen, result = await walk_attempts(
        attempts=attempts,
        base_request_fields={"messages": [{"role": "user", "content": "hi"}]},
        run_attempt=run_attempt,
        max_tool_iterations=10,
        policy_name=overrides.get("policy_name", "fast"),
        on_terminal=overrides.get("on_terminal"),
    )
    return chosen, result


# ---------------------------------------------------------------------------
# Call-kwargs construction
# ---------------------------------------------------------------------------


def test_call_kwargs_applies_the_attempts_selector_last() -> None:
    attempt = _attempt(1, "gpt-5-mini", kwargs={"api_key": "sk-real", "api_base": "http://x"})
    merged = attempt.call_kwargs({"messages": [], "model": "whatever-the-caller-said"})

    assert merged["model"] == "openai:gpt-5-mini"
    assert merged["api_key"] == "sk-real"
    assert merged["api_base"] == "http://x"


def test_caller_supplied_credentials_never_reach_the_merge() -> None:
    """``call_kwargs`` lets request fields override credentials by key. That is only safe because a caller cannot get an
    ``api_key`` or ``api_base`` into those fields: the request schema derives
    from any-llm's ``CompletionParams``, which has neither, and pydantic drops
    unknown fields. This pins the assumption the merge order relies on.
    """
    from gateway.api.routes.chat import ChatCompletionRequest

    request = ChatCompletionRequest.model_validate(
        {
            "model": "fast",
            "messages": [{"role": "user", "content": "hi"}],
            "api_key": "sk-attacker",
            "api_base": "http://attacker.example",
        }
    )
    dumped = request.model_dump(exclude_unset=True)

    assert "api_key" not in dumped
    assert "api_base" not in dumped


def test_dispatch_model_uses_the_implementation_not_the_instance() -> None:
    attempt = _attempt(1, "gpt-5-mini", instance="prod-openai")
    assert attempt.dispatch_model == "openai:gpt-5-mini"
    assert attempt.instance == "prod-openai"


# ---------------------------------------------------------------------------
# Walking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_attempt_success() -> None:
    chosen, result = await _walk([_attempt(1, "gpt-5-mini")], ["ok"])
    assert chosen.position == 1
    assert result == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [402, 503])
async def test_advances_past_a_retryable_failure(status: int) -> None:
    chosen, result = await _walk(
        [_attempt(1, "gpt-5-mini"), _attempt(2, "claude-haiku-4-5", instance="anthropic")],
        [_http_error(status), "ok"],
    )
    assert chosen.position == 2
    assert chosen.model == "claude-haiku-4-5"
    assert result == "ok"


@pytest.mark.asyncio
async def test_advances_past_a_provider_rejection() -> None:
    second_ran = False

    async def run_attempt(attempt: Attempt, call_kwargs: dict[str, Any], mark_locked_in: Any) -> Any:
        nonlocal second_ran
        if attempt.position == 1:
            raise _http_error(400)
        second_ran = True
        return "ok"

    chosen, result = await walk_attempts(
        attempts=[_attempt(1, "a"), _attempt(2, "b")],
        base_request_fields={},
        run_attempt=run_attempt,
        max_tool_iterations=10,
    )

    assert second_ran is True
    assert chosen.position == 2
    assert result == "ok"


@pytest.mark.asyncio
async def test_advances_past_an_unclassified_provider_failure() -> None:
    chosen, result = await _walk(
        [_attempt(1, "gpt-5-mini"), _attempt(2, "claude-haiku-4-5", instance="anthropic")],
        [RuntimeError("provider SDK lost its error metadata"), "ok"],
    )

    assert chosen.position == 2
    assert result == "ok"


@pytest.mark.asyncio
async def test_locked_in_failure_does_not_advance() -> None:
    """Once the upstream produced its first assistant message, the tool-loop
    state cannot be replayed on another provider.
    """
    with pytest.raises(HTTPException):
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")],
            [_http_error(503), "ok"],
            lock_in=True,
        )


@pytest.mark.asyncio
async def test_a_locked_in_failure_says_why_the_backups_were_not_tried() -> None:
    """The status and code stay the provider's, so a client retrying on them is unaffected (#3198)."""
    with pytest.raises(HTTPException) as unrouted:
        await _walk([_attempt(1, "a")], [_http_error(429)])
    with pytest.raises(HTTPException) as locked_in:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [_http_error(429), "ok"], lock_in=True)

    assert locked_in.value.status_code == 429
    assert error_code_of(locked_in.value.headers) == UPSTREAM_RATE_LIMITED
    assert locked_in.value.detail == f"{unrouted.value.detail} {LOCKED_IN_DETAIL}"


@pytest.mark.asyncio
async def test_a_locked_in_failure_on_the_last_candidate_answers_as_the_provider_did() -> None:
    """No backup was left to try, so there is nothing to explain."""
    with pytest.raises(HTTPException) as unrouted:
        await _walk([_attempt(1, "a")], [_http_error(429)])
    with pytest.raises(HTTPException) as locked_in:
        await _walk([_attempt(1, "a")], [_http_error(429)], lock_in=True)

    assert locked_in.value.detail == unrouted.value.detail


@pytest.mark.asyncio
async def test_tool_iteration_cap_is_a_gateway_error_not_a_provider_one() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [MaxToolIterationsExceeded("cap hit"), "ok"])
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_backend_unreachable_propagates_raw() -> None:
    """The same sandbox serves every attempt, so failing over cannot help, and
    the caller needs the distinct type to map it to a backend-specific 502.
    """
    with pytest.raises(SandboxNotReachableError):
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [SandboxNotReachableError("down"), "ok"])


@pytest.mark.asyncio
async def test_http_exception_from_an_attempt_is_passed_through() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [HTTPException(status_code=402, detail="no pricing"), "ok"])
    assert exc_info.value.status_code == 402
    assert exc_info.value.detail == "no pricing"


@pytest.mark.asyncio
async def test_a_gateway_side_refusal_reports_the_candidate_it_happened_on() -> None:
    """A refused reservation top-up raises an ``HTTPException`` from the middle of the plan.
    The caller writes the failure's usage row from ``on_terminal``, so without it
    the row would name the last candidate, which was never called.
    """
    stopped: list[Attempt] = []
    with pytest.raises(HTTPException):
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b"), _attempt(3, "c")],
            [_http_error(503), HTTPException(status_code=402, detail="budget"), "ok"],
            on_terminal=stopped.append,
        )
    assert [attempt.position for attempt in stopped] == [2]


@pytest.mark.asyncio
async def test_the_tool_iteration_cap_reports_the_candidate_it_happened_on() -> None:
    stopped: list[Attempt] = []
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b"), _attempt(3, "c")],
            [_http_error(503), MaxToolIterationsExceeded("cap hit"), "ok"],
            on_terminal=stopped.append,
        )
    assert exc_info.value.status_code == 422
    assert [attempt.position for attempt in stopped] == [2]


@pytest.mark.asyncio
async def test_a_cancelled_request_unwinds_instead_of_becoming_a_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disconnected caller is not a provider failure.

    ``CancelledError`` derives from ``BaseException``, so the broad catch that
    lets a non-``Exception`` provider client fall through to the next candidate
    would otherwise classify a cancellation as ``unknown``, count an abandoned
    attempt against a provider that answered fine, and convert it into a 502 that
    suppresses the cancellation.
    """
    abandoned: list[tuple[str, str, str, int]] = []
    monkeypatch.setattr(
        "gateway.api.routes._attempts.record_abandoned_attempt",
        lambda instance, model, reason, position: abandoned.append((instance, model, reason, position)),
    )

    with pytest.raises(asyncio.CancelledError):
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")],
            [asyncio.CancelledError(), "ok"],
        )
    assert abandoned == []


# ---------------------------------------------------------------------------
# Exhaustion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_attempt_exhaustion_is_a_generic_502() -> None:
    """Heterogeneous failures must not attribute one provider's status to the plan."""
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [_http_error(503), _http_error(429)])
    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == ALL_ATTEMPTS_FAILED_DETAIL


class _Rejection(Exception):
    """A provider rejection that carries its status and its own message."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@pytest.mark.asyncio
async def test_exhaustion_where_every_candidate_rejected_the_request_is_a_400_in_the_gateways_words() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")],
            [_Rejection(400, "first rejection"), _Rejection(400, "max_tokens is too large")],
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == all_attempts_rejected_detail(2)
    assert error_code_of(exc_info.value.headers) == ALL_CANDIDATES_REJECTED


@pytest.mark.asyncio
async def test_exhaustion_where_every_candidate_refused_the_request_as_too_large_is_a_413() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")],
            [_Rejection(413, "request too large for a"), _Rejection(413, "request too large for b")],
        )
    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == request_too_large_for_every_attempt_detail(2)
    assert error_code_of(exc_info.value.headers) == REQUEST_TOO_LARGE


@pytest.mark.asyncio
async def test_a_413_advances_to_the_next_candidate() -> None:
    """A size limit is the provider's own, so another candidate may still take the request."""
    chosen, result = await _walk(
        [_attempt(1, "a"), _attempt(2, "b")], [_Rejection(413, "request too large for a"), "ok"]
    )
    assert chosen.position == 2
    assert result == "ok"


@pytest.mark.asyncio
async def test_single_attempt_413_keeps_the_providers_sentence_and_code() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a")], [_Rejection(413, "Request too large: Limit 8000, Requested 10974")])
    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == "Request too large: Limit 8000, Requested 10974"
    assert error_code_of(exc_info.value.headers) == REQUEST_TOO_LARGE


@pytest.mark.asyncio
async def test_exhaustion_where_every_prompt_was_too_long_keeps_that_code() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")],
            [
                ContextLengthExceededError("too long for a", status_code=400),
                ContextLengthExceededError("too long for b", status_code=400),
            ],
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == prompt_too_long_for_every_attempt_detail(2)
    assert error_code_of(exc_info.value.headers) == CONTEXT_LENGTH_EXCEEDED


class _StructuredOutputFailure(Exception):
    """Groq's 400 for a generation that did not match the requested schema, as the OpenAI SDK parses its body."""

    def __init__(self) -> None:
        super().__init__("Failed to generate JSON. Please adjust your prompt.")
        self.status_code = 400
        self.body = {"message": str(self), "type": "invalid_request_error", "code": "json_validate_failed"}


@pytest.mark.asyncio
async def test_exhaustion_where_every_generation_failed_its_schema_keeps_that_code() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [_StructuredOutputFailure(), _StructuredOutputFailure()])
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == structured_output_failed_for_every_attempt_detail(2)
    assert error_code_of(exc_info.value.headers) == STRUCTURED_OUTPUT_FAILED


@pytest.mark.asyncio
async def test_exhaustion_where_one_generation_failed_its_schema_is_the_generic_rejection() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")], [_StructuredOutputFailure(), _Rejection(400, "bad temperature")]
        )
    assert error_code_of(exc_info.value.headers) == ALL_CANDIDATES_REJECTED


@pytest.mark.asyncio
async def test_exhaustion_where_candidates_rejected_for_different_reasons_is_the_generic_rejection() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")],
            [ContextLengthExceededError("too long for a", status_code=400), _Rejection(400, "bad temperature")],
        )
    assert exc_info.value.status_code == 400
    assert error_code_of(exc_info.value.headers) == ALL_CANDIDATES_REJECTED


@pytest.mark.asyncio
async def test_exhaustion_where_no_candidate_knew_the_model_is_a_502() -> None:
    """The gateway chose the candidates, so a model none of them serves is its fault, not the caller's."""
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b")],
            [_Rejection(404, "no such model a"), _Rejection(404, "no such model b")],
        )
    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == no_attempt_served_detail(2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failures",
    [
        [_Rejection(400, "bad request"), _http_error(503)],
        [_Rejection(400, "bad request"), _Rejection(429, "slow down")],
        [_Rejection(429, "slow down"), _Rejection(429, "slow down")],
        [_Rejection(402, "no credit"), _Rejection(404, "no such model")],
        [_StructuredOutputFailure(), _Rejection(402, "no credit")],
    ],
)
async def test_exhaustion_where_candidates_failed_differently_is_a_generic_502(failures: list[Exception]) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], failures)
    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == ALL_ATTEMPTS_FAILED_DETAIL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failures", "detail"),
    [
        (
            [_Rejection(400, "no such tool"), _Rejection(400, "no such tool"), _Rejection(402, "no credit")],
            "No model accepted the request (3 attempts: 2 rejected it, 1 had no working account or did not know "
            "the model). The rejection: no such tool",
        ),
        (
            [_Rejection(400, "no such tool"), _Rejection(400, "no such field"), _http_error(401)],
            "No model accepted the request (3 attempts: 2 rejected it, 1 had no working account or did not know "
            "the model). Check the request parameters.",
        ),
        (
            [_Rejection(404, "no such model"), _Rejection(400, "no such tool")],
            "No model accepted the request (2 attempts: 1 rejected it, 1 had no working account or did not know "
            "the model). The rejection: no such tool",
        ),
        (
            [_Rejection(413, "request too large"), _Rejection(400, "no such tool")],
            "No model accepted the request (2 attempts). Check the request parameters.",
        ),
    ],
    ids=["billing-402", "credential-401", "unknown-model-404", "too-large-413"],
)
async def test_a_refusal_no_other_candidate_can_serve_is_a_400(failures: list[Exception], detail: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(position, "a") for position in range(1, len(failures) + 1)], failures)
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == detail
    assert exc_info.value.headers == {"Otari-Error-Code": "all_candidates_rejected"}


@pytest.mark.asyncio
async def test_a_refusal_beside_a_429_for_quota_stays_a_502() -> None:
    quota = _Rejection(429, "You exceeded your current quota")
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [_Rejection(400, "no such tool"), quota])
    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_a_lasting_refusal_says_why_when_the_rejections_differ_only_in_wording() -> None:
    failures = [_Rejection(413, "too large for a"), _Rejection(413, "too large for b"), _Rejection(402, "no credit")]
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b"), _attempt(3, "c")], failures)
    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == (
        "No model accepted the request (3 attempts: 2 rejected it, 1 had no working account or did not know "
        "the model). The rejection: The request is too large."
    )


@pytest.mark.asyncio
async def test_a_lasting_refusal_keeps_the_code_every_rejection_shares() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [_Rejection(413, "too large"), _Rejection(402, "no credit")])
    assert exc_info.value.status_code == 413
    assert error_code_of(exc_info.value.headers) == "request_too_large"


@pytest.mark.asyncio
async def test_a_lasting_refusal_names_every_parameter_the_candidates_refused() -> None:
    failures = [
        UnsupportedParameterError("response_format", "bedrock"),
        UnsupportedParameterError("logprobs", "bedrock"),
        _Rejection(402, "no credit"),
    ]
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b"), _attempt(3, "c")], failures)
    assert exc_info.value.status_code == 400
    assert error_code_of(exc_info.value.headers) == "unsupported_parameter"
    assert "logprobs, response_format" in exc_info.value.detail


@pytest.mark.asyncio
async def test_a_retired_model_is_not_a_rejected_request() -> None:
    retired = _Rejection(400, "The model `old` has been decommissioned")
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [retired, _Rejection(402, "no credit")])
    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refused_with", "wait", "status_code"), [(429, None, 502), (503, None, 502), (403, "3600", 502), (403, None, 400)]
)
async def test_a_refusal_stays_a_502_only_beside_a_candidate_skipped_for_now(
    refused_with: int, wait: str | None, status_code: int
) -> None:
    attempts = [_attempt(1, "a"), _attempt(2, "b"), _attempt(3, "c")]
    behaviors = {"b": _Rejection(400, "no such tool"), "c": _Rejection(402, "no credit")}
    with pytest.raises(HTTPException) as exc_info:
        await _walk_admitted(
            attempts,
            full={"a"},
            behaviors=behaviors,
            retry_after={"a": wait} if wait is not None else None,
            refused_with=refused_with,
        )
    assert exc_info.value.status_code == status_code


@pytest.mark.asyncio
async def test_single_attempt_exhaustion_keeps_the_classified_status() -> None:
    """A one-candidate policy must answer exactly as naming that model directly
    would, which is what makes the compatibility story testable.
    """
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a")], [_http_error(429)])
    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
async def test_timeout_exhaustion_is_504() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [asyncio.TimeoutError(), asyncio.TimeoutError()])
    assert exc_info.value.status_code == 504
    assert exc_info.value.detail == ALL_ATTEMPTS_TIMED_OUT_DETAIL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "detail"),
    [
        (
            _Rejection(400, "no seed argument"),
            "The last candidate timed out; the 1 earlier candidate refused the request.",
        ),
        (
            UnsupportedParameterError("response_format", "bedrock"),
            "The last candidate timed out; the 1 earlier candidate refused the request.",
        ),
        (_http_error(503), "The last candidate timed out; the 1 earlier candidate failed for another reason."),
        (
            _StructuredOutputFailure(),
            "The last candidate timed out; the 1 earlier candidate failed for another reason.",
        ),
        (_http_error(401), "The last candidate timed out; the 1 earlier candidate failed for another reason."),
        (_http_error(404), "The last candidate timed out; the 1 earlier candidate failed for another reason."),
    ],
    ids=["400", "unsupported-parameter", "503", "structured-output", "credential-401", "unknown-model-404"],
)
async def test_a_timeout_after_another_failure_does_not_claim_every_candidate_timed_out(
    first: Exception, detail: str
) -> None:
    """#2983: a caller read "all timed out" and retried a request the first candidate refused."""
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [first, asyncio.TimeoutError()])
    assert exc_info.value.status_code == 504
    assert exc_info.value.detail == detail


@pytest.mark.asyncio
async def test_a_timeout_after_several_mixed_failures_counts_each_kind() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b"), _attempt(3, "c")],
            [_Rejection(400, "bad"), _http_error(503), asyncio.TimeoutError()],
        )
    assert exc_info.value.status_code == 504
    assert exc_info.value.detail == (
        "The last candidate timed out; of the 2 earlier candidates, "
        "1 refused the request and 1 failed for another reason."
    )


@pytest.mark.asyncio
async def test_an_earlier_timeout_in_a_mixed_plan_is_counted_as_a_timeout() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk(
            [_attempt(1, "a"), _attempt(2, "b"), _attempt(3, "c"), _attempt(4, "d")],
            [asyncio.TimeoutError(), _Rejection(400, "bad"), _http_error(503), asyncio.TimeoutError()],
        )
    assert exc_info.value.detail == (
        "The last candidate timed out; of the 3 earlier candidates, "
        "1 refused the request, 1 timed out and 1 failed for another reason."
    )


@pytest.mark.asyncio
async def test_empty_plan_is_a_500_that_leaks_nothing() -> None:
    """The compiler raises a specific 403/400 for every expected way a plan ends
    up empty, so this is an unreachable-assertion path. Its detail must still be
    a fixed string that describes no internals.
    """

    async def run_attempt(attempt: Attempt, call_kwargs: dict[str, Any], mark_locked_in: Any) -> Any:
        raise AssertionError("must not be called")

    with pytest.raises(HTTPException) as exc_info:
        await walk_attempts(attempts=[], base_request_fields={}, run_attempt=run_attempt, max_tool_iterations=10)

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == EMPTY_PLAN_DETAIL
    for leaked in ("walk_attempts", "caller", "Internal error"):
        assert leaked not in str(exc_info.value.detail)


# ---------------------------------------------------------------------------
# Local classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 401, 403, 413, 422])
def test_provider_status_failures_fall_through_for_local_credentials(status: int) -> None:
    retryable, error_class = classify_local_attempt_error(_http_error(status))
    assert retryable is True
    assert error_class == f"http_{status}"


@pytest.mark.parametrize("status", [402, 404, 405, 408, 409, 410, 429, 500, 502, 503, 504])
def test_transient_and_model_gone_statuses_fall_through(status: int) -> None:
    retryable, _ = classify_local_attempt_error(_http_error(status))
    assert retryable is True


@pytest.mark.parametrize(
    "exc, expected",
    [(asyncio.TimeoutError(), "timeout"), (httpx.ConnectError("refused"), "conn_err")],
)
def test_transport_failures_are_retryable(exc: BaseException, expected: str) -> None:
    retryable, error_class = classify_local_attempt_error(exc)
    assert retryable is True
    assert error_class == expected


@pytest.mark.asyncio
async def test_a_401_advances_the_plan() -> None:
    second_ran = False

    async def run_attempt(attempt: Attempt, call_kwargs: dict[str, Any], mark_locked_in: Any) -> Any:
        nonlocal second_ran
        if attempt.position == 1:
            raise _http_error(401)
        second_ran = True
        return "ok"

    chosen, result = await walk_attempts(
        attempts=[_attempt(1, "a"), _attempt(2, "b")],
        base_request_fields={},
        run_attempt=run_attempt,
        max_tool_iterations=10,
    )
    assert second_ran is True
    assert chosen.position == 2
    assert result == "ok"


# ---------------------------------------------------------------------------
# Policy guardrail merge
#
# A policy's guardrails are the operator's mandate. The caller may add to them
# and may tighten one, but must never be able to weaken one, which is the whole
# reason a policy can carry guardrails at all.
# ---------------------------------------------------------------------------


def _request_context(plan: Any) -> Any:
    """A real RequestContext, so these exercise the production type."""
    import time

    from gateway.api.routes._pipeline import RequestContext
    from gateway.core.config import GatewayConfig

    return RequestContext(
        unavailable_model_reporter=reporter_with_null_listener(),
        config=GatewayConfig(),
        db=cast(Any, object()),
        uow=cast(Any, object()),
        # No settlement happens in these tests; the merge reads only `ctx.plan`.
        log_writer=cast(Any, None),
        api_key_id=None,
        user_id=None,
        rate_limit_info=None,
        reservation=None,
        started_at=time.monotonic(),
        workspace_id=uuid.uuid4(),
        plan=plan,
    )


def test_only_a_candidate_past_the_head_is_a_fallback() -> None:
    from gateway.services.routing import CompiledPlan

    head, second = _attempt(1, "m"), _attempt(2, "n", instance="anthropic")
    plan = CompiledPlan(policy_name="p", attempts=[head, second])
    assert not plan.is_fallback(head)
    assert plan.is_fallback(second)


def _ctx_with_guardrails(*guardrails: Any) -> Any:
    from gateway.services.routing import CompiledPlan

    return _request_context(CompiledPlan(policy_name="p", attempts=[_attempt(1, "m")], guardrails=list(guardrails)))


def _guardrail(
    profile: str,
    mode: Literal["block", "monitor"] = "block",
    on_unavailable: Literal["block", "monitor"] = "block",
) -> Any:
    from gateway.models.guardrails import GuardrailConfig

    return GuardrailConfig(profile=profile, mode=mode, on_unavailable=on_unavailable)


def test_a_mandated_guardrail_is_applied_when_the_caller_asked_for_nothing() -> None:
    from gateway.api.routes._pipeline import merge_guardrail_layers

    merged = merge_guardrail_layers(_ctx_with_guardrails(_guardrail("prompt-injection")), None, [])

    assert merged.configs is not None
    assert [g.profile for g in merged.configs] == ["prompt-injection"]
    assert merged.configs[0].mode == "block"


def test_a_caller_cannot_weaken_a_mandated_guardrail() -> None:
    from gateway.api.routes._pipeline import merge_guardrail_layers

    merged = merge_guardrail_layers(
        _ctx_with_guardrails(_guardrail("prompt-injection", mode="block", on_unavailable="block")),
        [_guardrail("prompt-injection", mode="monitor", on_unavailable="monitor")],
        [],
    )

    assert merged.configs is not None and len(merged.configs) == 1
    assert merged.configs[0].mode == "block"
    assert merged.configs[0].on_unavailable == "block"


def test_a_caller_may_tighten_a_mandated_guardrail() -> None:
    from gateway.api.routes._pipeline import merge_guardrail_layers

    merged = merge_guardrail_layers(
        _ctx_with_guardrails(_guardrail("prompt-injection", mode="monitor", on_unavailable="monitor")),
        [_guardrail("prompt-injection", mode="block", on_unavailable="block")],
        [],
    )

    assert merged.configs is not None
    assert merged.configs[0].mode == "block"
    assert merged.configs[0].on_unavailable == "block"


def test_a_caller_may_add_their_own_guardrails_alongside_a_mandate() -> None:
    from gateway.api.routes._pipeline import merge_guardrail_layers

    merged = merge_guardrail_layers(
        _ctx_with_guardrails(_guardrail("prompt-injection")),
        [_guardrail("pii", mode="monitor")],
        [],
    )

    assert merged.configs is not None
    assert sorted(g.profile for g in merged.configs) == ["pii", "prompt-injection"]


def test_an_unrouted_request_keeps_exactly_the_callers_guardrails() -> None:
    from gateway.api.routes._pipeline import merge_guardrail_layers

    unrouted = _request_context(None)
    caller = [_guardrail("pii", mode="monitor")]
    assert merge_guardrail_layers(unrouted, caller, []).configs is caller
    assert merge_guardrail_layers(unrouted, None, []).configs is None


@pytest.mark.asyncio
async def test_capacity_failure_does_not_try_another_provider() -> None:
    with pytest.raises(SandboxUnavailableError) as caught:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [SandboxUnavailableError("15"), "ok"])
    assert caught.value.retry_after == "15"


# ---------------------------------------------------------------------------
# Preparing each candidate
# ---------------------------------------------------------------------------


async def _walk_prepared(
    attempts: list[Attempt], prepare: Any, behaviors: list[Any] | None = None
) -> tuple[Attempt, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    async def run_attempt(attempt: Attempt, call_kwargs: dict[str, Any], mark_locked_in: Any) -> Any:
        sent.append(call_kwargs)
        behavior = (behaviors or [])[attempt.position - 1] if behaviors else "ok"
        if isinstance(behavior, BaseException):
            raise behavior
        return behavior

    chosen, _ = await walk_attempts(
        attempts=attempts,
        base_request_fields={"messages": [{"role": "user", "content": "hi"}]},
        run_attempt=run_attempt,
        max_tool_iterations=10,
        prepare_kwargs=prepare,
    )
    return chosen, sent


@pytest.mark.asyncio
async def test_each_candidate_is_sent_what_was_prepared_for_it() -> None:
    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {**kwargs, "prepared_for": instance}

    attempts = [_attempt(1, "a", instance="first"), _attempt(2, "b", instance="second")]
    _, sent = await _walk_prepared(attempts, prepare, [_http_error(503), "ok"])

    assert [kwargs["prepared_for"] for kwargs in sent] == ["first", "second"]


@pytest.mark.asyncio
async def test_a_candidate_that_cannot_serve_is_skipped_without_reordering() -> None:
    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if instance == "first":
            raise CandidateCannotServe(HTTPException(status_code=400, detail="no"))
        return kwargs

    attempts = [_attempt(1, "a", instance="first"), _attempt(2, "b", instance="second")]
    chosen, sent = await _walk_prepared(attempts, prepare)

    assert chosen.instance == "second"
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_no_candidate_that_can_serve_raises_the_refusal_it_was_given() -> None:
    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        raise CandidateCannotServe(HTTPException(status_code=400, detail="no model can"))

    with pytest.raises(HTTPException) as exc_info:
        await _walk_prepared([_attempt(1, "a"), _attempt(2, "b")], prepare)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "no model can"


@pytest.mark.asyncio
async def test_a_refusal_while_preparing_a_candidate_stops_the_walk() -> None:
    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        raise HTTPException(status_code=400, detail="refused")

    with pytest.raises(HTTPException) as exc_info:
        await _walk_prepared([_attempt(1, "a"), _attempt(2, "b")], prepare)

    assert exc_info.value.detail == "refused"


@pytest.mark.asyncio
async def test_a_provider_failure_while_preparing_a_candidate_falls_over() -> None:
    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if instance == "first":
            raise _http_error(503)
        return kwargs

    attempts = [_attempt(1, "a", instance="first"), _attempt(2, "b", instance="second")]
    chosen, _ = await _walk_prepared(attempts, prepare)

    assert chosen.instance == "second"


async def _walk_recording(
    attempts: list[Attempt], prepare: Any, behaviors: list[Any]
) -> tuple[list[Attempt], list[Attempt], BaseException | None]:
    terminal: list[Attempt] = []
    absorbed: list[Attempt] = []

    async def run_attempt(attempt: Attempt, call_kwargs: dict[str, Any], mark_locked_in: Any) -> Any:
        behavior = behaviors[attempt.position - 1]
        if isinstance(behavior, BaseException):
            raise behavior
        return behavior

    async def on_absorbed(attempt: Attempt, exc: BaseException, total: int) -> None:
        absorbed.append(attempt)

    try:
        await walk_attempts(
            attempts=attempts,
            base_request_fields={"messages": []},
            run_attempt=run_attempt,
            max_tool_iterations=10,
            prepare_kwargs=prepare,
            on_absorbed=on_absorbed,
            on_terminal=terminal.append,
        )
    except BaseException as exc:  # noqa: BLE001 - the test inspects what the walk raised
        return terminal, absorbed, exc
    return terminal, absorbed, None


def _cannot_serve(*instances: str) -> Any:
    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if instance in instances:
            raise CandidateCannotServe(HTTPException(status_code=400, detail="no"))
        return kwargs

    return prepare


@pytest.mark.asyncio
async def test_a_failure_before_a_candidate_that_cannot_serve_is_the_requests_outcome() -> None:
    attempts = [_attempt(1, "a", instance="first"), _attempt(2, "b", instance="second")]

    terminal, absorbed, exc = await _walk_recording(attempts, _cannot_serve("second"), [_http_error(429), "ok"])

    assert [attempt.instance for attempt in terminal] == ["first"]
    assert absorbed == [], "the only provider called was recorded as a failure the request recovered from"
    assert isinstance(exc, HTTPException)
    assert exc.status_code == 429, "one candidate ran, so its own status is the answer"


@pytest.mark.asyncio
async def test_a_failure_after_a_candidate_that_cannot_serve_names_the_candidate_that_ran() -> None:
    attempts = [_attempt(1, "a", instance="first"), _attempt(2, "b", instance="second")]

    terminal, absorbed, exc = await _walk_recording(attempts, _cannot_serve("first"), ["ok", _http_error(429)])

    assert [attempt.instance for attempt in terminal] == ["second"]
    assert absorbed == []
    assert isinstance(exc, HTTPException)
    assert exc.status_code == 429


@pytest.mark.asyncio
async def test_a_failure_is_absorbed_once_another_candidate_is_sent_the_request() -> None:
    attempts = [_attempt(1, "a", instance="first"), _attempt(2, "b"), _attempt(3, "c", instance="third")]

    terminal, absorbed, exc = await _walk_recording(
        attempts, _cannot_serve("openai"), [_http_error(503), "unused", "ok"]
    )

    assert exc is None
    assert [attempt.instance for attempt in absorbed] == ["first"]
    assert terminal == []


async def _walk_admitted(
    attempts: list[Attempt],
    full: set[str],
    behaviors: dict[str, Any] | None = None,
    skipped: list[tuple[str, Any]] | None = None,
    prepare_kwargs: Any = None,
    retry_after: dict[str, str] | None = None,
    terminal: list[str] | None = None,
    dropped: list[tuple[str, bool]] | None = None,
    refused_with: int = 429,
) -> tuple[tuple[Attempt, Any], list[str], list[tuple[str, bool]]]:
    """Walk with every model in ``full`` refused admission.

    Returns the result, the models sent, and each dropped hold with whether its model was sent.
    """
    sent: list[str] = []
    dropped = dropped if dropped is not None else []
    skipped = skipped if skipped is not None else []

    async def on_skipped(attempt: Attempt, refusal: HTTPException) -> None:
        skipped.append((attempt.model, refusal.detail))

    async def admit(attempt: Attempt) -> Any:
        if attempt.model in full:
            wait = (retry_after or {}).get(attempt.model)
            headers = {"Retry-After": wait} if wait is not None else None
            raise CandidateCannotServe(
                HTTPException(status_code=refused_with, detail=f"{attempt.model} is full", headers=headers)
            )

        async def drop(was_sent: bool) -> None:
            dropped.append((attempt.model, was_sent))

        return drop

    async def run_attempt(attempt: Attempt, call_kwargs: dict[str, Any], mark_locked_in: Any) -> Any:
        sent.append(attempt.model)
        behavior = (behaviors or {}).get(attempt.model, "ok")
        if isinstance(behavior, BaseException):
            raise behavior
        return behavior

    result = await walk_attempts(
        attempts=attempts,
        base_request_fields={"messages": [{"role": "user", "content": "hi"}]},
        run_attempt=run_attempt,
        max_tool_iterations=10,
        prepare_kwargs=prepare_kwargs,
        admit_attempt=admit,
        on_skipped=on_skipped,
        on_terminal=(lambda attempt: terminal.append(attempt.model)) if terminal is not None else None,
    )
    return result, sent, dropped


@pytest.mark.asyncio
async def test_a_full_candidate_is_skipped_for_the_next_one_with_room() -> None:
    (chosen, _), sent, _ = await _walk_admitted([_attempt(1, "a"), _attempt(2, "b")], full={"a"})

    assert chosen.model == "b"
    assert sent == ["b"]


@pytest.mark.asyncio
async def test_every_candidate_full_answers_with_the_last_refusal() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk_admitted([_attempt(1, "a"), _attempt(2, "b")], full={"a", "b"})

    assert exc_info.value.status_code == 429
    assert exc_info.value.detail == "b is full"


@pytest.mark.asyncio
async def test_a_failed_candidate_gives_back_what_it_was_admitted_with() -> None:
    (chosen, _), sent, dropped = await _walk_admitted(
        [_attempt(1, "a"), _attempt(2, "b")], full=set(), behaviors={"a": _http_error(503)}
    )

    assert chosen.model == "b"
    assert sent == ["a", "b"]
    assert dropped == [("a", True)]


@pytest.mark.asyncio
async def test_a_skip_is_recorded_once_another_candidate_is_sent_the_request() -> None:
    skipped: list[tuple[str, Any]] = []

    await _walk_admitted([_attempt(1, "a"), _attempt(2, "b")], full={"a"}, skipped=skipped)

    assert skipped == [("a", "a is full")]


@pytest.mark.asyncio
async def test_a_skip_the_request_ends_on_is_its_outcome_not_a_record() -> None:
    skipped: list[tuple[str, Any]] = []

    with pytest.raises(HTTPException):
        await _walk_admitted([_attempt(1, "a"), _attempt(2, "b")], full={"a", "b"}, skipped=skipped)

    assert skipped == []


@pytest.mark.asyncio
async def test_every_candidate_full_answers_with_the_soonest_retry_after() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _walk_admitted([_attempt(1, "a"), _attempt(2, "b")], full={"a", "b"}, retry_after={"a": "5", "b": "40"})

    assert exc_info.value.detail == "a is full"
    assert exc_info.value.headers == {"Retry-After": "5"}


@pytest.mark.asyncio
async def test_an_all_full_refusal_is_reported_on_the_candidate_whose_refusal_answers() -> None:
    terminal: list[str] = []

    with pytest.raises(HTTPException):
        await _walk_admitted(
            [_attempt(1, "a"), _attempt(2, "b")],
            full={"a", "b"},
            retry_after={"a": "5", "b": "40"},
            terminal=terminal,
        )

    assert terminal == ["a"]


@pytest.mark.asyncio
async def test_a_refusal_before_the_provider_answers_gives_back_the_models_request() -> None:
    """A refused reservation top-up is terminal, and the model was never called for it."""
    dropped: list[tuple[str, bool]] = []
    with pytest.raises(HTTPException) as exc_info:
        await _walk_admitted(
            [_attempt(1, "a")],
            full=set(),
            behaviors={"a": HTTPException(status_code=402, detail="top-up refused")},
            dropped=dropped,
        )

    assert exc_info.value.status_code == 402
    assert dropped == [("a", False)]


@pytest.mark.asyncio
async def test_a_full_candidate_is_not_prepared_for() -> None:
    prepared: list[str] = []

    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        prepared.append(kwargs["model"].rsplit(":", 1)[-1])
        return kwargs

    await _walk_admitted([_attempt(1, "a"), _attempt(2, "b")], full={"a"}, prepare_kwargs=prepare)

    assert prepared == ["b"]


@pytest.mark.asyncio
async def test_a_candidate_that_cannot_be_prepared_keeps_nothing_it_was_admitted_with() -> None:
    async def prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if kwargs["model"].rsplit(":", 1)[-1] == "a":
            raise CandidateCannotServe(HTTPException(status_code=400, detail="cannot hold copies"))
        return kwargs

    (chosen, _), sent, dropped = await _walk_admitted(
        [_attempt(1, "a"), _attempt(2, "b")], full=set(), prepare_kwargs=prepare
    )

    assert chosen.model == "b"
    assert sent == ["b"]
    assert dropped == [("a", False)]


@pytest.mark.asyncio
async def test_a_skip_after_the_last_candidate_called_is_recorded_when_the_walk_fails() -> None:
    skipped: list[tuple[str, Any]] = []

    with pytest.raises(HTTPException):
        await _walk_admitted(
            [_attempt(1, "a"), _attempt(2, "b")], full={"b"}, behaviors={"a": _http_error(503)}, skipped=skipped
        )

    assert skipped == [("b", "b is full")]


# ---------------------------------------------------------------------------
# What the operator's log says about a failed attempt
# ---------------------------------------------------------------------------


class _SDKConnectionError(Exception):
    """A provider SDK's connection error: a fixed message, the reason on ``__cause__``."""


def _wrapped(cause: BaseException) -> _SDKConnectionError:
    try:
        try:
            raise cause
        except BaseException as transport_error:
            raise _SDKConnectionError("Connection error.") from transport_error
    except _SDKConnectionError as sdk_error:
        return sdk_error


_REFUSED = "endpoint refused: destination resolves to a private address"


def _wrapped_transport_failure(reason: str = _REFUSED) -> _SDKConnectionError:
    return _wrapped(PinnedTransportError(reason))


def test_failure_cause_names_the_gateways_own_refusal_an_sdk_wrapped() -> None:
    assert failure_cause(_wrapped_transport_failure()) == f"PinnedTransportError: {_REFUSED}"


def test_failure_cause_follows_any_llms_original_exception() -> None:
    exc = RuntimeError("wrapped")
    exc.original_exception = _wrapped_transport_failure()  # type: ignore[attr-defined]

    assert failure_cause(exc) == f"PinnedTransportError: {_REFUSED}"


def test_failure_cause_names_a_socket_error_by_its_errno_alone() -> None:
    exc = _wrapped(ConnectionResetError(errno.ECONNRESET, "invalid request: confidential acquisition plan"))

    assert failure_cause(exc) == f"ConnectionResetError: ECONNRESET {os.strerror(errno.ECONNRESET)}"


def test_failure_cause_names_an_unknown_errno_by_its_number() -> None:
    assert failure_cause(OSError(-2, "invalid request: confidential acquisition plan")) == "OSError: errno -2"


def test_failure_cause_names_a_tls_error_by_its_reason() -> None:
    tls_error = ssl.SSLError(1, "certificate verify failed: confidential")
    tls_error.reason = "CERTIFICATE_VERIFY_FAILED"

    assert failure_cause(_wrapped(tls_error)) == "SSLError: CERTIFICATE_VERIFY_FAILED"


def test_failure_cause_of_a_tls_error_with_no_reason_is_its_type() -> None:
    assert failure_cause(_wrapped(ssl.SSLError(1, "constructed by hand"))) == "SSLError"


@pytest.mark.asyncio
async def test_a_tls_error_with_no_reason_still_advances_to_the_next_candidate() -> None:
    chosen, result = await _walk(
        [_attempt(1, "gpt-5-mini"), _attempt(2, "claude-haiku-4-5", instance="anthropic")],
        [ssl.SSLError(1, "constructed by hand"), "ok"],
    )

    assert chosen.position == 2
    assert result == "ok"


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("Invalid prompt: confidential acquisition plan"),
        _http_error(400),
        httpx.ConnectError("invalid request: confidential acquisition plan"),
        OSError("invalid request: confidential acquisition plan"),
    ],
)
def test_failure_cause_logs_no_free_text_but_the_gateways_own(exc: BaseException) -> None:
    """A provider's error text can echo the request, so none of it reaches the log."""
    assert failure_cause(exc) == type(exc).__name__


def test_failure_cause_of_an_exception_with_no_message_is_its_type() -> None:
    assert failure_cause(TimeoutError()) == "TimeoutError"


@pytest.mark.asyncio
async def test_a_failed_attempt_logs_why_it_failed(caplog: pytest.LogCaptureFixture) -> None:
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        await _walk(
            [_attempt(1, "gpt-5-mini"), _attempt(2, "claude-haiku-4-5", instance="anthropic")],
            [_wrapped_transport_failure(), "ok"],
        )
    finally:
        gateway_logger.removeHandler(caplog.handler)

    [line] = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Attempt failed")]
    assert "error=conn_err" in line
    assert line.endswith(f"cause=PinnedTransportError: {_REFUSED}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "cause"),
    [
        (RuntimeError("Invalid prompt: confidential acquisition plan"), "RuntimeError"),
        (httpx.ConnectError("invalid request: confidential acquisition plan"), "ConnectError"),
        (
            _wrapped(PermissionError(errno.EACCES, "invalid request: confidential acquisition plan")),
            f"PermissionError: EACCES {os.strerror(errno.EACCES)}",
        ),
    ],
)
async def test_a_failed_attempt_never_logs_echoed_request_text(
    caplog: pytest.LogCaptureFixture, exc: BaseException, cause: str
) -> None:
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        await _walk(
            [_attempt(1, "gpt-5-mini"), _attempt(2, "claude-haiku-4-5", instance="anthropic")],
            [exc, "ok"],
        )
    finally:
        gateway_logger.removeHandler(caplog.handler)

    [line] = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Attempt failed")]
    assert "confidential" not in line
    assert line.endswith(f"cause={cause}")


@pytest.mark.asyncio
async def test_a_provider_reported_stream_error_falls_through_to_the_next_candidate() -> None:
    """A 200 stream the provider then failed is still the provider's answer: retried, then a 502."""
    with pytest.raises(HTTPException) as exc_info:
        await _walk([_attempt(1, "a"), _attempt(2, "b")], [_openai_stream_error(), _openai_stream_error()])

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == ALL_ATTEMPTS_FAILED_DETAIL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failures", "expected_level"),
    [
        ([_http_error(402), _http_error(402)], logging.WARNING),
        ([_http_error(503), httpx.ConnectError("refused")], logging.WARNING),
        ([_http_error(503), RuntimeError("unclassified")], logging.ERROR),
        ([UnsupportedParameterError("reasoning_effort", "bedrock"), _http_error(429)], logging.WARNING),
        ([_openai_stream_error(), _http_error(429)], logging.WARNING),
        ([_openai_stream_error(), RuntimeError("unclassified")], logging.ERROR),
    ],
)
async def test_exhaustion_is_logged_as_an_error_only_when_a_failure_is_unclassified(
    caplog: pytest.LogCaptureFixture, failures: list[Exception], expected_level: int
) -> None:
    """Providers that all failed are a warning; a failure nobody could classify may be the gateway's and is an error."""
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.DEBUG, logger=gateway_logger.name), pytest.raises(HTTPException):
            await _walk([_attempt(1, "a"), _attempt(2, "b")], failures)
    finally:
        gateway_logger.removeHandler(caplog.handler)

    [record] = [r for r in caplog.records if r.getMessage().startswith("All attempts failed")]
    assert record.levelno == expected_level
