"""One table decides an Anthropic ``error.type``.

An error raised inside the gateway carries its kind.
One that reached the route already flattened into an ``HTTPException`` has only a status.
Both reach the same table, so one status cannot be classified two ways.
"""

from __future__ import annotations

import json
from typing import Any, cast

import anthropic
import httpx
import httpx2
import pytest
from any_llm.exceptions import ProviderError
from botocore.exceptions import ReadTimeoutError as BotocoreReadTimeoutError
from fastapi import HTTPException, status
from urllib3.exceptions import ReadTimeoutError as Urllib3ReadTimeoutError

from gateway.api.routes._attempts import classify_local_attempt_error
from gateway.api.routes.messages import (
    _ADAPTER,
    _ERROR_KIND_TO_ANTHROPIC_TYPE,
    _anthropic_error,
    _ensure_anthropic_error,
)
from gateway.core.error_codes import PRICING_REQUIRED, ErrorKind, RefusalException, error_headers
from gateway.services.inference import UpstreamFailure
from gateway.streaming import ANTHROPIC_STREAM_FORMAT


def _rendered(exc: HTTPException) -> str:
    assert isinstance(exc.detail, dict)
    return str(exc.detail["error"]["type"])


def test_every_kind_renders() -> None:
    """A kind with no entry would raise ``KeyError`` at the moment of a refusal."""
    assert set(_ERROR_KIND_TO_ANTHROPIC_TYPE) == set(ErrorKind)


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (status.HTTP_400_BAD_REQUEST, "invalid_request_error"),
        (status.HTTP_401_UNAUTHORIZED, "authentication_error"),
        (status.HTTP_403_FORBIDDEN, "permission_error"),
        (status.HTTP_404_NOT_FOUND, "not_found_error"),
        (status.HTTP_413_CONTENT_TOO_LARGE, "request_too_large"),
        (status.HTTP_429_TOO_MANY_REQUESTS, "rate_limit_error"),
        (status.HTTP_500_INTERNAL_SERVER_ERROR, "api_error"),
        (status.HTTP_502_BAD_GATEWAY, "api_error"),
    ],
)
def test_a_flattened_error_renders_the_type_its_status_has_always_given(status_code: int, expected: str) -> None:
    assert _rendered(_ensure_anthropic_error(HTTPException(status_code=status_code, detail="boom"))) == expected


def test_a_walk_refused_for_pricing_renders_as_the_pricing_gate_does() -> None:
    """A walk that skips every candidate as unpriced sends the 402 the gate renders as ``invalid_request_error``."""
    refusal = HTTPException(status_code=402, detail="no price", headers=error_headers(PRICING_REQUIRED))

    assert _rendered(_ensure_anthropic_error(refusal)) == "invalid_request_error"


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (ErrorKind.API, "api_error"),
        (ErrorKind.AUTHENTICATION, "authentication_error"),
        (ErrorKind.INVALID_REQUEST, "invalid_request_error"),
        (ErrorKind.NOT_FOUND, "not_found_error"),
        (ErrorKind.PERMISSION, "permission_error"),
        (ErrorKind.RATE_LIMIT, "rate_limit_error"),
        (ErrorKind.REQUEST_TOO_LARGE, "request_too_large"),
    ],
)
def test_a_declared_kind_renders_its_own_type(kind: ErrorKind, expected: str) -> None:
    """The adapter renders it, so this fails if the presenter stops consulting the table."""
    assert _rendered(_ADAPTER.error(400, "boom", kind)) == expected


class _UpstreamStatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__("raw upstream detail")
        self.status_code = status_code


@pytest.mark.parametrize(
    ("upstream_status", "expected"),
    [
        (400, "invalid_request_error"),
        (404, "not_found_error"),
        (429, "rate_limit_error"),
    ],
)
def test_a_classified_provider_failure_renders_from_its_status(upstream_status: int, expected: str) -> None:
    assert _rendered(_ADAPTER.provider_error(_UpstreamStatusError(upstream_status))) == expected


def test_an_unclassifiable_provider_failure_says_nothing_about_the_provider() -> None:
    rendered = _ADAPTER.provider_error(RuntimeError("upstream stack trace"))

    assert rendered.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert _rendered(rendered) == "api_error"
    assert isinstance(rendered.detail, dict)
    assert "upstream" not in str(rendered.detail["error"]["message"])


def test_an_already_enveloped_error_is_left_alone() -> None:
    enveloped = _anthropic_error("not_found_error", "x", status.HTTP_404_NOT_FOUND)

    assert _ensure_anthropic_error(enveloped) is enveloped


def test_a_dict_detail_gives_its_message_and_keeps_its_other_fields() -> None:
    blocked = HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={"message": "Request blocked by guardrail policy.", "code": "guardrail_violation", "guardrails": []},
    )

    assert _ensure_anthropic_error(blocked).body == {
        "type": "error",
        "error": {
            "type": "permission_error",
            "message": "Request blocked by guardrail policy.",
            "code": "guardrail_violation",
            "guardrails": [],
        },
    }


def test_the_retry_hint_survives_enveloping() -> None:
    limited = HTTPException(status_code=429, detail="slow down", headers={"Retry-After": "30"})

    assert _ensure_anthropic_error(limited).headers == {"Retry-After": "30"}


def _stream_error(exc: BaseException) -> dict[str, Any]:
    payload = _ADAPTER.stream_error_payload(exc)
    event_line, data_line, *_ = payload.split("\n")
    assert event_line == "event: error"
    return cast(dict[str, Any], json.loads(data_line.removeprefix("data: ")))


def _mid_stream_error(error_type: str) -> anthropic.APIStatusError:
    """What the Anthropic SDK raises for an SSE ``error`` event: the stream's 200, the event as body."""
    body = {"type": "error", "error": {"type": error_type, "message": "raw provider text"}, "request_id": "req_x"}
    response = httpx2.Response(200, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return anthropic.APIStatusError(str(body), response=response, body=body)


class _Wrapped(Exception):
    def __init__(self, original: BaseException) -> None:
        super().__init__("wrapped")
        self.original_exception = original


@pytest.mark.parametrize("error_type", ["overloaded_error", "rate_limit_error"])
def test_a_transient_mid_stream_failure_keeps_its_type(error_type: str) -> None:
    rendered = _stream_error(_mid_stream_error(error_type))

    assert rendered["error"]["type"] == error_type
    assert "raw provider text" not in rendered["error"]["message"]
    assert "req_x" not in json.dumps(rendered)


def test_the_type_survives_an_any_llm_wrapper() -> None:
    assert _stream_error(_Wrapped(_mid_stream_error("overloaded_error")))["error"]["type"] == "overloaded_error"


@pytest.mark.parametrize(
    ("upstream_status", "expected"), [(529, "overloaded_error"), (429, "rate_limit_error"), (504, "timeout_error")]
)
def test_a_transient_status_without_a_body_is_named_from_the_status(upstream_status: int, expected: str) -> None:
    assert _stream_error(_UpstreamStatusError(upstream_status))["error"]["type"] == expected


def _bedrock_read_timeout() -> Urllib3ReadTimeoutError:
    """What botocore's event stream raises when Bedrock sends nothing for its read timeout."""
    return Urllib3ReadTimeoutError(None, None, "Read timed out.")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "exc",
    [
        _bedrock_read_timeout(),
        _Wrapped(_bedrock_read_timeout()),
        BotocoreReadTimeoutError(endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com"),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_an_upstream_that_stopped_responding_mid_stream_is_a_timeout(exc: BaseException) -> None:
    rendered = _stream_error(exc)

    assert rendered["error"]["type"] == "timeout_error"
    assert "bedrock" not in rendered["error"]["message"].lower()


def test_an_upstream_timeout_error_event_keeps_its_type() -> None:
    assert _stream_error(_mid_stream_error("timeout_error"))["error"]["type"] == "timeout_error"


def test_a_stream_cut_reported_by_any_llm_is_an_incomplete_message_stream() -> None:
    """any-llm's own ProviderError for a missing finish_reason gets the Messages cut wording."""
    exc = ProviderError(
        "The stream ended before the provider sent a finish_reason for choice(s) [0]; the response is incomplete."
    )

    rendered = _stream_error(exc)

    assert rendered["error"]["type"] == "api_error"
    assert rendered["error"]["message"] == "The upstream provider ended the stream before completing the message."


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("upstream stack trace"),
        _mid_stream_error("authentication_error"),
        _mid_stream_error("invalid_request_error"),
        _UpstreamStatusError(401),
    ],
)
def test_any_other_mid_stream_failure_stays_the_generic_api_error(exc: BaseException) -> None:
    assert _ADAPTER.stream_error_payload(exc) == ANTHROPIC_STREAM_FORMAT.error_payload


def test_a_refusals_fields_go_at_the_top_of_the_envelope() -> None:
    refused = RefusalException(
        status.HTTP_403_FORBIDDEN,
        "End user 'alice' is blocked",
        headers=error_headers("user_blocked"),
        fields={"end_user": "alice"},
    )

    rendered = _ensure_anthropic_error(refused)

    assert rendered.body == {
        "type": "error",
        "error": {"type": "permission_error", "message": "End user 'alice' is blocked"},
        "end_user": "alice",
    }
    assert rendered.headers == {"Otari-Error-Code": "user_blocked"}


def test_an_overloaded_error_event_is_the_providers_529() -> None:
    """Anthropic's SDK raises the event with the stream's 200, so the event's type is its only status."""
    failure = UpstreamFailure(_mid_stream_error("overloaded_error"))

    assert failure.is_external
    assert failure.logged_status == 529
    assert classify_local_attempt_error(failure.exc) == (True, "http_529")


def test_an_error_event_keeps_its_status_through_an_any_llm_wrapper() -> None:
    assert UpstreamFailure(_Wrapped(_mid_stream_error("rate_limit_error"))).logged_status == 429


@pytest.mark.parametrize(
    "body",
    [
        {"type": "error", "error": {"type": "an_unknown_error", "message": "?"}},
        # An OpenAI-shaped stream error carries the inner error alone, with no envelope.
        {"type": "overloaded_error", "message": "Overloaded"},
        {"error": {"type": "overloaded_error"}},
    ],
)
def test_a_body_that_is_not_an_anthropic_error_event_names_no_status(body: dict[str, Any]) -> None:
    response = httpx2.Response(200, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    failure = UpstreamFailure(anthropic.APIStatusError(str(body), response=response, body=body))

    # Still the provider's failure: Anthropic's SDK raised it for something the provider sent.
    assert failure.is_external
    assert failure.logged_status == status.HTTP_502_BAD_GATEWAY


class _OverloadedStatusError(Exception):
    status_code = 529


@pytest.mark.parametrize("exc", [_mid_stream_error("overloaded_error"), _OverloadedStatusError("raw upstream detail")])
def test_an_upstream_overload_before_the_stream_commits_is_answered_as_anthropic_would(exc: BaseException) -> None:
    refused = _ensure_anthropic_error(_ADAPTER.provider_error(exc, "claude"))

    assert refused.status_code == 529
    assert refused.body["error"]["type"] == "overloaded_error"
    assert "req_x" not in json.dumps(refused.body)
    assert "raw" not in json.dumps(refused.body)


def test_another_5xx_whose_body_says_overloaded_keeps_the_generic_answer() -> None:
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    response = httpx2.Response(503, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    exc = anthropic.InternalServerError(str(body), response=response, body=body)

    refused = _ensure_anthropic_error(_ADAPTER.provider_error(exc, "claude"))

    assert refused.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert refused.body["error"]["type"] == "api_error"
