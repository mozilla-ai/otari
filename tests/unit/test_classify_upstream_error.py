"""Unit tests for ``classify_local_attempt_error``, the function that decides
whether an upstream failure falls through to the next routing-policy attempt.
"""

import asyncio

import httpx
import httpx2
import pytest
from anthropic import APIConnectionError as AnthropicAPIConnectionError
from anthropic import APIError as AnthropicAPIError
from anthropic import APIStatusError as AnthropicAPIStatusError
from anthropic import APITimeoutError as AnthropicAPITimeoutError
from any_llm.exceptions import InvalidRequestError, ProviderError, UnsupportedParameterError
from botocore.exceptions import ClientError, EventStreamError
from openai import APIConnectionError as OpenAIAPIConnectionError
from openai import APIError as OpenAIAPIError
from openai import APIStatusError as OpenAIAPIStatusError
from openai import APITimeoutError as OpenAIAPITimeoutError

from gateway.api.routes._attempts import classify_local_attempt_error
from gateway.services.inference import EmptyCompletionError, is_upstream_connect_failure, is_upstream_stream_interrupted


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://upstream")
    return httpx.HTTPStatusError(
        str(status),
        request=request,
        response=httpx.Response(status, request=request),
    )


@pytest.mark.parametrize(
    "status",
    [401, 403, 404, 405, 408, 409, 410, 429, 500, 502, 503, 504],
)
def test_retryable_status_codes_fall_through(status: int) -> None:
    retryable, error_class = classify_local_attempt_error(_http_error(status))
    assert retryable is True
    assert error_class == f"http_{status}"


@pytest.mark.parametrize("status", [400, 413, 414, 422, 431])
def test_provider_status_codes_fall_through(status: int) -> None:
    retryable, error_class = classify_local_attempt_error(_http_error(status))
    assert retryable is True
    assert error_class == f"http_{status}"


@pytest.mark.parametrize(
    "exc, expected_class",
    [
        (asyncio.TimeoutError(), "timeout"),
        (httpx.TimeoutException("slow"), "timeout"),
        (httpx.ConnectError("refused"), "conn_err"),
        # Anthropic's SDK runs on httpx2, and a stream it is reading raises httpx2's own errors.
        (httpx2.ReadTimeout("slow"), "timeout"),
        (httpx2.ConnectError("refused"), "conn_err"),
    ],
)
def test_network_and_timeout_errors_are_retryable(exc: BaseException, expected_class: str) -> None:
    retryable, error_class = classify_local_attempt_error(exc)
    assert retryable is True
    assert error_class == expected_class


def test_an_empty_completion_falls_through_under_its_own_class() -> None:
    assert classify_local_attempt_error(EmptyCompletionError()) == (True, "empty_completion")


def test_error_without_status_is_unknown_and_falls_through() -> None:
    retryable, error_class = classify_local_attempt_error(ValueError("no status here"))
    assert retryable is True
    assert error_class == "unknown"


@pytest.mark.parametrize(
    ("exc", "expected_class"),
    [
        (UnsupportedParameterError("reasoning_effort", "bedrock"), "unsupported_parameter"),
        (InvalidRequestError("The model does not support this input", provider_name="bedrock"), "invalid_request"),
    ],
)
def test_a_statusless_any_llm_refusal_is_placed_rather_than_unknown(exc: Exception, expected_class: str) -> None:
    """Bedrock raises these before any HTTP status exists, so the status alone cannot place them."""
    assert classify_local_attempt_error(exc) == (True, expected_class)


@pytest.mark.parametrize(
    "exc",
    [
        # A provider that fails after its stream opened reports the error as an event on
        # a 200, and each SDK raises that with no status of its own.
        OpenAIAPIError("provider reported an error", httpx2.Request("POST", "http://upstream"), body=None),
        AnthropicAPIError("provider reported an error", httpx2.Request("POST", "http://upstream"), body=None),
        EventStreamError({"Error": {"Code": "InternalServerException", "Message": "boom"}}, "ConverseStream"),
    ],
)
def test_a_provider_reported_stream_error_is_placed_rather_than_unknown(exc: BaseException) -> None:
    """A 200 stream the provider then fails carries no status, yet it is still the provider's answer."""
    assert classify_local_attempt_error(exc) == (True, "provider_reported")


def test_a_provider_reported_stream_error_is_placed_through_original_exception() -> None:
    """The any-llm unified shape keeps the SDK error on ``original_exception``."""
    inner = OpenAIAPIError("provider reported an error", httpx2.Request("POST", "http://upstream"), body=None)

    assert classify_local_attempt_error(_WrappedByAnyLLM(inner)) == (True, "provider_reported")


@pytest.mark.parametrize(
    "sdk_error, expected_class",
    [
        (OpenAIAPITimeoutError, "timeout"),
        (AnthropicAPITimeoutError, "timeout"),
        (OpenAIAPIConnectionError, "conn_err"),
        (AnthropicAPIConnectionError, "conn_err"),
    ],
)
def test_sdk_wrapped_timeout_and_connection_errors_are_retryable(sdk_error: type, expected_class: str) -> None:
    """any-llm calls the OpenAI/Anthropic SDKs directly, and both SDKs catch
    ``httpx.TimeoutException``/network errors internally and re-raise as their
    own ``APITimeoutError``/``APIConnectionError`` (``APITimeoutError``
    subclasses ``APIConnectionError`` in both SDKs). Neither wrapped type is an
    instance of any httpx exception or carries ``status_code``/``response``, so
    a real provider timeout or "provider unreachable" reaches the classifier in
    this shape in production, not as a raw httpx exception.
    """
    request = httpx.Request("POST", "http://upstream")
    exc = sdk_error(request=request)
    assert not hasattr(exc, "status_code")

    retryable, error_class = classify_local_attempt_error(exc)
    assert retryable is True
    assert error_class == expected_class


@pytest.mark.parametrize(
    "class_name, expected_class",
    [
        ("SomeProviderAPITimeoutError", "timeout"),
        ("SomeProviderConnectionError", "conn_err"),
    ],
)
def test_duck_typed_fallback_for_unenumerated_sdks(class_name: str, expected_class: str) -> None:
    """Provider SDKs any-llm supports beyond OpenAI/Anthropic (cohere, mistral,
    groq, bedrock, ...) may raise their own timeout/connection exception types
    that this module doesn't import. A conservative class-name fallback still
    classifies them as retryable rather than falling into ``unknown``, as long
    as they carry no status code (so a real HTTP-status classification is
    never shadowed).
    """
    exc_type = type(class_name, (Exception,), {})
    retryable, error_class = classify_local_attempt_error(exc_type("boom"))
    assert retryable is True
    assert error_class == expected_class


class _WrappedByAnyLLM(Exception):
    """Mimics ``any_llm.exceptions.AnyLLMError`` once ``ANY_LLM_UNIFIED_EXCEPTIONS=1``
    is enabled: the outer exception carries no ``status_code`` and a class name
    the duck-typed fallback doesn't recognize (``convert_exception`` maps a raw
    SDK timeout/connection error to the generic ``ProviderError`` bucket), but
    preserves the raw SDK exception on ``original_exception``.
    """

    def __init__(self, original_exception: BaseException) -> None:
        super().__init__(str(original_exception))
        self.original_exception = original_exception


@pytest.mark.parametrize(
    "sdk_error, expected_class",
    [
        (OpenAIAPITimeoutError, "timeout"),
        (AnthropicAPITimeoutError, "timeout"),
        (OpenAIAPIConnectionError, "conn_err"),
        (AnthropicAPIConnectionError, "conn_err"),
    ],
)
def test_unwraps_original_exception_for_unified_any_llm_errors(sdk_error: type, expected_class: str) -> None:
    """Once otari enables ``ANY_LLM_UNIFIED_EXCEPTIONS=1``, a raw SDK
    timeout/connection error arrives wrapped in a generic ``AnyLLMError``
    subclass rather than the SDK type directly. The classifier must still
    recognize it by unwrapping ``original_exception``, or this regresses back
    to the exact "unknown" classification that this module handles.
    """
    request = httpx.Request("POST", "http://upstream")
    wrapped = _WrappedByAnyLLM(sdk_error(request=request))

    retryable, error_class = classify_local_attempt_error(wrapped)
    assert retryable is True
    assert error_class == expected_class


def test_unwrap_terminates_on_self_referential_original_exception() -> None:
    """Defensive: a (pathological, shouldn't-happen-in-practice) exception
    whose ``original_exception`` points back to itself must not loop forever;
    it should fall through to the same ``unknown`` classification as any other
    unrecognized exception.
    """
    exc = _WrappedByAnyLLM(ValueError("placeholder"))
    exc.original_exception = exc  # self-reference, must not loop

    retryable, error_class = classify_local_attempt_error(exc)
    assert retryable is True
    assert error_class == "unknown"


@pytest.mark.parametrize("sdk_error", [AnthropicAPIStatusError, OpenAIAPIStatusError])
@pytest.mark.parametrize("status", [400, 404, 410, 422])
def test_classifies_provider_sdk_status_errors(sdk_error: type, status: int) -> None:
    # any_llm propagates the provider SDK's own ``APIStatusError`` (it does not
    # wrap upstream failures), and that exception exposes ``status_code``
    # directly on itself. The other tests here use ``httpx.HTTPStatusError``,
    # which only carries the code on ``.response`` (a shape that never reaches
    # the classifier in production). Pin the classifier against the exception
    # type providers actually raise so the direct-``status_code`` extraction
    # path stays covered.
    request = httpx.Request("POST", "http://upstream")
    exc = sdk_error(str(status), response=httpx.Response(status, request=request), body=None)
    assert getattr(exc, "status_code", None) == status  # guards the production exception shape

    classified_retryable, error_class = classify_local_attempt_error(exc)
    assert classified_retryable is True
    assert error_class == f"http_{status}"


class _MessageStatusError(Exception):
    """Upstream error carrying both a status code and a provider message, the
    shape a provider SDK's ``BadRequestError`` reaches the classifier in."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


# Anthropic reports an out-of-credit account as a 400 invalid_request_error.
_ANTHROPIC_BILLING_MSG = (
    "Your credit balance is too low to access the Anthropic API. "
    "Please go to Plans & Billing to upgrade or purchase credits."
)


@pytest.mark.parametrize(
    "status, message",
    [
        (400, _ANTHROPIC_BILLING_MSG),
        (402, "Insufficient Balance"),
        (422, "insufficient credits for this request"),
    ],
)
def test_billing_exhaustion_falls_through_to_the_next_attempt(status: int, message: str) -> None:
    """An out-of-credit account is a condition on THIS provider, not a malformed
    request, so the route's next attempt is worth making. Reported by clawbolt:
    an Anthropic account ran dry, the 400 was treated as terminal, and traffic
    never failed over to the other providers configured on the same alias."""
    retryable, error_class = classify_local_attempt_error(_MessageStatusError(status, message))
    assert retryable is True
    assert error_class == f"http_{status}_billing"


def test_billing_exhaustion_detected_through_original_exception() -> None:
    """The signal is found when it lives only on ``original_exception`` (the
    any-llm unified-exception shape)."""
    wrapped = _WrappedByAnyLLM(_MessageStatusError(400, _ANTHROPIC_BILLING_MSG))
    wrapped.status_code = 400  # type: ignore[attr-defined]
    retryable, error_class = classify_local_attempt_error(wrapped)
    assert retryable is True
    assert error_class == "http_400_billing"


def test_unrecognized_400_falls_through_without_billing_classification() -> None:
    """An unrecognized 400 remains an ordinary HTTP error, not a billing error."""
    exc = _MessageStatusError(400, "messages.3: tool_use ids were found without tool_result blocks")
    assert classify_local_attempt_error(exc) == (True, "http_400")


def test_billing_probe_does_not_reinterpret_other_statuses() -> None:
    """A billing phrase on a status outside the candidate set keeps its normal
    classification and error_class, so the probe can only ever rescue a 400/402/422
    dead end."""
    assert classify_local_attempt_error(_MessageStatusError(503, _ANTHROPIC_BILLING_MSG)) == (True, "http_503")
    assert classify_local_attempt_error(_MessageStatusError(429, "insufficient_quota")) == (True, "http_429")


def test_bare_402_is_billing_even_when_the_provider_message_is_lost() -> None:
    """A provider SDK can retain the status while discarding the response body.

    HTTP 402 still means payment required, so a fallback must not depend on a
    provider-specific phrase surviving that conversion.
    """
    assert classify_local_attempt_error(_MessageStatusError(402, "provider error")) == (True, "http_402_billing")

    echoed = _MessageStatusError(400, "Invalid value: 'payment required'. Supported values are: 'none', 'auto'.")
    assert classify_local_attempt_error(echoed) == (True, "http_400")


def test_bedrock_client_error_reports_its_http_status() -> None:
    exc = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "invalid"}, "ResponseMetadata": {"HTTPStatusCode": 400}},  # type: ignore[typeddict-item]
        "Converse",
    )

    assert classify_local_attempt_error(exc) == (True, "http_400")


@pytest.mark.parametrize("cut", [httpx.RemoteProtocolError("peer closed"), httpx2.RemoteProtocolError("peer closed")])
def test_a_stream_cut_short_is_an_interruption_whichever_httpx_raised_it(cut: Exception) -> None:
    assert is_upstream_stream_interrupted(cut) is True


@pytest.mark.parametrize("refused", [httpx.ConnectError("refused"), httpx2.ConnectError("refused")])
def test_a_connection_never_opened_is_no_interruption_whichever_httpx_raised_it(refused: Exception) -> None:
    assert is_upstream_connect_failure(refused) is True
    assert is_upstream_stream_interrupted(refused) is False


_ANY_LLM_INCOMPLETE_STREAM = (
    "The stream ended before the provider sent a finish_reason for choice(s) [0]; the response is incomplete."
)


def test_an_any_llm_reported_cut_stream_is_an_interruption() -> None:
    """any-llm raises a plain ProviderError when its stream ends before a finish_reason."""
    assert is_upstream_stream_interrupted(ProviderError(_ANY_LLM_INCOMPLETE_STREAM)) is True


def test_an_unrelated_any_llm_provider_error_is_not_an_interruption() -> None:
    assert is_upstream_stream_interrupted(ProviderError("upstream broke")) is False
