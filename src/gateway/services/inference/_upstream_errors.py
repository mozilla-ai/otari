from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Literal, TypeVar

import httpx
import httpx2
from anthropic import APIConnectionError as _AnthropicAPIConnectionError
from anthropic import APIError as _AnthropicAPIError
from anthropic import APITimeoutError as _AnthropicAPITimeoutError
from any_llm.exceptions import AnyLLMError
from botocore.exceptions import EventStreamError
from openai import APIConnectionError as _OpenAIAPIConnectionError
from openai import APIError as _OpenAIAPIError
from openai import APITimeoutError as _OpenAIAPITimeoutError

from gateway.core.database import DATABASE_ERRORS
from gateway.core.retry_after import bounded_retry_after
from gateway.services.provider_kwargs import missing_credential
from gateway.services.tools import WebToolFailure
from gateway.streaming import IncompleteStreamError

# A 402 is handled directly; 429 is excluded since insufficient_quota is already failover-eligible
# and surfaced as a rate limit.
_BILLING_MESSAGE_CANDIDATE_STATUS_CODES = {400, 422}

# Deliberately narrow: a false positive turns a malformed request into wasted failover attempts
# against every provider in the route.
_BILLING_MESSAGE_PROBES: tuple[str, ...] = (
    "credit balance is too low",  # anthropic
    "purchase credits",  # anthropic
    "plans & billing",  # anthropic
    "billing hard limit",  # openai
    "insufficient balance",  # deepseek, moonshot
    "insufficient_quota",  # openai (error code, echoed in some messages)
    "exceeded your current quota",  # openai
    "insufficient credits",  # openrouter, together
)

# Matched at the message start so echoed request text never matches; "does not exist" is absent
# because it answers chat sent to an embedding model.
_UNAVAILABLE_MODEL_REFUSALS: tuple[re.Pattern[str], ...] = (
    re.compile(r"unable to access non-serverless model "),  # together: the model now needs a dedicated endpoint
    re.compile(r"the model `[^`]+` has been decommissioned"),  # groq
)
_UNAVAILABLE_MODEL_STATUS_CODES = {400, 404}

# Raised only by a bug in the code making the call, never by an upstream, so resending fails the
# same way.
_LOCAL_FAULTS: tuple[type[BaseException], ...] = (LookupError, AttributeError, TypeError)

T = TypeVar("T")


UpstreamErrorKind = Literal["timeout", "conn_err"]

EMPTY_COMPLETION_DETAIL = "The provider returned a completion with no choices"


class EmptyCompletionError(Exception):
    """A success status around nothing is a provider failure, so a routing policy moves on to its
    next candidate.
    """

    def __init__(self) -> None:
        super().__init__(EMPTY_COMPLETION_DETAIL)


def require_choices(completion: T) -> T:
    if not getattr(completion, "choices", None):
        raise EmptyCompletionError
    return completion


def is_empty_completion(exc: BaseException) -> bool:
    return any(isinstance(link, EmptyCompletionError) for link in upstream_exception_chain(exc))


_ANTHROPIC_ERROR_TYPE_STATUS: Mapping[str, int] = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}


def _error_status_code(exc: BaseException) -> int | None:
    """A status on the exception wins over one on its response; only 4xx/5xx counts since an
    attached stream reports the 200 it opened with.
    """
    response = getattr(exc, "response", None)
    for value in (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(response, "status_code", None),
        _response_metadata_status(response),
    ):
        if isinstance(value, int) and 400 <= value <= 599:
            return value
    return _error_event_status(exc)


def _error_event_status(exc: BaseException) -> int | None:
    """Anthropic can answer a stream with a 200 then an error event, which its SDK raises with
    status 200; the event's error.type is the only status.
    """
    body = getattr(exc, "body", None)
    if not isinstance(body, Mapping) or body.get("type") != "error":
        return None
    error = body.get("error")
    error_type = error.get("type") if isinstance(error, Mapping) else None
    return _ANTHROPIC_ERROR_TYPE_STATUS.get(error_type) if isinstance(error_type, str) else None


def _response_metadata_status(response: object) -> int | None:
    status_code = _response_metadata(response).get("HTTPStatusCode")
    return status_code if isinstance(status_code, int) else None


def _response_metadata_headers(response: object) -> Mapping[str, str] | None:
    headers = _response_metadata(response).get("HTTPHeaders")
    return headers if isinstance(headers, Mapping) else None


def _response_metadata(response: object) -> Mapping[str, object]:
    metadata = response.get("ResponseMetadata") if isinstance(response, Mapping) else None
    return metadata if isinstance(metadata, Mapping) else {}


def upstream_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, "original_exception", None)


def upstream_exception_shape(exc: BaseException) -> tuple[UpstreamErrorKind | None, int | None]:
    """APITimeoutError subclasses APIConnectionError in both SDKs, so the timeout check runs first;
    the SDKs wrap httpx errors with no status_code.
    """
    for current in upstream_exception_chain(exc):
        if isinstance(
            current,
            (
                asyncio.TimeoutError,
                TimeoutError,
                httpx.TimeoutException,
                httpx2.TimeoutException,
                _OpenAIAPITimeoutError,
                _AnthropicAPITimeoutError,
            ),
        ):
            return "timeout", None
        if isinstance(
            current, (httpx.NetworkError, httpx2.NetworkError, _OpenAIAPIConnectionError, _AnthropicAPIConnectionError)
        ):
            return "conn_err", None

        status_code = _error_status_code(current)
        if status_code is not None:
            return None, status_code

        class_name = type(current).__name__
        if class_name.endswith("TimeoutError"):
            return "timeout", None
        if class_name.endswith("ConnectionError"):
            return "conn_err", None

    return None, None


def upstream_error_message(exc: BaseException) -> str:
    """Concatenates message and str() across the original_exception chain; run it through
    redact_upstream_message before it reaches a response body.
    """
    parts: list[str] = []
    seen: set[str] = set()
    for candidate in upstream_exception_chain(exc):
        message = getattr(candidate, "message", None)
        candidates = (message, str(candidate)) if isinstance(message, str) else (str(candidate),)
        for part in candidates:
            # message and str() are usually the same text on a raw SDK error and a wrapper
            # restringifies what it wraps, so each distinct part is kept once.
            stripped = part.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                parts.append(stripped)
    return " ".join(parts)


def upstream_body_messages(exc: BaseException) -> list[str] | None:
    """None means no exception in the chain carries a body; the SDKs' message and string forms are
    only framing around the parsed body.
    """
    bodied = [current for current in upstream_exception_chain(exc) if getattr(current, "body", None) is not None]
    if not bodied:
        return None
    return [message for current in bodied if (message := upstream_body_message(current)) is not None]


def upstream_body_message(exc: BaseException) -> str | None:
    """Reads error.message ahead of a top-level message: Anthropic nests the error in an envelope,
    the OpenAI SDK unwraps it, Cohere has none.
    """
    raw = getattr(exc, "body", None)
    if isinstance(raw, str) and not raw.strip().startswith("{"):
        text = raw.strip()
        return text if text and not text.startswith("<") else None
    body = _parsed_body(exc)
    if body is None:
        return None
    error = body.get("error")
    nested = error.get("message") if isinstance(error, Mapping) else None
    for candidate in (nested, body.get("message"), error):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _parsed_body(exc: BaseException) -> Mapping[str, object] | None:
    body = getattr(exc, "body", None)
    if isinstance(body, str):
        try:
            body = json.loads(body.strip())
        except ValueError:
            return None
    return body if isinstance(body, Mapping) else None


def _body_error_field(body: Mapping[str, object], name: str) -> str | None:
    error = body.get("error")
    for candidate in (error.get(name) if isinstance(error, Mapping) else None, body.get(name)):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


# A provider's own error code, safe to repeat in a header: letters, digits, a few separators, short.
_ERROR_TAG = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def upstream_error_tag(exc: BaseException) -> str | None:
    """Exa names errors in a top-level tag (SERVICE_OVERLOADED); only a short identifier is
    returned, never a message.
    """
    for current in upstream_exception_chain(exc):
        body = _parsed_body(current)
        if body is None:
            continue
        for name in ("tag", "code"):
            value = _body_error_field(body, name)
            if value is not None and _ERROR_TAG.match(value):
                return value
    return None


_SERVER_ERROR = 500


def provider_failure(exc: BaseException, provider: str | None) -> WebToolFailure | None:
    """A 4xx keeps its fixed answer: billing, quota and a rejected credential describe the gateway's
    own account.
    """
    if provider is None:
        return None
    kind, status_code = upstream_exception_shape(exc)
    if kind == "timeout":
        return WebToolFailure.of(provider, None, "timeout")
    if kind == "conn_err":
        # A search's network stays non-retryable; a completion's lost connection is one the fallback
        # walk already retries.
        return replace(WebToolFailure.of(provider, None, "network"), retryable=True)
    if status_code is not None and status_code >= _SERVER_ERROR:
        return WebToolFailure.of(provider, status_code, upstream_error_tag(exc) or "http_error")
    return None


# Substrings of a 403 that point at the gateway's key, project or organization, as OpenAI's "Project
# `proj_...` does not have access to model".
_CREDENTIAL_MESSAGE_PROBES: tuple[str, ...] = ("api key", "api_key", "project", "organization", "scope")


def is_upstream_request_fault(exc: BaseException) -> bool:
    """OpenAI answers some request faults with a 403 of type invalid_request_error; a 403 of another
    type or naming the key stays a credential rejection.
    """
    _kind, status_code = upstream_exception_shape(exc)
    if status_code != 403:
        return False
    for current in upstream_exception_chain(exc):
        body = _parsed_body(current)
        if body is None:
            continue
        if _body_error_field(body, "type") != "invalid_request_error":
            continue
        message = (_body_error_field(body, "message") or "").lower()
        code = (_body_error_field(body, "code") or "").lower()
        return not any(probe in message or probe in code for probe in _CREDENTIAL_MESSAGE_PROBES)
    return False


def is_provider_credential_rejection(exc: BaseException) -> bool:
    if missing_credential(exc) is not None:
        return False
    kind, status_code = upstream_exception_shape(exc)
    if kind == "timeout":
        return False
    if status_code == 401:
        return True
    return status_code == 403 and not is_upstream_request_fault(exc)


def upstream_retry_after(exc: BaseException) -> str | None:
    for current in upstream_exception_chain(exc):
        response = getattr(current, "response", None)
        for headers in (
            getattr(current, "headers", None),
            getattr(response, "headers", None),
            _response_metadata_headers(response),
        ):
            # Mapping-like but not necessarily a Mapping: httpx.Headers here, a plain dict where an
            # SDK copies them out.
            get_header = getattr(headers, "get", None)
            if not callable(get_header):
                continue
            seconds = bounded_retry_after(get_header("retry-after") or get_header("Retry-After"))
            if seconds is not None:
                return seconds
    return None


def is_model_unavailable_error(exc: BaseException) -> bool:
    """Recognized by how the provider's own message opens; a refusal worded otherwise is not one."""
    _kind, status_code = upstream_exception_shape(exc)
    if status_code not in _UNAVAILABLE_MODEL_STATUS_CODES:
        return False
    messages = upstream_body_messages(exc)
    if messages is None:
        messages = [str(getattr(current, "message", None) or current) for current in upstream_exception_chain(exc)]
    return any(
        refusal.match(message.strip().lower()) for message in messages for refusal in _UNAVAILABLE_MODEL_REFUSALS
    )


def is_provider_billing_error(exc: BaseException) -> bool:
    """Providers disagree on the status (Anthropic and OpenAI 400, DeepSeek 402); a 402 is always
    billing and the 400/422 probe stays narrow.
    """
    _kind, status_code = upstream_exception_shape(exc)
    if status_code == 402:
        return True
    if status_code not in _BILLING_MESSAGE_CANDIDATE_STATUS_CODES:
        return False
    message = upstream_error_message(exc).lower()
    return any(probe in message for probe in _BILLING_MESSAGE_PROBES)


def is_provider_quota_spent(exc: BaseException) -> bool:
    """OpenAI answers an account with no credit with a 429, whose code sets it apart from a rate limit."""
    if upstream_exception_shape(exc)[1] != 429:
        return False
    for current in upstream_exception_chain(exc):
        body = _parsed_body(current)
        if body is not None and _body_error_field(body, "code") == "insufficient_quota":
            return True
    return False


def is_retry_futile(exc: BaseException) -> bool:
    """A local fault is an exception with no upstream signal behind it, such as a KeyError in an
    adapter; anything this cannot place stays retryable.
    """
    if is_provider_billing_error(exc):
        return True
    links = list(_causal_chain(exc))
    if any(_carries_upstream_signal(link) for link in links):
        return False
    return any(isinstance(link, _LOCAL_FAULTS) for link in links)


def is_upstream_connect_failure(exc: BaseException) -> bool:
    return any(isinstance(link, (httpx.ConnectError, httpx2.ConnectError)) for link in _causal_chain(exc))


def is_upstream_stream_interrupted(exc: BaseException) -> bool:
    if is_upstream_connect_failure(exc):
        return False
    if upstream_exception_shape(exc)[0] == "conn_err":
        return True
    return any(
        isinstance(
            link,
            (
                IncompleteStreamError,
                httpx.RemoteProtocolError,
                httpx.NetworkError,
                httpx2.RemoteProtocolError,
                httpx2.NetworkError,
            ),
        )
        for link in _causal_chain(exc)
    )


def is_provider_reported_error(exc: BaseException) -> bool:
    """Mid-stream failures arrive as error events on a 200 stream (OpenAI APIError, Anthropic
    APIStatusError, botocore EventStreamError), with no status.
    """
    return any(
        isinstance(link, (_OpenAIAPIError, _AnthropicAPIError, EventStreamError))
        for link in upstream_exception_chain(exc)
    )


def is_provider_cut(exc: BaseException) -> bool:
    """A bare TimeoutError or database error is the gateway's own (asyncio.timeout, pool), though
    the shape checks would read it as the provider's.
    """
    if any(isinstance(link, DATABASE_ERRORS) for link in upstream_exception_chain(exc)):
        return False
    return (
        is_upstream_stream_interrupted(exc)
        or upstream_exception_shape(exc) != (None, None)
        or is_provider_reported_error(exc)
        or any(isinstance(link, AnyLLMError) for link in upstream_exception_chain(exc))
    )


def _causal_chain(exc: BaseException) -> Iterator[BaseException]:
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        linked = (getattr(current, "original_exception", None), current.__cause__, current.__context__)
        pending.extend(link for link in linked if isinstance(link, BaseException))


def _carries_upstream_signal(exc: BaseException) -> bool:
    if isinstance(exc, (IncompleteStreamError, OSError, httpx.HTTPError, httpx2.HTTPError)):
        return True
    return upstream_exception_shape(exc) != (None, None)
