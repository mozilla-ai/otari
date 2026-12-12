"""What an upstream provider exception says about itself, and whether resending it can help."""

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
from gateway.streaming import IncompleteStreamError, is_incomplete_stream_error

# Statuses on which the billing-message probe runs. A 402 is payment required by
# definition, so it is handled directly in ``is_provider_billing_error`` without
# depending on a provider's error text. Anthropic reports "credit balance is too
# low" as a 400 ``invalid_request_error`` and OpenAI's "billing hard limit
# reached" is a 400. 429 is deliberately excluded: OpenAI's
# ``insufficient_quota`` arrives as a 429, which is already both failover-eligible
# and surfaced to the caller as a rate limit, so backing off remains a sane client
# action and reclassifying it would only change the wording.
_BILLING_MESSAGE_CANDIDATE_STATUS_CODES = {400, 422}

# Lowercase substrings that identify account-level billing exhaustion in an
# upstream provider message. Deliberately narrow: a false positive turns a
# genuinely malformed request into wasted failover attempts against every
# provider in the route, so a phrase only earns a place here if it cannot plausibly
# describe a malformed request. Best-effort against current provider phrasing; a
# reworded message degrades safely to the generic bad-request handling rather
# than misclassifying.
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

# How a provider's own message opens when it refuses the model itself, for
# every caller and every request, rather than anything a request carried. As
# narrow as the billing probes, and for a stronger reason: a match switches the
# model off for the whole deployment. Matched at the start of the message, so
# request text a provider echoes back inside a refusal of its own never matches.
# "Does not exist" is deliberately absent, because some providers answer a chat
# request to an embedding model with it.
_UNAVAILABLE_MODEL_REFUSALS: tuple[re.Pattern[str], ...] = (
    re.compile(r"unable to access non-serverless model "),  # together: the model now needs a dedicated endpoint
    re.compile(r"the model `[^`]+` has been decommissioned"),  # groq
)
_UNAVAILABLE_MODEL_STATUS_CODES = {400, 404}

# Exceptions that only a bug or a mismatch in the code making the call raises,
# never an upstream: the request fails the same way however often it is resent.
_LOCAL_FAULTS: tuple[type[BaseException], ...] = (LookupError, AttributeError, TypeError)

T = TypeVar("T")


UpstreamErrorKind = Literal["timeout", "conn_err"]

EMPTY_COMPLETION_DETAIL = "The provider returned a completion with no choices"


class EmptyCompletionError(Exception):
    """The provider answered a chat completion with no choices.

    A success status around nothing to return is a provider failure, not an
    answer: the attempt is recorded as failed and a routing policy moves on to
    its next candidate.
    """

    def __init__(self) -> None:
        super().__init__(EMPTY_COMPLETION_DETAIL)


def require_choices(completion: T) -> T:
    """Return ``completion``, or raise :class:`EmptyCompletionError` when it carries no choices."""
    if not getattr(completion, "choices", None):
        raise EmptyCompletionError
    return completion


def is_empty_completion(exc: BaseException) -> bool:
    """Whether ``exc`` is a provider's completion that came back with no choices."""
    return any(isinstance(link, EmptyCompletionError) for link in upstream_exception_chain(exc))


# The status Anthropic answers each of its documented ``error.type`` values with.
# https://docs.anthropic.com/en/api/errors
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
    """The HTTP error status an upstream exception carries, or ``None``.

    A status on the exception itself wins over one on its attached response.

    Only a 4xx/5xx counts.
    An attached stream can report the 200 it opened with, and some SDKs put a non-HTTP code where others put the status.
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
    """The status an Anthropic SSE ``error`` event stands for, or ``None``.

    Anthropic can answer a stream with a 200 and then an ``error`` event, which
    its SDK raises as an ``APIStatusError`` whose status is that 200 and whose
    ``body`` is the event. The event's ``error.type`` is the only status it has.
    """
    body = getattr(exc, "body", None)
    if not isinstance(body, Mapping) or body.get("type") != "error":
        return None
    error = body.get("error")
    error_type = error.get("type") if isinstance(error, Mapping) else None
    return _ANTHROPIC_ERROR_TYPE_STATUS.get(error_type) if isinstance(error_type, str) else None


def _response_metadata_status(response: object) -> int | None:
    """The HTTP status in an AWS SDK error response, or ``None``."""
    status_code = _response_metadata(response).get("HTTPStatusCode")
    return status_code if isinstance(status_code, int) else None


def _response_metadata_headers(response: object) -> Mapping[str, str] | None:
    """The HTTP headers in an AWS SDK error response, or ``None``."""
    headers = _response_metadata(response).get("HTTPHeaders")
    return headers if isinstance(headers, Mapping) else None


def _response_metadata(response: object) -> Mapping[str, object]:
    metadata = response.get("ResponseMetadata") if isinstance(response, Mapping) else None
    return metadata if isinstance(metadata, Mapping) else {}


def upstream_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield an exception and its ``original_exception`` chain once each."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, "original_exception", None)


def upstream_exception_shape(exc: BaseException) -> tuple[UpstreamErrorKind | None, int | None]:
    """Classify the *shape* of an upstream exception, independent of retry policy.

    Returns ``(kind, status_code)`` where ``kind`` is ``"timeout"``,
    ``"conn_err"``, or ``None``, and ``status_code`` is the HTTP status the
    exception carries, or ``None``. At most one of the two is set. ``kind`` is
    a ``Literal``, not a bare ``str``, so a typo at a ``kind == "..."``
    comparison site is a mypy error instead of a silent no-op. It is the one
    reading of a failure's shape, so every caller that labels or maps a failure
    agrees on it.

    Recognizes, in order, walking ``.original_exception`` when the current
    exception carries no signal of its own:

    1. Stdlib, httpx and httpx2 (Anthropic's SDK) timeout and network exceptions directly.
    2. The OpenAI and Anthropic SDKs' own ``APITimeoutError`` /
       ``APIConnectionError``. any-llm calls these SDKs directly (it does not
       wrap httpx itself unless ``ANY_LLM_UNIFIED_EXCEPTIONS=1``), and both
       SDKs catch ``httpx.TimeoutException`` / network errors internally and
       re-raise as their own types. Those wrapped types are not instances of
       any httpx exception and carry no ``status_code``/``response``, so a
       real provider timeout or "provider unreachable" would otherwise be
       unclassifiable. ``APITimeoutError`` subclasses ``APIConnectionError``
       in both SDKs, so the timeout check must run first. This covers the
       majority of any-llm providers, which reuse ``BaseOpenAIProvider`` or
       ``BaseAnthropicProvider``.
    3. An HTTP error status the exception carries (see :func:`_error_status_code`).
    4. A conservative duck-typed fallback, by exception class name, for the
       remaining any-llm provider SDKs that don't reuse the OpenAI/Anthropic
       base classes (e.g. cohere, mistral, groq, bedrock) and whose own
       timeout/connection exception types aren't imported here. Mirrors the
       heuristic ``any_llm.utils.exception_handler.convert_exception`` already
       uses internally. Only applies when the exception carries no status code
       at all, so it never shadows a real HTTP-status classification.
    5. If none of the above match, ``.original_exception`` (set by any-llm's
       ``AnyLLMError`` family, e.g. via ``convert_exception``) is unwrapped and
       reclassified from step 1. This keeps detection working once
       ``ANY_LLM_UNIFIED_EXCEPTIONS=1`` becomes the default: any-llm's
       ``convert_exception`` re-wraps a raw SDK timeout/connection error into
       a generic ``any_llm.exceptions.ProviderError`` (class name matches
       neither ``*TimeoutError`` nor ``*ConnectionError``, no ``status_code``),
       but always preserves the original SDK exception on
       ``original_exception``. Bounded by an ``id()``-based seen-set so a
       (pathological, self-referential) cycle terminates instead of looping.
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
    """Best-effort human-readable text from an upstream exception (and its wrapper).

    Concatenates the exception's ``message`` attribute and ``str()`` across its
    ``original_exception`` chain, so a substring probe still matches whether
    otari receives the raw SDK error today or a wrapped ``AnyLLMError`` after
    any-llm flips to unified exceptions.

    Used both for classification and, on a caller-fault rejection, as the text
    the caller sees. Run it through :func:`redact_upstream_message` before it
    reaches a response body.
    """
    parts: list[str] = []
    seen: set[str] = set()
    for candidate in upstream_exception_chain(exc):
        message = getattr(candidate, "message", None)
        candidates = (message, str(candidate)) if isinstance(message, str) else (str(candidate),)
        for part in candidates:
            # ``message`` and ``str()`` are usually the same text on a raw SDK
            # error, and a wrapper usually restringifies what it wraps. Keeping
            # both would read as a stutter now that this text can reach the
            # caller, so each distinct part is kept once, in order.
            stripped = part.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                parts.append(stripped)
    return " ".join(parts)


def upstream_body_messages(exc: BaseException) -> list[str] | None:
    """The messages in the error bodies provider SDKs attached across the chain, or ``None``.

    ``None`` means no exception in the ``original_exception`` chain carries a
    ``body``. A list, even an empty one, means at least one does, and then the
    provider's message is only what is inside a body. The OpenAI, Anthropic, Groq
    and Cohere SDKs keep the parsed body there, and their ``message`` and string
    forms are framing around it: a status prefix and a Python dict repr, or
    Cohere's response headers.
    """
    bodied = [current for current in upstream_exception_chain(exc) if getattr(current, "body", None) is not None]
    if not bodied:
        return None
    return [message for current in bodied if (message := upstream_body_message(current)) is not None]


def upstream_body_message(exc: BaseException) -> str | None:
    """The human message in the error body a provider SDK attached to ``exc``, or ``None``.

    Reads ``error.message`` ahead of a top-level ``message``, because Anthropic
    nests the error in an envelope while the OpenAI SDK unwraps it first and
    Cohere never had one. A string ``error`` comes last: beside a ``message`` it
    is usually a type name rather than the explanation. A body the SDK left as text (Mistral's) is parsed when
    it is JSON and read whole otherwise, unless it is markup such as a proxy's
    HTML error page.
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
    """The error body a provider SDK attached to ``exc`` as a mapping, parsing a JSON string, or ``None``."""
    body = getattr(exc, "body", None)
    if isinstance(body, str):
        try:
            body = json.loads(body.strip())
        except ValueError:
            return None
    return body if isinstance(body, Mapping) else None


def _body_error_field(body: Mapping[str, object], name: str) -> str | None:
    """``error.<name>`` in an error body, else a top-level ``<name>``, when it is a string."""
    error = body.get("error")
    for candidate in (error.get(name) if isinstance(error, Mapping) else None, body.get(name)):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


# A provider's own error code, as safe to repeat in a header: letters, digits and
# a few separators, short. Anything else in a body is the provider's text.
_ERROR_TAG = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def upstream_error_tag(exc: BaseException) -> str | None:
    """The provider's own code for a failure, from the error body an SDK attached, or ``None``.

    Exa names its errors in a top-level ``tag`` (``SERVICE_OVERLOADED``); most
    others in ``error.code`` or ``code``. Only a short identifier is returned,
    never a message, so it is safe to show the caller.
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
    """What a failure on the provider's own side may show the caller, or ``None``.

    The same four fields a direct search's 502 carries (decision 67): the
    provider, its HTTP status, a tag and whether a retry may help. Only for a
    failure the provider itself caused: a timeout, a lost connection or a 5xx,
    where the tag is the provider's own code when its error body names one
    (Exa's ``SERVICE_OVERLOADED``). A 4xx keeps its fixed answer: billing, quota
    and a rejected credential describe the gateway's own account, and a 429
    already carries ``upstream_rate_limited``.
    """
    if provider is None:
        return None
    kind, status_code = upstream_exception_shape(exc)
    if kind == "timeout":
        return WebToolFailure.of(provider, None, "timeout")
    if kind == "conn_err":
        # A search's ``network`` stays non-retryable; a completion's lost
        # connection is one the fallback walk already retries.
        return replace(WebToolFailure.of(provider, None, "network"), retryable=True)
    if status_code is not None and status_code >= _SERVER_ERROR:
        return WebToolFailure.of(provider, status_code, upstream_error_tag(exc) or "http_error")
    return None


# Lowercase substrings of a 403's message that point at the gateway's key, its
# project or its organization rather than at the request, as OpenAI's "Project
# `proj_...` does not have access to model" does under an invalid_request_error.
_CREDENTIAL_MESSAGE_PROBES: tuple[str, ...] = ("api key", "api_key", "project", "organization", "scope")


def is_upstream_request_fault(exc: BaseException) -> bool:
    """Whether an upstream 403 refuses the request rather than the credential the gateway sent.

    OpenAI answers some request faults with a 403 whose body's error ``type`` is
    ``invalid_request_error``: logprobs from a model that does not return them, an
    embedding model sent to chat. The key is fine; the request is not, and resending it
    to another provider or with another key changes nothing about that. A 403 of any
    other type (Anthropic's ``permission_error``, OpenAI's ``request_forbidden``), with
    no body, or whose message names the key, project or organization stays a credential
    rejection.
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
    """Whether the provider refused the credential the gateway sent.

    An upstream 401, or a 403 that is not the provider refusing the request itself
    (see :func:`is_upstream_request_fault`).
    """
    if missing_credential(exc) is not None:
        return False
    kind, status_code = upstream_exception_shape(exc)
    if kind == "timeout":
        return False
    if status_code == 401:
        return True
    return status_code == 403 and not is_upstream_request_fault(exc)


def upstream_retry_after(exc: BaseException) -> str | None:
    """Return the upstream ``Retry-After`` as whole seconds capped at one day, or ``None``.

    The value comes from the first exception in the ``original_exception`` chain
    whose own headers or response headers carry a usable one.
    """
    for current in upstream_exception_chain(exc):
        response = getattr(current, "response", None)
        for headers in (
            getattr(current, "headers", None),
            getattr(response, "headers", None),
            _response_metadata_headers(response),
        ):
            # Mapping-like but not necessarily a Mapping: httpx.Headers here, a
            # plain dict where an SDK copies them out.
            get_header = getattr(headers, "get", None)
            if not callable(get_header):
                continue
            seconds = bounded_retry_after(get_header("retry-after") or get_header("Retry-After"))
            if seconds is not None:
                return seconds
    return None


def is_model_unavailable_error(exc: BaseException) -> bool:
    """True when the provider refused the model itself, as no longer served on this account.

    A request cannot cause it and a retry cannot cure it, so the model is one an
    operator should stop offering. Recognized by how the provider's own message
    opens, read from the error body where the SDK kept one; a refusal worded
    otherwise is not one.
    """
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
    """True when a 4xx is the provider saying "this account is out of money".

    Providers disagree on the status for account billing exhaustion. Anthropic
    returns a 400 ``invalid_request_error`` carrying "Your credit balance is too
    low to access the Anthropic API"; OpenAI has a 400 "billing hard limit
    reached"; DeepSeek uses 402 "Insufficient Balance". A 400 normally means the
    request itself is malformed, so these would otherwise be reported to the
    caller as "check the model name and parameters" and, worse, skip failover on
    the assumption that every provider would reject the same request. The
    account balance is per-provider, so the next attempt in the route can very
    plausibly succeed.

    A 402 is always a billing error: HTTP defines it as payment required, even
    when a provider SDK discards the response reason and body. The 400/422 probe
    stays deliberately narrow so error reports do not falsely label malformed
    requests as account billing exhaustion.
    """
    _kind, status_code = upstream_exception_shape(exc)
    if status_code == 402:
        return True
    if status_code not in _BILLING_MESSAGE_CANDIDATE_STATUS_CODES:
        return False
    message = upstream_error_message(exc).lower()
    return any(probe in message for probe in _BILLING_MESSAGE_PROBES)


def is_retry_futile(exc: BaseException) -> bool:
    """Whether resending the same request cannot change how ``exc`` ends it.

    True for an exhausted provider account (:func:`is_provider_billing_error`),
    which no retry within seconds tops up, and for a local fault: an exception
    the code making the call raised with no upstream signal anywhere behind it,
    such as a ``KeyError`` in a provider adapter's message conversion before the
    request left. A timeout, a dropped connection, an upstream 5xx or 429, and a
    stream the provider cut short are transient, and so is any failure this
    cannot place, so those stay retryable.
    """
    if is_provider_billing_error(exc):
        return True
    links = list(_causal_chain(exc))
    if any(_carries_upstream_signal(link) for link in links):
        return False
    return any(isinstance(link, _LOCAL_FAULTS) for link in links)


def is_upstream_connect_failure(exc: BaseException) -> bool:
    """Whether the connection to the provider was never opened, as opposed to dropped once open."""
    return any(isinstance(link, (httpx.ConnectError, httpx2.ConnectError)) for link in _causal_chain(exc))


def is_upstream_stream_interrupted(exc: BaseException) -> bool:
    """Whether a provider's stream ended before it finished.

    It ended without the chunk that completes it, or the connection carrying it
    was cut, which httpx reports as a protocol error (a chunked body cut short)
    or a network error. A connection that never opened carried no stream.
    """
    if is_upstream_connect_failure(exc):
        return False
    if is_incomplete_stream_error(exc):
        return True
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
    """Whether a provider SDK raised ``exc`` for an error the provider itself sent.

    A provider that fails once its stream is open reports it as an error event
    on a stream that opened with a 200. The OpenAI SDK raises that as a bare
    ``APIError``, Anthropic's as an ``APIStatusError`` carrying the 200, and
    botocore as an ``EventStreamError``. None carries an error status, so
    :func:`upstream_exception_shape` cannot see them.
    """
    return any(
        isinstance(link, (_OpenAIAPIError, _AnthropicAPIError, EventStreamError))
        for link in upstream_exception_chain(exc)
    )


def is_provider_cut(exc: BaseException) -> bool:
    """Whether a stream failed because the provider ended it, not because of a fault of the gateway's own.

    A dropped or incomplete stream, a mid-stream timeout, and a failure the provider reports with an HTTP
    status, in an error event or through any-llm. An error that is none of these (a bug while formatting a
    chunk, a guardrail, a database failure) is the gateway's own. So is a bare ``TimeoutError`` or a database
    error: a provider's timeout reaches here wrapped by its HTTP client or SDK, while those two are what the
    gateway's own ``asyncio.timeout`` and its connection pool raise, and the shape checks below would
    otherwise read them as the provider's.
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
    """``exc`` and every exception behind it, through any-llm's wrapper and Python's own chaining."""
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
    """Whether ``exc`` came from talking to the provider, and so may not recur."""
    if isinstance(exc, (IncompleteStreamError, OSError, httpx.HTTPError, httpx2.HTTPError)):
        return True
    return upstream_exception_shape(exc) != (None, None)
