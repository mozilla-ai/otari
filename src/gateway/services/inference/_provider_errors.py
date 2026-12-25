"""A rejection of the caller's request carries the provider's redacted message; a deployment fault
gets a fixed wording.
"""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

from any_llm.exceptions import AnyLLMError, ContextLengthExceededError, InvalidRequestError, UnsupportedParameterError
from any_llm.types.completion import CompletionParams
from any_llm.types.messages import MessagesParams
from any_llm.types.responses import ResponsesParams
from fastapi import HTTPException, status
from mcp.shared.exceptions import MCPError

from gateway.core.database import DATABASE_ERRORS
from gateway.core.error_codes import (
    CONTEXT_LENGTH_EXCEEDED,
    PROVIDER_CREDENTIAL_REJECTED,
    PROVIDER_ERROR,
    PROVIDER_STREAM_INTERRUPTED,
    REQUEST_TOO_LARGE,
    STRUCTURED_OUTPUT_FAILED,
    UNSUPPORTED_CONTENT,
    UNSUPPORTED_PARAMETER,
    UPSTREAM_RATE_LIMITED,
    error_code_of,
    error_headers,
)
from gateway.core.error_details import ProviderDetail
from gateway.core.provider_params import SENSITIVE_PARAM_FIELDS
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.services._tool_loop import MaxToolIterationsExceeded
from gateway.services.inference._upstream_errors import (
    EMPTY_COMPLETION_DETAIL,
    is_empty_completion,
    is_provider_billing_error,
    is_provider_credential_rejection,
    is_provider_reported_error,
    is_upstream_connect_failure,
    is_upstream_request_fault,
    is_upstream_stream_interrupted,
    upstream_body_messages,
    upstream_error_message,
    upstream_error_tag,
    upstream_exception_chain,
    upstream_exception_shape,
    upstream_retry_after,
)
from gateway.services.provider_kwargs import missing_credential
from gateway.services.upstream_redaction import redacted_upstream_detail
from gateway.streaming import IncompleteStreamError, is_incomplete_stream_error


class ProviderErrorMapping(NamedTuple):
    status_code: int
    detail: str


_MISTRAL_TEMPERATURE_ERROR = "temperature is controlled by reasoning_effort for this model; omit it or use 1.0."


_UNEXPECTED_KWARG = re.compile(r"unexpected keyword argument '([^']+)'")

# Derived from any-llm's *Params minus SENSITIVE_PARAM_FIELDS, so a name the request schema refuses
# is never caller-fault.
_FORWARDED_PARAMS: frozenset[str] = frozenset(
    (set(CompletionParams.model_fields) | set(MessagesParams.model_fields) | set(ResponsesParams.model_fields))
    - SENSITIVE_PARAM_FIELDS
)

# Each is a provider's wording seen in a real response; each names images and says they are refused.
_IMAGE_REJECTION_PROBES: tuple[str, ...] = (
    "image content is not supported",  # cohere
    "unsupported chatmessagecontent type: image_url",  # fireworks
)

# Groq's code for a generation that did not match the requested schema.
_STRUCTURED_OUTPUT_FAILURE_TAGS = frozenset({"json_validate_failed"})

# Groq's message points at ``failed_generation``, a body field Otari does not relay.
_FAILED_GENERATION_POINTER = re.compile(r"\s*See 'failed_generation'[^.]*\.?")


def _error_response(exc: BaseException) -> Mapping[str, object]:
    response = getattr(exc, "response", None)
    error = response.get("Error") if isinstance(response, Mapping) else None
    return error if isinstance(error, Mapping) else {}


def _carried_message(exc: BaseException) -> str | None:
    message = getattr(exc, "message", None)
    if not isinstance(message, str):
        message = _error_response(exc).get("Message")
    return message if isinstance(message, str) else None


def _upstream_message_detail(exc: BaseException, fallback: str) -> str:
    """An error body parsed onto the exception is read first: the exception's message and string
    form wrap it in a status prefix, dict repr or headers.
    """
    body_messages = upstream_body_messages(exc)
    if body_messages is not None:
        for body_message in body_messages:
            if detail := redacted_upstream_detail(body_message, ""):
                return detail
        return fallback
    wrapper_message: str | None = None
    for candidate in upstream_exception_chain(exc):
        message = _carried_message(candidate)
        if message is None:
            continue
        if getattr(candidate, "original_exception", None) is not None:
            wrapper_message = wrapper_message or message
        elif detail := redacted_upstream_detail(message, ""):
            return detail
    if wrapper_message is not None and (detail := redacted_upstream_detail(wrapper_message, "")):
        return detail
    return redacted_upstream_detail(upstream_error_message(exc), fallback)


def _is_unsupported_feature_error(exc: BaseException) -> bool:
    unsupported_types = (NotImplementedError, UnsupportedParameterError)
    return any(isinstance(candidate, unsupported_types) for candidate in upstream_exception_chain(exc))


def _unsupported_feature_detail(exc: BaseException) -> str:
    for candidate in upstream_exception_chain(exc):
        if isinstance(candidate, UnsupportedParameterError):
            # AnyLLMError.__str__ prefixes the provider to message; feeding both through
            # upstream_error_message would repeat the reason.
            return redacted_upstream_detail(candidate.message, ProviderDetail.BAD_REQUEST)
    return _upstream_message_detail(exc, ProviderDetail.BAD_REQUEST)


def _rejected_param(exc: BaseException, request_params: Collection[str] = _FORWARDED_PARAMS) -> str | None:
    """An unexpected-keyword TypeError blames the caller only for a name a request body can carry,
    and never from a constructor (client_args).
    """
    for candidate in upstream_exception_chain(exc):
        if not isinstance(candidate, TypeError):
            continue
        message = str(candidate)
        if "__init__" in message:
            continue
        match = _UNEXPECTED_KWARG.search(message)
        if match and match.group(1) in request_params:
            return match.group(1)
    return None


def _provider_rejected_param_detail(param: str) -> str:
    return f"The provider serving this model does not accept the '{param}' parameter"


def _is_image_input_rejection(exc: BaseException) -> bool:
    _kind, status_code = upstream_exception_shape(exc)
    if status_code not in (None, 400, 422):
        return False
    message = upstream_error_message(exc).lower()
    return any(probe in message for probe in _IMAGE_REJECTION_PROBES)


def _unsupported_image_detail(model: str | None = None) -> str:
    subject = f"The model '{model}'" if model else "The model serving this request"
    return (
        f"{subject} does not accept image content. "
        "Remove the image parts, or send the request to a model that accepts images."
    )


def _is_account_quota_error(exc: BaseException) -> bool:
    return any(
        _error_response(current).get("Code") == "ServiceQuotaExceededException"
        for current in upstream_exception_chain(exc)
    )


def _is_context_length_error(exc: BaseException) -> bool:
    return any(isinstance(current, ContextLengthExceededError) for current in upstream_exception_chain(exc))


def _is_structured_output_failure(exc: BaseException) -> bool:
    return upstream_error_tag(exc) in _STRUCTURED_OUTPUT_FAILURE_TAGS


def _structured_output_failed_detail(exc: BaseException) -> str:
    detail = _upstream_message_detail(exc, ProviderDetail.BAD_REQUEST)
    return _FAILED_GENERATION_POINTER.sub("", detail).strip() or ProviderDetail.BAD_REQUEST


def _is_upstream_failure(exc: BaseException) -> bool:
    if (
        isinstance(exc, IncompleteStreamError)
        or upstream_exception_shape(exc) != (None, None)
        or is_upstream_stream_interrupted(exc)
        or is_provider_reported_error(exc)
    ):
        return True
    return any(isinstance(current, AnyLLMError) for current in upstream_exception_chain(exc))


def _provider_failure_cause(exc: BaseException) -> str | None:
    if is_incomplete_stream_error(exc):
        return ProviderDetail.STREAM_INTERRUPTED
    kind, status_code = upstream_exception_shape(exc)
    if status_code is not None:
        return f"The provider failed the request with HTTP {status_code}"
    if kind == "conn_err":
        if is_upstream_connect_failure(exc):
            return "The gateway could not connect to the provider"
        return "The provider closed the connection before answering"
    if kind == "timeout":
        return "The provider did not answer in time"
    return None


def _unsupported_parameter_name(exc: BaseException) -> str | None:
    for candidate in upstream_exception_chain(exc):
        if isinstance(candidate, UnsupportedParameterError):
            return candidate.parameter_name
    return None


def _classify_provider_error(
    exc: BaseException, *, request_params: Collection[str] = _FORWARDED_PARAMS, model: str | None = None
) -> ProviderErrorMapping | None:
    """Returns None when the failure carries no signal; provider 5xx and connection errors are left
    to the generic 502.
    """
    missing = missing_credential(exc)
    if missing is not None:
        return ProviderErrorMapping(missing.status_code, missing.detail)
    if is_empty_completion(exc):
        return ProviderErrorMapping(status.HTTP_502_BAD_GATEWAY, EMPTY_COMPLETION_DETAIL)
    kind, status_code = upstream_exception_shape(exc)
    if kind == "timeout":
        return ProviderErrorMapping(status.HTTP_504_GATEWAY_TIMEOUT, ProviderDetail.TIMEOUT)
    # any-llm raises UnsupportedParameterError or NotImplementedError, neither with an HTTP status,
    # so the type is the whole signal.
    if _is_unsupported_feature_error(exc):
        return ProviderErrorMapping(status.HTTP_400_BAD_REQUEST, _unsupported_feature_detail(exc))
    if (param := _rejected_param(exc, request_params)) is not None:
        return ProviderErrorMapping(status.HTTP_400_BAD_REQUEST, _provider_rejected_param_detail(param))
    if _is_image_input_rejection(exc):
        return ProviderErrorMapping(status.HTTP_400_BAD_REQUEST, _unsupported_image_detail(model))
    if status_code is None:
        # A status-less InvalidRequestError means the provider rejected the request shape; a chain
        # that carries a status keeps its fixed detail.
        if any(isinstance(candidate, InvalidRequestError) for candidate in upstream_exception_chain(exc)):
            return ProviderErrorMapping(
                status.HTTP_400_BAD_REQUEST, _upstream_message_detail(exc, ProviderDetail.BAD_REQUEST)
            )
        return None
    # Billing exhaustion is a gateway-side fault, so it is a 502 and never a client 400, even where
    # the provider answers 400 or 422.
    if is_provider_billing_error(exc):
        return ProviderErrorMapping(status.HTTP_502_BAD_GATEWAY, ProviderDetail.BILLING)
    # An account quota is the operator's limit, like billing, even where the provider answers 400.
    if _is_account_quota_error(exc):
        return ProviderErrorMapping(status.HTTP_502_BAD_GATEWAY, ProviderDetail.ACCOUNT_QUOTA)
    if status_code == 400 and _is_structured_output_failure(exc):
        return ProviderErrorMapping(status.HTTP_400_BAD_REQUEST, _structured_output_failed_detail(exc))
    # OpenAI answers some request faults with a 403 (logprobs on a model without them), which the
    # caller must fix.
    if status_code in (400, 422) or is_upstream_request_fault(exc):
        return ProviderErrorMapping(
            status.HTTP_400_BAD_REQUEST, _upstream_message_detail(exc, ProviderDetail.BAD_REQUEST)
        )
    if status_code == 404:
        return ProviderErrorMapping(
            status.HTTP_404_NOT_FOUND, _upstream_message_detail(exc, ProviderDetail.MODEL_NOT_FOUND)
        )
    # A rejected gateway credential is a gateway-config fault, never a client 401/403 nor a 5xx,
    # since no retry makes the key valid.
    if is_provider_credential_rejection(exc):
        return ProviderErrorMapping(status.HTTP_424_FAILED_DEPENDENCY, ProviderDetail.CREDENTIALS)
    # The upstream Retry-After is dropped: the (status, detail) pair cannot carry it and a streaming
    # failure has flushed headers.
    if status_code == 429:
        return ProviderErrorMapping(
            status.HTTP_429_TOO_MANY_REQUESTS, _upstream_message_detail(exc, ProviderDetail.RATE_LIMITED)
        )
    # A 413 fails the same way on every retry; the provider's sentence tells the caller how far to
    # shrink it.
    if status_code == 413:
        return ProviderErrorMapping(
            status.HTTP_413_CONTENT_TOO_LARGE, _upstream_message_detail(exc, ProviderDetail.REQUEST_TOO_LARGE)
        )
    return None


def _provider_error_headers(exc: BaseException, status_code: int) -> dict[str, str] | None:
    """Headers are restricted to 429: on a fixed-detail 502 they would describe the gateway's own
    upstream account.
    """
    if status_code == status.HTTP_400_BAD_REQUEST and _is_context_length_error(exc):
        return error_headers(CONTEXT_LENGTH_EXCEEDED)
    if status_code == status.HTTP_400_BAD_REQUEST and _is_image_input_rejection(exc):
        return error_headers(UNSUPPORTED_CONTENT)
    if status_code == status.HTTP_400_BAD_REQUEST and _is_structured_output_failure(exc):
        return error_headers(STRUCTURED_OUTPUT_FAILED)
    if status_code == status.HTTP_400_BAD_REQUEST and _unsupported_parameter_name(exc) is not None:
        return error_headers(UNSUPPORTED_PARAMETER)
    if status_code == status.HTTP_413_CONTENT_TOO_LARGE and upstream_exception_shape(exc)[1] == 413:
        return error_headers(REQUEST_TOO_LARGE)
    missing = missing_credential(exc)
    if missing is not None and status_code == missing.status_code:
        return error_headers(missing.code)
    if status_code == status.HTTP_424_FAILED_DEPENDENCY and is_provider_credential_rejection(exc):
        return error_headers(PROVIDER_CREDENTIAL_REJECTED)
    if status_code == status.HTTP_502_BAD_GATEWAY and is_empty_completion(exc):
        return error_headers(PROVIDER_ERROR)
    if status_code != status.HTTP_429_TOO_MANY_REQUESTS:
        return None
    headers = error_headers(UPSTREAM_RATE_LIMITED)
    retry_after = upstream_retry_after(exc)
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return headers


def _refusal_code(
    exc: BaseException, *, request_params: Collection[str] = _FORWARDED_PARAMS, model: str | None = None
) -> str | None:
    """Read by the stream error events, which go out after the headers that would otherwise carry
    it.
    """
    if isinstance(exc, HTTPException):
        return error_code_of(exc.headers)
    mapping = _classify_provider_error(exc, request_params=request_params, model=model)
    if mapping is None:
        return None
    return error_code_of(_provider_error_headers(exc, mapping.status_code))


def _stream_error_code(
    exc: BaseException, *, request_params: Collection[str] = _FORWARDED_PARAMS, model: str | None = None
) -> str | None:
    code = _refusal_code(exc, request_params=request_params, model=model)
    if code is not None or isinstance(exc, HTTPException):
        return code
    if is_upstream_stream_interrupted(exc):
        return PROVIDER_STREAM_INTERRUPTED
    if (
        _is_upstream_failure(exc)
        or _classify_provider_error(exc, request_params=request_params, model=model) is not None
    ):
        return PROVIDER_ERROR
    return None


@dataclass(frozen=True, slots=True)
class UpstreamFailure:
    """Every member that classifies reads both fields, so the HTTP error, usage row and stream event
    cannot describe one failure differently.
    """

    exc: BaseException
    request_params: Collection[str] = _FORWARDED_PARAMS
    model: str | None = None

    @property
    def mapping(self) -> ProviderErrorMapping | None:
        return _classify_provider_error(self.exc, request_params=self.request_params, model=self.model)

    @property
    def headers(self) -> dict[str, str] | None:
        mapping = self.mapping
        if mapping is None:
            return None
        return _provider_error_headers(self.exc, mapping.status_code)

    def unclassified_detail(self, fallback: str = ProviderDetail.ERROR) -> str:
        """Names no host, message or body, since those are the deployment's own topology."""
        return _provider_failure_cause(self.exc) or fallback

    @property
    def logged_status(self) -> int:
        """The log keeps an upstream 401/403 though the caller sees 424, so the share of errors from
        misconfiguration stays answerable.
        """
        if isinstance(self.exc, MaxToolIterationsExceeded):
            # Otari's own limit carries no upstream status, so it would otherwise read as a provider
            # outage (502).
            return status.HTTP_422_UNPROCESSABLE_CONTENT
        if isinstance(self.exc, AnswerRefused):
            return self.exc.status_code
        # Checked before the wrapper's status: a wrapper can carry a 500 around a credential any-llm
        # never found.
        missing = missing_credential(self.exc)
        if missing is not None:
            return missing.status_code
        _kind, status_code = upstream_exception_shape(self.exc)
        if status_code is not None:
            return status_code
        mapping = self.mapping
        return mapping.status_code if mapping is not None else status.HTTP_502_BAD_GATEWAY

    @property
    def is_external(self) -> bool:
        if isinstance(self.exc, HTTPException) or any(
            isinstance(current, DATABASE_ERRORS) for current in upstream_exception_chain(self.exc)
        ):
            return False
        if _is_upstream_failure(self.exc) or self.mapping is not None:
            return True
        return any(isinstance(current, MCPError) for current in upstream_exception_chain(self.exc))

    @property
    def logged_message(self) -> str:
        """Raw upstream text: a caller that persists or returns it must redact it first, since it
        may name the deployment's topology.
        """
        if _is_image_input_rejection(self.exc):
            return _unsupported_image_detail()
        # Workspace members can read usage rows. Only lift fixed diagnostics out of SDK bodies,
        # since provider prose can include unmarked excerpts from the caller's prompt.
        if self.logged_status == 400 and _MISTRAL_TEMPERATURE_ERROR in (upstream_body_messages(self.exc) or ()):
            return _MISTRAL_TEMPERATURE_ERROR
        return str(self.exc)

    @property
    def error_code(self) -> str | None:
        return _refusal_code(self.exc, request_params=self.request_params, model=self.model)

    @property
    def stream_code(self) -> str | None:
        return _stream_error_code(self.exc, request_params=self.request_params, model=self.model)

    @property
    def stream_message(self) -> str | None:
        if isinstance(self.exc, AnswerRefused):
            return str(cast("dict[str, Any]", self.exc.detail)["message"])
        if isinstance(self.exc, HTTPException):
            return None
        mapping = self.mapping
        if mapping is not None:
            return mapping.detail
        if is_upstream_stream_interrupted(self.exc):
            return ProviderDetail.STREAM_INTERRUPTED
        return _provider_failure_cause(self.exc)

    @property
    def unsupported_parameter_name(self) -> str | None:
        return _unsupported_parameter_name(self.exc)
