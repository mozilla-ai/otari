"""The budget is reserved and settled once per request by the caller, not per attempt, since
settling here would double-charge a chain.
"""

from __future__ import annotations

import asyncio
import errno
import math
import os
import ssl
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from fastapi import HTTPException, status

from gateway.api.routes._attempt_metrics import record_abandoned_attempt
from gateway.api.routes._helpers import with_retry_hint
from gateway.core.error_codes import (
    ALL_CANDIDATES_REJECTED,
    CONTEXT_LENGTH_EXCEEDED,
    INSUFFICIENT_FUNDS,
    PROVIDER_CREDENTIAL_REJECTED,
    REQUEST_TOO_LARGE,
    STRUCTURED_OUTPUT_FAILED,
    UNSUPPORTED_CONTENT,
    UNSUPPORTED_PARAMETER,
    error_code_of,
    error_headers,
)
from gateway.core.error_details import ProviderDetail
from gateway.log_config import logger
from gateway.services.inference import (
    UpstreamFailure,
    is_empty_completion,
    is_model_unavailable_error,
    is_provider_billing_error,
    is_provider_credential_rejection,
    is_provider_reported_error,
    upstream_exception_shape,
)
from gateway.services.mcp_loop import MaxToolIterationsExceeded
from gateway.services.provider_kwargs import (
    missing_credential,
    no_candidate_configured_detail,
)
from gateway.services.sandbox_backend import SandboxNotReachableError
from gateway.services.web_retrieval_network import PinnedTransportError
from gateway.types.attempt import Attempt

T = TypeVar("T")

ALL_ATTEMPTS_FAILED_DETAIL = "All upstream providers failed"
ALL_ATTEMPTS_TIMED_OUT_DETAIL = "All upstream providers timed out"
# Fixed text: an empty plan is a gateway bug and the message must not describe internals to the
# caller.
EMPTY_PLAN_DETAIL = "Routing produced no candidate to try"
LOCKED_IN_DETAIL = (
    "The routing policy's backups were not tried: a gateway-run tool had already run on this model, "
    "and a tool loop cannot move to another provider."
)


def _transport_detail(exc: BaseException) -> str | None:
    if isinstance(exc, PinnedTransportError):
        return str(exc)
    if isinstance(exc, ssl.SSLError):
        # Set only on OpenSSL's own error path.
        reason = getattr(exc, "reason", None)
        return reason if isinstance(reason, str) else None
    if isinstance(exc, OSError) and isinstance(exc.errno, int):
        # The text comes from the errno, not ``strerror``, which any caller can set.
        name = errno.errorcode.get(exc.errno)
        return f"{name} {os.strerror(exc.errno)}" if name else f"errno {exc.errno}"
    return None


def failure_cause(exc: BaseException) -> str:
    """A provider's error text can echo the request, so the exception is named by its type plus only
    the transport details _transport_detail allows.
    """
    current = exc
    seen = {id(current)}
    while True:
        context = None if current.__suppress_context__ else current.__context__
        parent = getattr(current, "original_exception", None) or current.__cause__ or context
        if not isinstance(parent, BaseException) or id(parent) in seen:
            break
        seen.add(id(parent))
        current = parent
    detail = _transport_detail(current)
    return f"{type(current).__name__}: {detail}" if detail else type(current).__name__


def provider_failure_http_exc(
    exc: BaseException,
    *,
    fallback_detail: str,
) -> HTTPException:
    failure = UpstreamFailure(exc)
    mapping = failure.mapping
    if mapping is not None:
        return HTTPException(
            status_code=mapping.status_code,
            detail=mapping.detail,
            headers=with_retry_hint(exc, mapping.status_code, failure.headers),
        )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=failure.unclassified_detail(fallback_detail),
        headers=with_retry_hint(exc, status.HTTP_502_BAD_GATEWAY, None),
    )


def _provider_answers(errors: Sequence[BaseException]) -> list[HTTPException]:
    return [provider_failure_http_exc(error, fallback_detail="") for error in errors]


def _shared_answer_code(answers: Sequence[HTTPException]) -> str | None:
    codes = {error_code_of(answer.headers) for answer in answers}
    return codes.pop() if len(codes) == 1 else None


def _shared_answer_detail(answers: Sequence[HTTPException], fallback: str | None = None) -> str | None:
    reasons = {answer.detail for answer in answers}
    return reasons.pop() if len(reasons) == 1 else fallback


def _timeout_detail(failures: Sequence[AttemptFailure]) -> str:
    earlier = [failure.error for failure in failures[:-1]]
    timed_out = sum(1 for error in earlier if upstream_exception_shape(error)[0] == "timeout")
    if timed_out == len(earlier):
        return ALL_ATTEMPTS_TIMED_OUT_DETAIL
    refused = sum(1 for error in earlier if _refused_the_request(error))
    other = len(earlier) - refused - timed_out
    noun = "candidate" if len(earlier) == 1 else "candidates"
    kinds = [
        (count, text)
        for count, text in (
            (refused, "refused the request"),
            (timed_out, "timed out"),
            (other, "failed for another reason"),
        )
        if count
    ]
    if len(kinds) == 1:
        return f"The last candidate timed out; the {len(earlier)} earlier {noun} {kinds[0][1]}."
    parts = [f"{count} {text}" for count, text in kinds]
    listed = f"{', '.join(parts[:-1])} and {parts[-1]}"
    return f"The last candidate timed out; of the {len(earlier)} earlier {noun}, {listed}."


def _refused_the_request(exc: BaseException) -> bool:
    answer = provider_failure_http_exc(exc, fallback_detail="")
    if answer.status_code not in (status.HTTP_400_BAD_REQUEST, status.HTTP_413_CONTENT_TOO_LARGE):
        return False
    return error_code_of(answer.headers) != STRUCTURED_OUTPUT_FAILED


def all_attempts_rejected_detail(tried: int, reason: str | None = None) -> str:
    if reason is None:
        return f"No model accepted the request ({tried} attempts). Check the request parameters."
    return f"No model accepted the request ({tried} attempts): {reason}"


def prompt_too_long_for_every_attempt_detail(tried: int) -> str:
    return f"The prompt is too long for every model tried ({tried} attempts)."


def request_too_large_for_every_attempt_detail(tried: int) -> str:
    return f"The request is too large for every model tried ({tried} attempts)."


def refused_or_unavailable_detail(refused: int, tried: int, reason: str | None) -> str:
    counted = f"{refused} rejected it, {tried - refused} had no working account or did not know the model"
    ending = "Check the request parameters." if reason is None else f"The rejection: {reason}"
    return f"No model accepted the request ({tried} attempts: {counted}). {ending}"


def no_attempt_accepts_images_detail(tried: int) -> str:
    return f"None of the models tried accepts image content ({tried} attempts)."


def structured_output_failed_for_every_attempt_detail(tried: int) -> str:
    return f"None of the models tried produced output matching the requested schema ({tried} attempts)."


def no_attempt_accepts_parameters_detail(parameters: Sequence[str], tried: int) -> str:
    return f"None of the models tried accepts {', '.join(parameters)} ({tried} attempts)."


def no_attempt_served_detail(tried: int) -> str:
    return f"No model could serve the request ({tried} attempts)."


def no_credential_accepted_detail(tried: int) -> str:
    return f"No provider accepted the gateway's credentials for this request ({tried} attempts)."


def get_shared_rejection(errors: Sequence[BaseException]) -> HTTPException | None:
    """One provider's message does not explain why the whole plan failed, so the detail is the
    gateway's, except a 400 every attempt worded alike.
    """
    if len(errors) < 2:
        return None
    missing = [entry for entry in map(missing_credential, errors) if entry is not None]
    if len(missing) == len(errors):
        return HTTPException(
            status_code=missing[0].status_code,
            detail=no_candidate_configured_detail(missing),
            headers=error_headers(missing[0].code),
        )
    rejected = sum(1 for error in errors if is_provider_credential_rejection(error))
    if rejected and rejected + len(missing) == len(errors):
        return HTTPException(
            status_code=status.HTTP_424_FAILED_DEPENDENCY,
            detail=no_credential_accepted_detail(len(errors)),
            headers=error_headers(PROVIDER_CREDENTIAL_REJECTED),
        )
    answers = _provider_answers(errors)
    statuses = {answer.status_code for answer in answers}
    if statuses == {status.HTTP_404_NOT_FOUND}:
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=no_attempt_served_detail(len(errors)))
    if statuses == {status.HTTP_413_CONTENT_TOO_LARGE}:
        return HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=request_too_large_for_every_attempt_detail(len(errors)),
            headers=error_headers(REQUEST_TOO_LARGE),
        )
    if statuses != {status.HTTP_400_BAD_REQUEST}:
        return None
    code = _shared_answer_code(answers)
    if code == CONTEXT_LENGTH_EXCEEDED:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=prompt_too_long_for_every_attempt_detail(len(errors)),
            headers=error_headers(CONTEXT_LENGTH_EXCEEDED),
        )
    if code == UNSUPPORTED_CONTENT:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=no_attempt_accepts_images_detail(len(errors)),
            headers=error_headers(UNSUPPORTED_CONTENT),
        )
    if code == STRUCTURED_OUTPUT_FAILED:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=structured_output_failed_for_every_attempt_detail(len(errors)),
            headers=error_headers(STRUCTURED_OUTPUT_FAILED),
        )
    if code == UNSUPPORTED_PARAMETER:
        parameters = (UpstreamFailure(error).unsupported_parameter_name for error in errors)
        named = {name for name in parameters if name is not None}
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=no_attempt_accepts_parameters_detail(sorted(named), len(errors)),
            headers=error_headers(UNSUPPORTED_PARAMETER),
        )
    # Some 400s are the gateway's fault (a provider rejecting a model ID it does not serve), but the
    # status cannot tell them apart.
    shared = _shared_answer_detail(answers)
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=all_attempts_rejected_detail(len(errors), None if shared == ProviderDetail.BAD_REQUEST else shared),
        headers=error_headers(ALL_CANDIDATES_REJECTED),
    )


def get_lasting_refusal(errors: Sequence[BaseException]) -> HTTPException | None:
    """Clients send a 502 again, so it is kept for a plan where some candidate may serve the next try."""
    refusals = [error for error in errors if _refused_the_request(error) and not is_model_unavailable_error(error)]
    others = [error for error in errors if error not in refusals]
    if not refusals or not all(_fails_until_the_operator_acts(error) for error in others):
        return None
    answers = _provider_answers(refusals)
    code = _shared_answer_code(answers)
    shared = _shared_answer_detail(answers, _reason_for_code(code, refusals))
    reason = None if shared == ProviderDetail.BAD_REQUEST else shared
    return HTTPException(
        status_code=answers[0].status_code if code is not None else status.HTTP_400_BAD_REQUEST,
        detail=refused_or_unavailable_detail(len(refusals), len(errors), reason)
        if others
        else all_attempts_rejected_detail(len(errors), reason),
        headers=error_headers(code or ALL_CANDIDATES_REJECTED),
    )


def _reason_for_code(code: str | None, refusals: Sequence[BaseException]) -> str | None:
    if code == CONTEXT_LENGTH_EXCEEDED:
        return "The prompt is too long."
    if code == REQUEST_TOO_LARGE:
        return "The request is too large."
    if code == UNSUPPORTED_CONTENT:
        return "Image content is not accepted."
    if code == UNSUPPORTED_PARAMETER:
        named = {UpstreamFailure(error).unsupported_parameter_name for error in refusals} - {None}
        return f"Not accepted: {', '.join(sorted(name for name in named if name))}."
    return None


def _fails_until_the_operator_acts(exc: BaseException) -> bool:
    return (
        missing_credential(exc) is not None
        or is_provider_credential_rejection(exc)
        or is_provider_billing_error(exc)
        or is_model_unavailable_error(exc)
        or upstream_exception_shape(exc)[1] == status.HTTP_404_NOT_FOUND
    )


def _may_pass(refusal: HTTPException) -> bool:
    if refusal.status_code == status.HTTP_429_TOO_MANY_REQUESTS or refusal.status_code >= 500:
        return True
    # A spend ceiling that resets is a 403 saying when.
    return any(name.lower() == "retry-after" for name in refusal.headers or {})


PrepareKwargs = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]

DropAdmission = Callable[[bool], Awaitable[None]]
AdmitAttempt = Callable[[Attempt], Awaitable[DropAdmission | None]]


class CandidateCannotServe(Exception):
    def __init__(self, refusal: HTTPException) -> None:
        super().__init__(refusal.detail)
        self.refusal = refusal


@dataclass(frozen=True)
class AttemptFailure:
    position: int
    instance: str
    model: str
    error_class: str
    error: BaseException = field(repr=False)


def classify_local_attempt_error(exc: BaseException) -> tuple[bool, str]:
    if missing_credential(exc) is not None:
        return True, "missing_credential"
    if is_empty_completion(exc):
        return True, "empty_completion"

    kind, status_code = upstream_exception_shape(exc)
    if kind is not None:
        return True, kind

    if isinstance(status_code, int):
        if is_provider_billing_error(exc):
            return True, f"http_{status_code}_billing"
        return True, f"http_{status_code}"

    # A refusal any-llm raises before the provider assigns a status is the provider's answer, so it
    # does not raise the exhaustion log to an error.
    failure = UpstreamFailure(exc)
    if failure.mapping is not None:
        return True, error_code_of(failure.headers) or "invalid_request"

    # A provider failing after its stream opened reports an event on a 200, which the SDK raises
    # with no status; it is still the provider's answer.
    if is_provider_reported_error(exc):
        return True, "provider_reported"

    return True, "unknown"


def _soonest_refusal(refusals: Sequence[tuple[Attempt, HTTPException]]) -> tuple[Attempt, HTTPException]:

    def _retry_after(entry: tuple[Attempt, HTTPException]) -> float:
        value = (entry[1].headers or {}).get("Retry-After")
        try:
            return float(value) if value is not None else math.inf
        except ValueError:
            return math.inf

    return min(reversed(refusals), key=_retry_after)


def _refusal_to_answer(refusals: Sequence[tuple[Attempt, HTTPException]]) -> tuple[Attempt, HTTPException]:
    """Insufficient funds refuses the organization rather than a candidate, so a walk refused at
    every candidate names the first.
    """
    if all(error_code_of(refusal.headers) == INSUFFICIENT_FUNDS for _, refusal in refusals):
        return refusals[0]
    return _soonest_refusal(refusals)


async def walk_attempts(
    *,
    attempts: Sequence[Attempt],
    base_request_fields: dict[str, Any],
    run_attempt: Callable[[Attempt, dict[str, Any], Callable[[], None]], Awaitable[T]],
    max_tool_iterations: int,
    policy_name: str | None = None,
    classify_error: Callable[[BaseException], tuple[bool, str]] = classify_local_attempt_error,
    build_kwargs: Callable[[Attempt, dict[str, Any]], dict[str, Any]] | None = None,
    credential_attempt: Callable[[Attempt], Awaitable[Attempt]] | None = None,
    prepare_kwargs: PrepareKwargs | None = None,
    admit_attempt: AdmitAttempt | None = None,
    on_absorbed: Callable[[Attempt, BaseException, int], Awaitable[None]] | None = None,
    on_skipped: Callable[[Attempt, HTTPException], Awaitable[None]] | None = None,
    on_terminal: Callable[[Attempt], None] | None = None,
) -> tuple[Attempt, T]:
    """After lock-in a failure ends the request, since tool-call ids and reasoning blocks cannot be
    replayed on another provider.
    """
    if not attempts:
        logger.error("Attempt plan was empty policy=%s", policy_name)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=EMPTY_PLAN_DETAIL)

    make_kwargs = build_kwargs or (lambda attempt, fields: attempt.call_kwargs(fields))
    failures: list[AttemptFailure] = []
    last_exc: BaseException | None = None
    cannot_serve: CandidateCannotServe | None = None
    refusals: list[tuple[Attempt, HTTPException]] = []
    unabsorbed: tuple[Attempt, BaseException] | None = None
    unrecorded_skips: list[tuple[Attempt, HTTPException]] = []
    last_failed: Attempt | None = None

    for index, planned in enumerate(attempts):
        attempt = planned
        locked_in = False
        drop_admission: DropAdmission | None = None
        sent = False

        def _mark_locked_in(_attempt: Attempt = attempt) -> None:
            nonlocal locked_in
            locked_in = True
            logger.info(
                "Tool-loop lock-in policy=%s position=%d instance=%s model=%s",
                policy_name,
                _attempt.position,
                _attempt.instance,
                _attempt.model,
            )

        try:
            if credential_attempt is not None:
                attempt = await credential_attempt(attempt)
            call_kwargs = make_kwargs(attempt, base_request_fields)
            if admit_attempt is not None:
                drop_admission = await admit_attempt(attempt)
            if prepare_kwargs is not None:
                call_kwargs = await prepare_kwargs(attempt.instance, call_kwargs)
            if unabsorbed is not None and on_absorbed is not None:
                await on_absorbed(*unabsorbed, len(attempts))
            unabsorbed = None
            if on_skipped is not None:
                for skipped, refusal in unrecorded_skips:
                    await on_skipped(skipped, refusal)
            unrecorded_skips = []
            sent = True
            result = await run_attempt(attempt, call_kwargs, _mark_locked_in)
        except CandidateCannotServe as exc:
            logger.info(
                "Candidate cannot serve the request policy=%s position=%d instance=%s model=%s reason=%s",
                policy_name,
                attempt.position,
                attempt.instance,
                attempt.model,
                exc,
            )
            cannot_serve = exc
            refusals.append((attempt, exc.refusal))
            unrecorded_skips.append((attempt, exc.refusal))
            if drop_admission is not None:
                await drop_admission(False)
            continue
        except HTTPException:
            # A refused reservation top-up happened on this candidate; defaulting to the end of the
            # plan would name a provider never called.
            if drop_admission is not None and not locked_in:
                await drop_admission(False)
            if on_terminal is not None:
                on_terminal(attempt)
            raise
        except MaxToolIterationsExceeded as exc:
            logger.warning(
                "Tool loop iteration cap hit policy=%s position=%d cap=%d",
                policy_name,
                attempt.position,
                max_tool_iterations,
            )
            if on_terminal is not None:
                on_terminal(attempt)
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        except SandboxNotReachableError:
            raise
        except asyncio.CancelledError:
            # Cancellation must propagate: classifying it would record an upstream_error against a
            # provider that answered fine.
            raise
        except BaseException as exc:
            retryable, error_class = classify_error(exc)
            logger.warning(
                "Attempt failed policy=%s position=%d instance=%s model=%s error=%s retryable=%s locked_in=%s cause=%s",
                policy_name,
                attempt.position,
                attempt.instance,
                attempt.model,
                error_class,
                retryable,
                locked_in,
                failure_cause(exc),
            )
            last_exc = exc
            last_failed = attempt
            if not locked_in:
                reason = "timeout" if error_class == "timeout" else "upstream_error"
                record_abandoned_attempt(attempt.instance, attempt.model, reason, attempt.position)
            if locked_in or not retryable:
                if on_terminal is not None:
                    on_terminal(attempt)
                terminal = provider_failure_http_exc(exc, fallback_detail="LLM provider error")
                if retryable and index < len(attempts) - 1:
                    terminal.detail = f"{terminal.detail} {LOCKED_IN_DETAIL}"
                raise terminal from exc
            failures.append(AttemptFailure(attempt.position, attempt.instance, attempt.model, error_class, exc))
            unabsorbed = (attempt, exc)
            if drop_admission is not None:
                await drop_admission(sent)
            continue

        if failures:
            logger.info(
                "Attempt succeeded after %d failure(s) policy=%s position=%d instance=%s model=%s",
                len(failures),
                policy_name,
                attempt.position,
                attempt.instance,
                attempt.model,
            )
        return attempt, result

    if cannot_serve is not None and not failures:
        refused_on, refusal = _refusal_to_answer(refusals)
        if on_terminal is not None:
            on_terminal(refused_on)
        raise refusal

    if on_skipped is not None:
        for skipped, refusal in unrecorded_skips:
            await on_skipped(skipped, refusal)

    # Only a failure the classifier could not place may be the gateway's own, so only that logs an
    # error.
    log = logger.error if any(failure.error_class == "unknown" for failure in failures) else logger.warning
    log("All attempts failed policy=%s failures=%s", policy_name, failures)
    if on_terminal is not None:
        on_terminal(last_failed or attempts[-1])
    single = len(failures) <= 1
    if last_exc is not None and upstream_exception_shape(last_exc)[0] == "timeout":
        detail = "LLM provider timeout" if single else _timeout_detail(failures)
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=detail) from last_exc
    if single and last_exc is not None:
        raise provider_failure_http_exc(last_exc, fallback_detail="LLM provider error") from last_exc
    errors = [failure.error for failure in failures]
    if (rejection := get_shared_rejection(errors)) is not None:
        raise rejection from last_exc
    if not any(_may_pass(refusal) for _, refusal in refusals) and (lasting := get_lasting_refusal(errors)) is not None:
        raise lasting from last_exc
    raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=ALL_ATTEMPTS_FAILED_DETAIL) from last_exc
