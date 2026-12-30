"""A profile an organization mandated through its own definition runs in this process as an
``InProcessGuardrail``; others are POSTed to ``/validate``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx

from gateway.models.guardrails import GuardrailConfig
from gateway.services.providers import OwnedEndpointTransport
from gateway.services.tool_usage import TOOL_ERROR_SENTINEL
from gateway.services.url_safety import UnsafeURLError, validate_mcp_url
from gateway.services.web_retrieval_network import (
    ContentDecodingError,
    NetworkDeadline,
    NetworkDeadlineExceeded,
    read_capped_decoded_body,
)
from gateway.types.traces import is_identifier

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 30.0

GuardrailEvent = Literal["before_model", "after_tool", "before_tool", "after_model"]
"""Where a guardrail runs: on what the model is about to read, a tool result, a tool call, or the answer."""

ToolExecutor = Literal["client", "gateway"]


@dataclass(frozen=True)
class GuardrailTarget:
    """``before_model`` flags refuse the request; an ``after_tool`` flag withholds that result so
    the agent can carry on without it.
    """

    event: GuardrailEvent
    text: str
    tool: str | None = None
    executor: ToolExecutor = "client"


def withheld_tool_result(profile: str, *, unchecked: bool = False) -> str:
    """The same words for the same profile every time, so a resent original gets an identical
    replacement and the provider's prompt cache keeps matching.
    """
    why = "could not be checked by" if unchecked else "was flagged by"
    return (
        f"{TOOL_ERROR_SENTINEL} This tool result was withheld by Otari: it {why} the {profile!r} guardrail. "
        "Continue without it, or tell the user it was withheld."
    )


UnavailableReason = str
"""Why a guardrail could not run, in words safe to send back to the caller.

``not_configured`` means no guardrails service was named for the profile.
``http_<status>`` means the service answered ``/validate`` with that error
status. ``evaluation_failed`` covers every other failure, and the log holds
the detail.
"""

GuardrailStatus = Literal["evaluated", "inconclusive", "unavailable"]

_MAX_CATEGORIES = 8
_MAX_CATEGORY_LENGTH = 64


def reported_categories(raw: object) -> tuple[str, ...]:
    """Categories come from a vendor or a service the caller chose, so only short identifier-shaped
    names are kept, each once, and at most a few.
    """
    if not isinstance(raw, list | tuple):
        return ()
    kept: list[str] = []
    for item in raw:
        name = item.get("name") if isinstance(item, dict) and item.get("triggered") is True else item
        if isinstance(name, str) and len(name) <= _MAX_CATEGORY_LENGTH and is_identifier(name) and name not in kept:
            kept.append(name)
            if len(kept) == _MAX_CATEGORIES:
                break
    return tuple(kept)


def readable_score(raw: object) -> float | None:
    """NaN, infinities, strings and bools are dropped since the score reaches a client-parsed body
    and header; numbers are read as float.
    """
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    try:
        score = float(raw)
    except OverflowError:
        return None
    return score if math.isfinite(score) else None


def _unevaluated_detail(profile: str) -> str:
    return f"guardrail profile {profile!r} could not be evaluated"


def _not_configured_detail(profile: str, *, mandated: bool) -> str:
    """Worded for whoever can fix it: a caller who named the profile can change the request; one
    under a mandate cannot, nor reach deployment settings.
    """
    if mandated:
        return (
            f"guardrail profile {profile!r} is required for this request, but no guardrails service is "
            "configured for it, so the request was refused. An administrator of your organization or of "
            "this deployment has to configure it."
        )
    return (
        f"guardrail profile {profile!r} was requested in block mode, but no guardrails service is "
        "configured for it, so the request was refused. Name a guardrails service with `url` on the "
        "guardrail entry, or remove the entry. A guardrail your organization defined from the catalog "
        "runs only through an organization mandate."
    )


class GuardrailsNotReachableError(RuntimeError):
    """``str(exc)`` is for the log; ``public_detail`` deliberately omits the endpoint, which may be
    an organization's, and never quotes what it sent back.
    """

    def __init__(
        self,
        message: str,
        *,
        public_detail: str | None = None,
        reason: UnavailableReason = "evaluation_failed",
    ) -> None:
        super().__init__(message)
        self.public_detail = public_detail if public_detail is not None else message
        self.reason: UnavailableReason = reason
        self.profile: str | None = None


@dataclass
class GuardrailResult:
    profile: str
    mode: str
    valid: bool | None
    explanation: object | None = None
    score: object | None = None
    unavailable: UnavailableReason | None = None
    """Set when the check could not run and the request was served anyway."""
    categories: tuple[str, ...] = ()
    """What fired, as :func:`reported_categories` keeps it. Empty when the guardrail names nothing."""

    @property
    def status(self) -> GuardrailStatus:
        if self.unavailable is not None:
            return "unavailable"
        return "inconclusive" if self.valid is None else "evaluated"

    @property
    def flagged(self) -> bool:
        """``valid is None`` is no verdict rather than a flag; ``on_unavailable`` decides whether
        the request goes on.
        """
        return self.valid is False


@dataclass
class GuardrailVerdict:
    results: list[GuardrailResult] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(r.flagged and r.mode == "block" for r in self.results)

    @property
    def flagged(self) -> list[GuardrailResult]:
        return [r for r in self.results if r.flagged]


class InProcessVerdict(Protocol):
    """Read-only properties rather than attributes, so a frozen value type satisfies this by shape."""

    @property
    def valid(self) -> bool: ...

    @property
    def explanation(self) -> str | None: ...

    @property
    def score(self) -> float | None: ...

    @property
    def categories(self) -> tuple[str, ...]: ...


class InProcessGuardrail(Protocol):
    """Declared by shape so this module knows nothing of the builder; ``check`` answers or raises,
    so it shares ``mode``/``on_unavailable`` handling.
    """

    async def check(self, prompt: str, /, **validate_kwargs: Any) -> InProcessVerdict: ...


# A verdict is a few kilobytes, so an answer past this from the endpoint an entry names is refused.
_MAX_VALIDATE_RESPONSE_BYTES = 1024 * 1024


def _tenant_endpoint_client() -> httpx.AsyncClient:
    """Public addresses only, no redirects, as for every tenant-chosen destination; the operator's
    ``default_url`` may be a local sidecar.
    """
    return httpx.AsyncClient(transport=OwnedEndpointTransport(), timeout=_DEFAULT_TIMEOUT_S, follow_redirects=False)


async def _validate_one(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    cfg: GuardrailConfig,
    input_text: str,
    credential: str | None = None,
) -> GuardrailResult:
    payload: dict[str, object] = {"profile": cfg.profile, "input_text": input_text}
    if cfg.validate_kwargs:
        payload["validate_kwargs"] = cfg.validate_kwargs
    # The credential goes in the header, not the body, since ``/validate`` forbids unknown body
    # fields; never logged.
    headers = {"Authorization": f"Bearer {credential}"} if credential else {}
    # The bounded reader decompresses gzip and deflate only, and httpx asks for zstd as well.
    headers["Accept-Encoding"] = "gzip, deflate"
    deadline = NetworkDeadline(_DEFAULT_TIMEOUT_S)

    async def answer() -> bytes:
        # Streamed, so the answer is decompressed and counted as it arrives rather than buffered whole.
        request = client.build_request("POST", f"{base_url}/validate", json=payload, headers=headers)
        response = await client.send(request, stream=True)
        try:
            response.raise_for_status()
            body = await read_capped_decoded_body(response, deadline=deadline, max_bytes=_MAX_VALIDATE_RESPONSE_BYTES)
            if body.truncated:
                raise GuardrailsNotReachableError(
                    f"guardrail profile {cfg.profile!r} answered with more than {_MAX_VALIDATE_RESPONSE_BYTES} bytes",
                    public_detail=_unevaluated_detail(cfg.profile),
                )
            return body.content
        finally:
            await response.aclose()

    try:
        # Sending and reading share one deadline, so an answer slow to start counts too.
        content = await deadline.run(answer)
    except NetworkDeadlineExceeded as exc:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} failed against {base_url}: no answer within {_DEFAULT_TIMEOUT_S:g}s",
            public_detail=_unevaluated_detail(cfg.profile),
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} failed against {base_url}: HTTP {exc.response.status_code}",
            public_detail=_unevaluated_detail(cfg.profile),
            reason=f"http_{exc.response.status_code}",
        ) from exc
    except ContentDecodingError as exc:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} failed against {base_url}: {exc}",
            public_detail=_unevaluated_detail(cfg.profile),
        ) from exc
    except (httpx.ProtocolError, httpx.DecodingError) as exc:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} failed against {base_url}: {type(exc).__name__}",
            public_detail=_unevaluated_detail(cfg.profile),
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} failed against {base_url}: {exc}",
            public_detail=_unevaluated_detail(cfg.profile),
        ) from exc
    try:
        result = json.loads(content)["result"]
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} returned no readable 'result': {type(exc).__name__}",
            public_detail=_unevaluated_detail(cfg.profile),
        ) from exc

    if isinstance(result, list):
        result = result[0] if result else {}
    if not isinstance(result, dict):
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} returned an unexpected result shape: {type(result).__name__}",
            public_detail=_unevaluated_detail(cfg.profile),
        )

    # A missing or non-boolean ``valid`` is malformed and raises so mode handling applies; an
    # explicit ``valid: null`` is inconclusive.
    if "valid" not in result:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} returned no 'valid' field",
            public_detail=_unevaluated_detail(cfg.profile),
        )
    valid = result["valid"]
    if valid is not None and not isinstance(valid, bool):
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} returned a non-boolean 'valid': {type(valid).__name__}",
            public_detail=_unevaluated_detail(cfg.profile),
        )

    return GuardrailResult(
        profile=cfg.profile,
        mode=cfg.mode,
        valid=valid,
        explanation=result.get("explanation"),
        score=readable_score(result.get("score")),
        categories=reported_categories(result.get("categories")),
    )


async def _check_in_process(
    guardrail: InProcessGuardrail | None,
    *,
    cfg: GuardrailConfig,
    input_text: str,
) -> GuardrailResult:
    """``None`` is unevaluable: falling through to the remote service, which has never heard of the
    profile, would let a fail-open entry serve unchecked.
    """
    if guardrail is None:
        raise GuardrailsNotReachableError(
            f"guardrail profile {cfg.profile!r} names a definition this worker does not hold",
            public_detail=_unevaluated_detail(cfg.profile),
        )
    try:
        verdict = await guardrail.check(input_text, **cfg.validate_kwargs)
    except GuardrailsNotReachableError as exc:
        # The message names the definition and error type; the public detail names neither, so this
        # end adds the profile.
        raise GuardrailsNotReachableError(str(exc), public_detail=_unevaluated_detail(cfg.profile)) from exc
    return GuardrailResult(
        profile=cfg.profile,
        mode=cfg.mode,
        valid=verdict.valid,
        explanation=verdict.explanation,
        score=readable_score(verdict.score),
        categories=reported_categories(verdict.categories),
    )


def require_base_url(url: str) -> None:
    """The path goes on the end, so a query string or fragment would swallow it and the service
    would be called at the wrong path.
    """
    if "?" in url or "#" in url:
        msg = "guardrail URL is a base that '/validate' is added to, so it cannot carry a query string or a fragment"
        raise UnsafeURLError(msg)


async def _check_url(url: str, *, has_credential: bool) -> None:
    require_base_url(url)
    await validate_mcp_url(url, has_authorization_token=has_credential)


async def check_guardrail_urls(
    guardrails: list[GuardrailConfig],
    *,
    credentials: Mapping[str, str] | None = None,
    mandated: Collection[str] | None = None,
) -> dict[str, UnsafeURLError]:
    """A caller's failing URL raises as a malformed request; a mandated entry's is returned so the
    profile is treated as unevaluable.
    """
    credentials = credentials or {}
    mandated = frozenset(mandated or ())
    unsafe: dict[str, UnsafeURLError] = {}
    checked = [(g.profile, g.url) for g in guardrails if g.url is not None]
    outcomes = await asyncio.gather(
        *(_check_url(url, has_credential=bool(credentials.get(profile))) for profile, url in checked),
        return_exceptions=True,
    )
    for (profile, _), outcome in zip(checked, outcomes, strict=True):
        if not isinstance(outcome, BaseException):
            continue
        if not isinstance(outcome, UnsafeURLError) or profile not in mandated:
            raise outcome
        unsafe[profile] = outcome
    return unsafe


async def run_input_guardrails(
    guardrails: list[GuardrailConfig],
    input_text: str,
    *,
    default_url: str | None,
    credentials: Mapping[str, str] | None = None,
    mandated: Collection[str] | None = None,
    in_process: Mapping[str, InProcessGuardrail | None] | None = None,
    allow_no_verdict: bool = False,
    unsafe: Mapping[str, UnsafeURLError] | None = None,
) -> GuardrailVerdict:
    """``mandated`` decides what a bad URL means: a caller's is a malformed request, a mandated
    entry's is an unevaluable guardrail.
    """
    # A caller's own bad URL rejects the request; a mandated entry's stored URL makes the guardrail
    # unevaluable and follows ``mode``/``on_unavailable``.
    credentials = credentials or {}
    in_process = in_process or {}
    mandated_profiles = frozenset(mandated or ())
    if unsafe is None:
        unsafe = await check_guardrail_urls(guardrails, credentials=credentials, mandated=mandated)

    if not guardrails:
        return GuardrailVerdict()

    results: list[GuardrailResult] = []
    async with contextlib.AsyncExitStack() as clients:
        operator_client = await clients.enter_async_context(httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT_S))
        tenant_client = operator_client
        if any(cfg.url for cfg in guardrails):
            tenant_client = await clients.enter_async_context(_tenant_endpoint_client())
        for cfg in guardrails:
            fails_closed = cfg.mode == "block" and cfg.on_unavailable == "block"
            base_url = (cfg.url or default_url or "").rstrip("/")
            try:
                if (unsafe_url := unsafe.get(cfg.profile)) is not None:
                    raise GuardrailsNotReachableError(
                        f"guardrail profile {cfg.profile!r} names an endpoint that failed the "
                        f"safety check: {unsafe_url}",
                        public_detail=_unevaluated_detail(cfg.profile),
                    )
                if cfg.profile in in_process:
                    result = await _check_in_process(in_process[cfg.profile], cfg=cfg, input_text=input_text)
                elif not base_url:
                    raise GuardrailsNotReachableError(
                        f"guardrail profile {cfg.profile!r} has no guardrails service: set "
                        "OTARI_GUARDRAILS_URL, or give the entry a `url`",
                        public_detail=_not_configured_detail(cfg.profile, mandated=cfg.profile in mandated_profiles),
                        reason="not_configured",
                    )
                else:
                    result = await _validate_one(
                        tenant_client if cfg.url else operator_client,
                        base_url=base_url,
                        cfg=cfg,
                        input_text=input_text,
                        credential=credentials.get(cfg.profile),
                    )
            except GuardrailsNotReachableError as exc:
                if fails_closed:
                    exc.profile = cfg.profile
                    raise  # fail closed: an enforcing guardrail must not be skipped
                # This line is the only record that a mandated check did not run, since this arm
                # serves the request.
                logger.warning(
                    "guardrail %r could not be evaluated (mode=%s on_unavailable=%s); failing open: %s",
                    cfg.profile,
                    cfg.mode,
                    cfg.on_unavailable,
                    exc,
                )
                results.append(
                    GuardrailResult(
                        profile=cfg.profile,
                        mode=cfg.mode,
                        valid=None,
                        explanation="guardrail service unavailable",
                        unavailable=exc.reason,
                    )
                )
                continue
            if result.valid is None and fails_closed and not allow_no_verdict:
                no_verdict = GuardrailsNotReachableError(
                    f"guardrail profile {cfg.profile!r} returned no verdict",
                    public_detail=_unevaluated_detail(cfg.profile),
                )
                no_verdict.profile = cfg.profile
                raise no_verdict
            if result.flagged:
                logger.info(
                    "guardrail flagged input: profile=%s mode=%s score=%s",
                    result.profile,
                    result.mode,
                    result.score,
                )
            results.append(result)

    return GuardrailVerdict(results=results)


# A client resends every tool result on each agent-loop request, so caching verdicts makes a repeat
# a lookup rather than a vendor call.
_VERDICT_CACHE_SIZE = 4096
_VERDICT_CACHE_TTL_S = 3600.0


@dataclass(frozen=True)
class _CachedVerdict:
    valid: bool | None
    explanation: object | None
    score: object | None
    categories: tuple[str, ...]
    expires_at: float


_verdicts: OrderedDict[tuple[str, str], _CachedVerdict] = OrderedDict()


def check_identity(
    cfg: GuardrailConfig,
    *,
    base_url: str,
    credential: str | None,
    in_process: Mapping[str, InProcessGuardrail | None],
) -> str | None:
    """Two organizations share a remote verdict only when profile, endpoint, credential and
    arguments all match.
    """
    if cfg.profile in in_process:
        identity = getattr(in_process[cfg.profile], "identity", None)
        return None if identity is None else json.dumps([identity, cfg.validate_kwargs], sort_keys=True, default=str)
    if not base_url:
        return None
    secret = hashlib.sha256((credential or "").encode()).hexdigest()
    return json.dumps([cfg.profile, base_url, secret, cfg.validate_kwargs], sort_keys=True, default=str)


def cached_result(identity: str, text: str, cfg: GuardrailConfig) -> GuardrailResult | None:
    key = (identity, hashlib.sha256(text.encode()).hexdigest())
    entry = _verdicts.get(key)
    if entry is None:
        return None
    if entry.expires_at <= time.monotonic():
        del _verdicts[key]
        return None
    _verdicts.move_to_end(key)
    return GuardrailResult(
        profile=cfg.profile,
        mode=cfg.mode,
        valid=entry.valid,
        explanation=entry.explanation,
        score=entry.score,
        categories=entry.categories,
    )


def remember_result(identity: str, text: str, result: GuardrailResult) -> None:
    if result.status != "evaluated":
        return
    key = (identity, hashlib.sha256(text.encode()).hexdigest())
    _verdicts[key] = _CachedVerdict(
        valid=result.valid,
        explanation=result.explanation,
        score=result.score,
        categories=result.categories,
        expires_at=time.monotonic() + _VERDICT_CACHE_TTL_S,
    )
    _verdicts.move_to_end(key)
    while len(_verdicts) > _VERDICT_CACHE_SIZE:
        _verdicts.popitem(last=False)


def clear_verdict_cache() -> None:
    _verdicts.clear()
