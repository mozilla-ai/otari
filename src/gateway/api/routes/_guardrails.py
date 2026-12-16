from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, Response, status

from gateway.api.routes._guardrail_targets import AnswerPart, RequestTarget
from gateway.api.routes._helpers import GUARDRAILS_RESULT_HEADER
from gateway.core.env import otari_env
from gateway.core.error_codes import (
    GUARDRAIL_NOT_CONFIGURED,
    GUARDRAIL_UNAVAILABLE,
    GUARDRAIL_VIOLATION,
    error_headers,
)
from gateway.exceptions.guardrails_exceptions import AnswerRefused
from gateway.log_config import logger
from gateway.models.guardrails import GuardrailConfig, GuardrailDirection
from gateway.services.guardrails import (
    GuardrailResult,
    GuardrailsNotReachableError,
    GuardrailTarget,
    GuardrailVerdict,
    InProcessGuardrail,
    cached_result,
    check_guardrail_urls,
    check_identity,
    readable_score,
    remember_result,
    run_input_guardrails,
    withheld_tool_result,
)
from gateway.services.tool_usage import TOOL_ERROR_SENTINEL
from gateway.services.url_safety import UnsafeURLError

if TYPE_CHECKING:
    from gateway.core.config import GatewayConfig
    from gateway.services.traces import RequestTrace


_CONCURRENT_CHECKS = 8


def _refusal(message: str, results: Sequence[GuardrailResult]) -> dict[str, Any]:
    return {
        "message": message,
        "code": GUARDRAIL_VIOLATION,
        "guardrails": [
            {
                "profile": r.profile,
                "explanation": r.explanation,
                "score": readable_score(r.score),
                "categories": list(r.categories),
            }
            for r in results
        ],
    }


def _skipped_call(profile: str, *, unchecked: bool = False) -> str:
    why = "could not be checked by" if unchecked else "was flagged by"
    return (
        f"{TOOL_ERROR_SENTINEL} Otari did not run this tool call: it {why} the {profile!r} guardrail. "
        "Continue without it, or tell the user the call was refused."
    )


@dataclass
class _Content:
    target: GuardrailTarget
    new: bool
    reads: GuardrailDirection
    withhold: Callable[[str], None] | None = None
    withheld: bool = False
    refusals: list[GuardrailResult] = field(default_factory=list)

    @property
    def reported(self) -> bool:
        return self.new or self.withheld


def deployment_guardrails_url(config: GatewayConfig | None) -> str | None:
    return (config.guardrails_url if config is not None else None) or otari_env("GUARDRAILS_URL") or None


class RequestGuardrails:
    """A mandated entry whose URL fails its safety check is unevaluable (its mode governs), not the
    caller's 400.
    """

    def __init__(
        self,
        guardrails: list[GuardrailConfig] | None,
        *,
        response: Response,
        config: GatewayConfig | None = None,
        credentials: Mapping[str, str] | None = None,
        mandated: Collection[str] | None = None,
        in_process: Mapping[str, InProcessGuardrail | None] | None = None,
        trace: RequestTrace | None = None,
    ) -> None:
        self._guardrails = guardrails or []
        self._response = response
        self._credentials = credentials or {}
        self._mandated = frozenset(mandated or ())
        self._in_process = in_process or {}
        self._trace = trace
        # A dashboard override mutates config, so it hot-applies on the next request.
        self._default_url = deployment_guardrails_url(config)
        self._unsafe: Mapping[str, UnsafeURLError] | None = None
        self._reported: list[GuardrailResult] = []
        self._withheld: dict[str, int] = {}

    def _entries(self, reads: GuardrailDirection) -> list[GuardrailConfig]:
        return [g for g in self._guardrails if reads in g.on]

    def _reads(self, *directions: GuardrailDirection) -> bool:
        return any(direction in g.on for g in self._guardrails for direction in directions)

    @property
    def reads_request(self) -> bool:
        return self._reads("input", "tool_results")

    @property
    def guards_tools(self) -> bool:
        return self._reads("tool_calls", "tool_results")

    @property
    def reads_answer(self) -> bool:
        return self._reads("output", "tool_calls")

    async def admit(self, targets: Sequence[RequestTarget]) -> None:
        """Guardrail error bodies name the profile and never the endpoint, which goes to the log
        instead.
        """
        if not self._guardrails:
            return
        try:
            self._unsafe = await check_guardrail_urls(
                self._guardrails, credentials=self._credentials, mandated=self._mandated
            )
        except UnsafeURLError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        contents = [
            _Content(
                target=t.target,
                new=t.new,
                reads="tool_results" if t.target.event == "after_tool" else "input",
                withhold=t.withhold,
            )
            for t in targets
        ]
        await self._run(contents)
        refused = [r for c in contents if c.target.event == "before_model" for r in c.refusals]
        if refused:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=_refusal("Request blocked by guardrail policy.", refused),
                headers=error_headers(GUARDRAIL_VIOLATION),
            )
        self._write_header()

    async def before_tool_call(self, tool: str, arguments: dict[str, Any]) -> str | None:
        if not self._reads("tool_calls"):
            return None
        target = GuardrailTarget("before_tool", json.dumps(arguments), tool=tool, executor="gateway")
        content = _Content(target=target, new=True, reads="tool_calls")
        try:
            await self._run([content])
        except _Unchecked as unchecked:
            self._count_withheld(unchecked.profile)
            self._write_header()
            return _skipped_call(unchecked.profile, unchecked=True)
        if content.refusals:
            self._count_withheld(content.refusals[0].profile)
        self._write_header()
        return _skipped_call(content.refusals[0].profile) if content.refusals else None

    async def after_tool_call(self, tool: str, text: str) -> str:
        """A `[tool error]` result is read too, since an MCP server's own error text follows that
        prefix.
        """
        if not self._reads("tool_results") or not text:
            return text
        kept: list[str] = []
        content = _Content(
            target=GuardrailTarget("after_tool", text, tool=tool, executor="gateway"),
            new=True,
            reads="tool_results",
            withhold=kept.append,
        )
        await self._run([content])
        self._write_header()
        return kept[-1] if kept else text

    async def finish_answer(self, parts: Sequence[AnswerPart]) -> None:
        contents = [
            _Content(
                target=GuardrailTarget("before_tool" if p.kind == "tool_call" else "after_model", p.text, tool=p.tool),
                new=True,
                reads="tool_calls" if p.kind == "tool_call" else "output",
            )
            for p in parts
        ]
        try:
            await self._run(contents)
        except _Unchecked as unchecked:
            self._write_header()
            raise AnswerRefused(
                _refusal(
                    f"The answer could not be checked by the {unchecked.profile!r} guardrail.",
                    [GuardrailResult(profile=unchecked.profile, mode="block", valid=None)],
                )
            ) from unchecked.__cause__
        self._write_header()
        refused = [r for c in contents for r in c.refusals]
        if refused:
            raise AnswerRefused(_refusal("Answer blocked by guardrail policy.", refused))

    async def _run(self, contents: list[_Content]) -> None:
        reading = [c for c in contents if self._entries(c.reads)]
        slots = asyncio.Semaphore(_CONCURRENT_CHECKS)

        async def verdict(content: _Content) -> GuardrailVerdict:
            async with slots:
                return await self._verdict(content.target.text, self._entries(content.reads))

        started = datetime.now(UTC)
        outcomes = await asyncio.gather(*(verdict(c) for c in reading), return_exceptions=True)
        ended = datetime.now(UTC)
        for outcome in outcomes:
            if isinstance(outcome, BaseException) and not isinstance(outcome, GuardrailsNotReachableError):
                raise outcome
        for content, outcome in zip(reading, outcomes, strict=True):
            if isinstance(outcome, GuardrailsNotReachableError):
                self._unchecked(content, outcome, started, ended)
                continue
            assert isinstance(outcome, GuardrailVerdict)
            blocking = [r for r in outcome.results if r.flagged and r.mode == "block"]
            if blocking and content.withhold is not None:
                self._withhold(content, content.withhold, blocking[0].profile)
            elif blocking:
                content.refusals += blocking
            if content.reported:
                self._report(outcome.results, content, started, ended)

    def _unchecked(
        self, content: _Content, exc: GuardrailsNotReachableError, started: datetime, ended: datetime
    ) -> None:
        profile = exc.profile or "guardrail"
        mode = next((g.mode for g in self._guardrails if g.profile == profile), "block")
        self._reported.append(GuardrailResult(profile=profile, mode=mode, valid=None, unavailable=exc.reason))
        self._record_span(profile, mode, None, content, started, ended, withheld=content.withhold is not None)
        if content.withhold is not None:
            logger.warning("guardrail check on a tool result could not be evaluated; withholding it: %s", exc)
            self._withhold(content, content.withhold, profile, unchecked=True)
            return
        # The endpoint goes to the log only: an organization's guardrail endpoint is not the
        # caller's to see.
        logger.warning("guardrail check could not be evaluated: %s", exc)
        if content.target.event == "before_model":
            # An error response does not carry the injected response's headers, so the summary goes
            # on the exception.
            headers = {GUARDRAILS_RESULT_HEADER: self._header_value()}
            if exc.reason == "not_configured":
                # Not a 5xx, since clients retry one and no retry configures a service; still a
                # refusal, as an enforcing check never gets skipped.
                raise HTTPException(
                    status_code=status.HTTP_424_FAILED_DEPENDENCY,
                    detail=exc.public_detail,
                    headers=headers | error_headers(GUARDRAIL_NOT_CONFIGURED),
                ) from exc
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=exc.public_detail,
                headers=headers | error_headers(GUARDRAIL_UNAVAILABLE),
            ) from exc
        raise _Unchecked(profile) from exc

    async def _verdict(self, text: str, entries: list[GuardrailConfig]) -> GuardrailVerdict:
        if not entries:
            return GuardrailVerdict()
        kept: list[GuardrailResult] = []
        ask: list[GuardrailConfig] = []
        identities: dict[str, str] = {}
        for cfg in entries:
            identity = check_identity(
                cfg,
                base_url=(cfg.url or self._default_url or "").rstrip("/"),
                credential=self._credentials.get(cfg.profile),
                in_process=self._in_process,
            )
            hit = cached_result(identity, text, cfg) if identity is not None else None
            if hit is not None:
                kept.append(hit)
                continue
            ask.append(cfg)
            if identity is not None:
                identities[cfg.profile] = identity
        fresh = GuardrailVerdict()
        if ask:
            fresh = await run_input_guardrails(
                ask,
                text,
                default_url=self._default_url,
                credentials=self._credentials,
                mandated=self._mandated,
                in_process=self._in_process,
                unsafe=self._unsafe,
            )
        for result in fresh.results:
            if (identity := identities.get(result.profile)) is not None:
                remember_result(identity, text, result)
        order = {cfg.profile: i for i, cfg in enumerate(entries)}
        return GuardrailVerdict(results=sorted([*kept, *fresh.results], key=lambda r: order.get(r.profile, len(order))))

    def _withhold(
        self, content: _Content, withhold: Callable[[str], None], profile: str, *, unchecked: bool = False
    ) -> None:
        withhold(withheld_tool_result(profile, unchecked=unchecked))
        content.withheld = True
        self._count_withheld(profile)

    def _count_withheld(self, profile: str) -> None:
        self._withheld[profile] = self._withheld.get(profile, 0) + 1

    def _report(
        self, results: Sequence[GuardrailResult], content: _Content, started: datetime, ended: datetime
    ) -> None:
        for result in results:
            self._reported.append(result)
            self._record_span(
                result.profile,
                result.mode,
                result.valid,
                content,
                started,
                ended,
                withheld=content.withheld and result.flagged,
                categories=result.categories,
            )

    def _record_span(
        self,
        profile: str,
        mode: str,
        valid: bool | None,
        content: _Content,
        started: datetime,
        ended: datetime,
        *,
        withheld: bool = False,
        categories: tuple[str, ...] = (),
    ) -> None:
        if self._trace is not None:
            self._trace.record_guardrail(
                profile=profile,
                mode=mode,
                valid=valid,
                started=started,
                ended=ended,
                event=content.target.event,
                tool=content.target.tool,
                withheld=withheld,
                categories=categories,
            )

    def _write_header(self) -> None:
        if self._reported:
            self._response.headers[GUARDRAILS_RESULT_HEADER] = self._header_value()

    def _header_value(self) -> str:
        # Kept compact and free of the freeform `explanation` to avoid oversized or non-ASCII
        # headers.
        return json.dumps(
            [
                _summary(result, withheld=self._withheld.get(result.profile, 0))
                for result in _per_profile(self._reported)
            ],
            separators=(",", ":"),
        )


class _Unchecked(Exception):
    def __init__(self, profile: str) -> None:
        super().__init__(profile)
        self.profile = profile


def _severity(result: GuardrailResult) -> int:
    if result.flagged:
        return 3
    if result.status == "unavailable":
        return 2
    return 1 if result.status == "inconclusive" else 0


def _per_profile(results: list[GuardrailResult]) -> list[GuardrailResult]:
    chosen: dict[str, GuardrailResult] = {}
    for result in results:
        current = chosen.get(result.profile)
        if current is None or _severity(result) > _severity(current):
            chosen[result.profile] = result
    return list(chosen.values())


def _summary(result: GuardrailResult, *, withheld: int = 0) -> dict[str, object]:
    summary: dict[str, object] = {
        "profile": result.profile,
        "mode": result.mode,
        "valid": result.valid,
        "score": readable_score(result.score),
        "status": result.status,
    }
    if result.unavailable is not None:
        summary["reason"] = result.unavailable
    if result.categories:
        summary["categories"] = list(result.categories)
    if withheld:
        summary["withheld"] = withheld
    return summary
