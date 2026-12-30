"""Every client-supplied string is projected before it is kept, because the storage port refuses
prose and a trace failure must never fail a request.
"""

import functools
import hashlib
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from gateway.log_config import logger
from gateway.services.traces._charge_labels import charge_label_key
from gateway.services.traces._context import ContextWeights
from gateway.services.traces._identity import SessionRef
from gateway.services.traces._native_tools import NativeToolLimits, NativeToolObservation, is_gateway_minted
from gateway.services.traces._turn_content import TurnContent, arguments_of
from gateway.services.traces._turns import TurnFacts
from gateway.types.traces import (
    IDENTIFIER_MAX_LENGTH,
    LIST_SEPARATOR,
    SPAN_CONTENT_MAX_LENGTH,
    SpanRecord,
    TraceWrite,
    is_endpoint,
    is_identifier,
    rate_attributes,
)

_ABSORBED = "absorbed"
_SUCCESS = "success"
_CLIENT = "client"
CLIENT_DISCONNECTED = "client_disconnected"


@dataclass(frozen=True)
class LlmCall:
    attempt_id: str
    ended: datetime
    latency_ms: int | None
    status: str
    status_code: int | None
    model: str | None
    provider: str | None
    input_tokens: int | None
    output_tokens: int | None
    cost: Decimal | None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    policy_name: str | None = None
    selection_reason: str | None = None
    attempt_position: int | None = None
    dispatch_ms: int | None = None
    private_inference: bool = False
    first_choice: str | None = None
    routing_reason: str | None = None
    routing_move: str | None = None
    first_choice_cost: Decimal | None = None
    token_rates: Mapping[str, Decimal] = field(default_factory=dict)
    rates: Mapping[str, float] = field(default_factory=dict)
    """This offering's list rates per million tokens, by meter (``input``, ``output``, ``cache_read``,
    ``cache_write``)."""
    first_choice_rates: Mapping[str, float] = field(default_factory=dict)
    error_code: str | None = None
    error_reason: str | None = None
    stream_cut_by: str | None = None


def identifier_or_none(value: object) -> str | None:
    return value if isinstance(value, str) and is_identifier(value) else None


def _identifier_list(values: tuple[str, ...]) -> str | None:
    """The stored value is capped as a whole, so elements past the cap are left off rather than the
    whole list.
    """
    kept: list[str] = []
    for value in values:
        if identifier_or_none(value) is None:
            continue
        if len(LIST_SEPARATOR.join([*kept, value])) > IDENTIFIER_MAX_LENGTH:
            break
        kept.append(value)
    return LIST_SEPARATOR.join(kept) or None


# Longer than any call id a provider issues; past it the value is not one.
_MAX_CALL_ID_LENGTH = 512
CALL_ID_DIGEST = re.compile(r"tc-[0-9a-f]{32}")


def call_id_digest(workspace_id: uuid.UUID, value: object) -> str | None:
    """A call id is whatever the client chose, even a credential, so every span naming one call
    carries the same digest, salted with the workspace.
    """
    if not isinstance(value, str) or not value or len(value) > _MAX_CALL_ID_LENGTH:
        return None
    return "tc-" + hashlib.sha256(f"{workspace_id}\x00{value}".encode()).hexdigest()[:32]


def client_tool_span_id(call_id: str, position: int) -> str:
    """The result's position in the input goes into the span id: a retried request lands on one
    span, a later call reusing the id gets its own.
    """
    return "call-" + hashlib.sha256(f"{position}:{call_id}".encode()).hexdigest()[:32]


def _never_raises[**P](record: Callable[P, None]) -> Callable[P, None]:

    @functools.wraps(record)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            record(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            trace = args[0]
            if isinstance(trace, RequestTrace):
                trace.dropped += 1
            logger.debug("Trace span not recorded (%s)", type(exc).__name__)

    return guarded


def _clip(content: Mapping[str, str | None]) -> dict[str, str]:
    return {key: value[:SPAN_CONTENT_MAX_LENGTH] for key, value in content.items() if value and value.strip()}


def _span_id() -> str:
    return uuid.uuid4().hex


def _status_class(status_code: int | None) -> str | None:
    return f"status_{status_code}" if status_code is not None else None


@dataclass
class RequestTrace:
    """The step's id is the request's Otari-Request-ID, so two retries with the same history are two
    steps, each with its cost.
    """

    request_id: str
    workspace_id: uuid.UUID
    user_id: str | None
    api_key_id: str | None
    endpoint: str
    started_at: datetime
    max_spans: int
    session: SessionRef | None = None
    harness: str | None = None
    client_language: str | None = None
    client_version: str | None = None
    turn: TurnFacts | None = None
    context: ContextWeights | None = None
    subagent: bool = False
    content: TurnContent | None = None
    content_generation: int | None = None
    keep_tool_output: bool = False
    spans: list[SpanRecord] = field(default_factory=list)
    dropped: int = 0
    _native_pending: dict[str, SpanRecord] = field(default_factory=dict, init=False, repr=False)
    _unsettled: list[Callable[[], None]] = field(default_factory=list, init=False, repr=False)

    @property
    def keeps_content(self) -> bool:
        return self.content_generation is not None

    def native_tool_limits(self) -> NativeToolLimits:
        return NativeToolLimits(
            self.max_spans, keep_input=self.keeps_content, keep_output=self.keeps_content and self.keep_tool_output
        )

    def _tool_content(self, arguments: str | None, result: str | None) -> dict[str, str]:
        if not self.keeps_content:
            return {}
        return _clip({"tool.input": arguments, "tool.output": result if self.keep_tool_output else None})

    def _add(self, span: SpanRecord) -> None:
        if len(self.spans) >= self.max_spans:
            self.dropped += 1
            return
        self.spans.append(span)

    @_never_raises
    def record_llm_call(self, call: LlmCall) -> None:
        """Billing is the authority on cost: an absorbed attempt is an error a later candidate
        recovered, and the final attempt is ok or failed.
        """
        ended = call.ended
        started = ended - timedelta(milliseconds=call.latency_ms) if call.latency_ms is not None else None
        if started is not None and call.dispatch_ms is not None:
            started = min(started + timedelta(milliseconds=call.dispatch_ms), ended)
        if started is not None:
            # Latency is rounded to the millisecond, so a call can read as starting just before its
            # step; the start never passes the call's own end.
            started = max(started, min(self.started_at, ended))
        attributes: dict[str, str | int | float | bool] = {}
        if (policy := identifier_or_none(call.policy_name)) is not None:
            attributes["otari.routing.policy"] = policy
        if (reason := identifier_or_none(call.selection_reason)) is not None:
            attributes["otari.routing.selection_reason"] = reason
        if call.attempt_position is not None:
            attributes["otari.routing.attempt_position"] = call.attempt_position
        if call.status_code is not None:
            attributes["http.response.status_code"] = call.status_code
        if call.private_inference:
            attributes["otari.private_inference"] = True
        if (first_choice := identifier_or_none(call.first_choice)) is not None:
            attributes["otari.routing.first_choice"] = first_choice
        if (routing_reason := identifier_or_none(call.routing_reason)) is not None:
            attributes["otari.routing.reason"] = routing_reason
        if (move := identifier_or_none(call.routing_move)) is not None:
            attributes["otari.routing.move"] = move
        if call.first_choice_cost is not None:
            attributes["otari.routing.first_choice_cost"] = float(call.first_choice_cost)
        attributes.update(rate_attributes(call.token_rates))
        for meter, rate in call.rates.items():
            attributes[f"otari.routing.rate.{meter}"] = rate
        for meter, rate in call.first_choice_rates.items():
            attributes[f"otari.routing.first_choice.rate.{meter}"] = rate
        if (cut_by := identifier_or_none(call.stream_cut_by)) is not None:
            attributes["otari.stream.cut_by"] = cut_by
        # The client stopped waiting: nothing failed, so it is neither an error nor counted as one.
        cancelled = call.status != _SUCCESS and call.stream_cut_by == _CLIENT
        if self.context is not None:
            attributes.update(self.context.attributes())
        self._add(
            SpanRecord(
                span_id=call.attempt_id[:64],
                parent_span_id=self.request_id,
                kind="llm",
                origin="gateway",
                name="chat",
                operation="chat",
                outcome="ok" if call.status == _SUCCESS else "cancelled" if cancelled else "error",
                recovered=call.status == _ABSORBED,
                error_class=None
                if call.status == _SUCCESS
                else CLIENT_DISCONNECTED
                if cancelled
                else (_status_class(call.status_code) or "provider_error"),
                error_code=None if call.status == _SUCCESS else identifier_or_none(call.error_code),
                error_reason=None if call.status == _SUCCESS else identifier_or_none(call.error_reason),
                start_time=started,
                end_time=ended,
                # From the endpoints as stored, which the dispatch offset moved: the same span
                # cannot describe two durations.
                duration_ms=call.latency_ms if started is None else _elapsed_ms(started, ended),
                model=identifier_or_none(call.model),
                provider=identifier_or_none(call.provider),
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                cache_read_tokens=call.cache_read_tokens,
                cache_write_tokens=call.cache_write_tokens,
                reasoning_tokens=call.reasoning_tokens,
                cost_snapshot=call.cost,
                request_id=self.request_id,
                attributes=attributes,
            )
        )

    @_never_raises
    def record_native_tool(self, *, attempt_id: str, observation: NativeToolObservation) -> None:
        """Capture hands off each invocation exactly once."""
        identity = observation.identity
        if is_gateway_minted(identity):
            return
        digest = call_id_digest(self.workspace_id, identity)
        if isinstance(identity, str) and not identity.strip():
            digest = None
        provider = identifier_or_none(observation.provider)
        name = identifier_or_none(observation.tool_name)
        if digest is None or provider is None or name is None or not attempt_id:
            self.dropped += 1
            return
        if observation.outcome not in ("ok", "error", "unknown"):
            self.dropped += 1
            return
        if type(observation.ordinal) is not int or observation.ordinal < 0:
            self.dropped += 1
            return
        span_id = "native-" + hashlib.sha256(f"{attempt_id}\x00{digest}".encode()).hexdigest()[:48]
        if span_id in self._native_pending:
            return
        attributes: dict[str, str | int | float | bool] = {
            "otari.tool.executor": "provider",
            "otari.tool.timing_source": "unavailable",
            "otari.tool.ordinal": observation.ordinal,
        }
        if observation.loop_round is not None:
            if type(observation.loop_round) is not int or observation.loop_round < 0:
                self.dropped += 1
                return
            attributes["otari.tool_loop.round"] = observation.loop_round
        self._native_pending[span_id] = SpanRecord(
            span_id=span_id,
            parent_span_id=attempt_id[:64],
            kind="tool",
            origin="gateway",
            name="execute_tool",
            operation="execute_tool",
            outcome=observation.outcome,
            error_class=(identifier_or_none(observation.error_code) or "tool_error")
            if observation.outcome == "error"
            else None,
            provider=provider,
            tool_name=name,
            tool_type="provider",
            tool_call_id=digest,
            request_id=self.request_id,
            attributes=attributes,
            content=self._tool_content(observation.input, observation.output),
        )
        pending = [span for span in self._native_pending.values() if span.parent_span_id == attempt_id[:64]]
        if len(pending) > self.native_tool_limits().max_observations:
            last = max(pending, key=lambda span: (span.attributes["otari.tool.ordinal"], span.span_id))
            del self._native_pending[last.span_id]
            self.dropped += 1

    def _native_tool_spans(self, *, client_count: int) -> list[SpanRecord]:
        parents = {span.span_id: index for index, span in enumerate(self.spans) if span.kind == "llm"}
        eligible = [span for span in self._native_pending.values() if span.parent_span_id in parents]
        eligible.sort(
            key=lambda span: (parents[span.parent_span_id or ""], span.attributes["otari.tool.ordinal"], span.span_id)
        )
        room = max(0, self.max_spans - len(self.spans) - client_count)
        kept = eligible[:room]
        self.dropped += len(self._native_pending) - len(kept)
        self._native_pending.clear()
        return kept

    @_never_raises
    def record_tool_call(
        self,
        *,
        tool_name: str,
        tool_type: str,
        started: datetime,
        ok: bool,
        arguments: Mapping[str, Any] | None,
        result: str | None = None,
        mcp_server: str | None = None,
        mcp_server_id: str | None = None,
        decided_by: str | None = None,
        refused: bool = False,
        error_type: str | None = None,
        error_status: int | None = None,
        error_provider: str | None = None,
        charge_label: str | None = None,
    ) -> None:
        ended = datetime.now(UTC)
        name = identifier_or_none(tool_name)
        attributes: dict[str, str | int | float | bool] = {}
        if mcp_server is not None and (safe_server := identifier_or_none(mcp_server)) is not None:
            attributes["otari.mcp.server"] = safe_server
        if mcp_server_id is not None:
            attributes["otari.mcp.server_id"] = mcp_server_id
        if decided_by is not None:
            attributes["otari.tool.decision"] = "reject" if refused else "accept"
            attributes["otari.tool.decision_source"] = decided_by
        failed = not ok and not refused
        if failed and error_status is not None:
            attributes["http.response.status_code"] = error_status
        if failed and (provider := identifier_or_none(error_provider)) is not None:
            attributes["otari.tool.provider"] = provider
        if charge_label is not None:
            attributes["otari.tool.charge_label"] = charge_label_key(charge_label)
        self._add(
            SpanRecord(
                span_id=_span_id(),
                parent_span_id=self.request_id,
                kind="tool",
                origin="gateway",
                name=f"execute_tool:{name}" if name and is_identifier(f"execute_tool:{name}") else "execute_tool",
                operation="execute_tool",
                outcome="blocked" if refused else "ok" if ok else "error",
                error_class=(identifier_or_none(error_type) or "tool_error") if failed else None,
                start_time=started,
                end_time=ended,
                duration_ms=_elapsed_ms(started, ended),
                tool_name=name,
                tool_type=identifier_or_none(tool_type),
                request_id=self.request_id,
                content=self._tool_content(arguments_of(arguments) if self.keeps_content else None, result),
                attributes=attributes,
            )
        )

    @_never_raises
    def record_guardrail(
        self,
        *,
        profile: str,
        mode: str,
        valid: bool | None,
        started: datetime,
        ended: datetime,
        event: str | None = None,
        tool: str | None = None,
        withheld: bool = False,
        categories: tuple[str, ...] = (),
    ) -> None:
        attributes: dict[str, str | int | float | bool] = {}
        if (safe_profile := identifier_or_none(profile)) is not None:
            attributes["otari.guardrail.profile"] = safe_profile
        if (safe_mode := identifier_or_none(mode)) is not None:
            attributes["otari.guardrail.mode"] = safe_mode
        if (safe_event := identifier_or_none(event)) is not None:
            attributes["otari.guardrail.event"] = safe_event
        if (safe_tool := identifier_or_none(tool)) is not None:
            attributes["otari.guardrail.tool"] = safe_tool
        if withheld:
            attributes["otari.guardrail.action"] = "withheld"
        if (safe_categories := _identifier_list(categories)) is not None:
            attributes["otari.guardrail.categories"] = safe_categories
        self._add(
            SpanRecord(
                span_id=_span_id(),
                parent_span_id=self.request_id,
                kind="guardrail",
                origin="gateway",
                name="guardrail",
                outcome="ok" if valid else "error",
                error_class=None if valid else ("guardrail_unavailable" if valid is None else "guardrail_flagged"),
                start_time=started,
                end_time=ended,
                duration_ms=_elapsed_ms(started, ended),
                request_id=self.request_id,
                attributes=attributes,
            )
        )

    @_never_raises
    def record_mcp_connect(self, *, server: str, tool_count: int | None, started: datetime, ok: bool) -> None:
        ended = datetime.now(UTC)
        attributes: dict[str, str | int | float | bool] = {}
        if (safe_server := identifier_or_none(server)) is not None:
            attributes["otari.mcp.server"] = safe_server
        if tool_count is not None:
            attributes["otari.mcp.tool_count"] = tool_count
        self._add(
            SpanRecord(
                span_id=_span_id(),
                parent_span_id=self.request_id,
                kind="mcp_connect",
                origin="gateway",
                name="mcp_connect",
                outcome="ok" if ok else "error",
                error_class=None if ok else "mcp_unreachable",
                start_time=started,
                end_time=ended,
                duration_ms=_elapsed_ms(started, ended),
                request_id=self.request_id,
                attributes=attributes,
            )
        )

    def settle_on_finish(self, settle: Callable[[], None]) -> None:
        self._unsettled.append(settle)

    def finish(self, *, status_code: int | None, completed: bool) -> TraceWrite:
        """completed is False when the response was not sent in full, which is an error the client
        saw whatever status line it got.
        """
        for settle in self._unsettled:
            try:
                settle()
            except Exception as exc:  # noqa: BLE001
                self.dropped += 1
                logger.debug("Trace span not recorded (%s)", type(exc).__name__)
        self._unsettled.clear()
        ended = datetime.now(UTC)
        # A stream fails after its 200 is sent, so the status line alone can read as success.
        failed_call = next(
            (span for span in self.spans if span.kind == "llm" and span.outcome == "error" and not span.recovered),
            None,
        )
        ok = completed and status_code is not None and status_code < 400 and failed_call is None
        cancelled = (
            not ok
            and not completed
            and failed_call is None
            and any(span.kind == "llm" and span.outcome == "cancelled" for span in self.spans)
        )
        if ok:
            error_class = None
        elif cancelled:
            error_class = CLIENT_DISCONNECTED
        elif not completed:
            error_class = "incomplete"
        elif failed_call is not None and status_code is not None and status_code < 400:
            error_class = failed_call.error_class or "provider_error"
        else:
            error_class = _status_class(status_code) or "unknown"
        opens_turn = self.turn is not None and self.turn.opens_turn and not self.subagent
        step = SpanRecord(
            span_id=self.request_id,
            kind="step",
            origin="gateway",
            name=self.endpoint if is_endpoint(self.endpoint) else "request",
            opens_turn=opens_turn,
            outcome="ok" if ok else "cancelled" if cancelled else "error",
            error_class=error_class,
            start_time=self.started_at,
            end_time=ended,
            duration_ms=_elapsed_ms(self.started_at, ended),
            request_id=self.request_id,
            attributes={"http.response.status_code": status_code} if status_code is not None else {},
            content=_clip({"prompt": self.content.prompt})
            if self.keeps_content and self.content is not None and opens_turn
            else {},
        )
        client_spans = self._client_tool_spans()
        native_spans = self._native_tool_spans(client_count=len(client_spans))
        return TraceWrite(
            workspace_id=self.workspace_id,
            trace_id=self.session.trace_id(self.workspace_id, self.user_id, self.api_key_id)
            if self.session
            else self.request_id,
            user_id=self.user_id,
            api_key_id=self.api_key_id,
            session_source=self.session.source if self.session else "none",
            harness=self.harness,
            client_language=self.client_language,
            client_version=self.client_version,
            name=self.session.name if self.session else None,
            rename=bool(self.session and self.session.display_name is not None and self.session.name is not None),
            spans=(step, *client_spans, *self.spans, *native_spans),
            # captured_at is when the request came in, so one that outlasts an erasure of its user
            # is not stored.
            captured_at=self.started_at,
            content_generation=self.content_generation,
        )

    def _client_tool_spans(self) -> list[SpanRecord]:
        """Their start is the end of the step that asked for them, left for the read model; a
        retried request answering the same calls adds nothing twice.
        """
        if self.turn is None:
            return []
        room = max(0, self.max_spans - len(self.spans))
        answered = self.turn.answered[:room]
        self.dropped += len(self.turn.answered) - len(answered)
        spans: list[SpanRecord] = []
        held = self.content.calls if self.content is not None else {}
        for call in answered:
            name = identifier_or_none(call.name)
            content = held.get((call.call_id, call.position))
            spans.append(
                SpanRecord(
                    span_id=client_tool_span_id(call.call_id, call.position),
                    kind="tool",
                    origin="gateway",
                    name=f"execute_tool:{name}" if name and is_identifier(f"execute_tool:{name}") else "execute_tool",
                    operation="execute_tool",
                    # The agent reads an error result like any other, so it is no session error.
                    outcome="ok",
                    attributes={"otari.tool.succeeded": False} if call.is_error else {},
                    end_time=self.started_at,
                    tool_name=name,
                    tool_type="client",
                    tool_call_id=call_id_digest(self.workspace_id, call.call_id),
                    request_id=self.request_id,
                    content=self._tool_content(content.arguments, content.result) if content is not None else {},
                )
            )
        return spans


def _elapsed_ms(started: datetime, ended: datetime) -> int:
    return max(0, round((ended - started).total_seconds() * 1000))


@dataclass(frozen=True)
class ToolSpans:
    trace: RequestTrace | None
    tool_type: str
    tool_name: str | None = None

    def record(
        self,
        started: datetime,
        *,
        ok: bool,
        arguments: Mapping[str, Any] | None,
        result: str | None = None,
        tool_name: str | None = None,
        mcp_server: str | None = None,
        mcp_server_id: str | None = None,
        error_type: str | None = None,
        error_status: int | None = None,
        error_provider: str | None = None,
        charge_label: str | None = None,
    ) -> None:
        name = tool_name or self.tool_name
        if self.trace is not None and name is not None:
            self.trace.record_tool_call(
                tool_name=name,
                tool_type=self.tool_type,
                started=started,
                ok=ok,
                arguments=arguments,
                result=result,
                mcp_server=mcp_server,
                mcp_server_id=mcp_server_id,
                error_type=error_type,
                error_status=error_status,
                error_provider=error_provider,
                charge_label=charge_label,
            )
