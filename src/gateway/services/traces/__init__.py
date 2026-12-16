"""The traces domain: what the gateway records about each agent session it serves.

A request's spans are collected in memory and handed to a bounded writer once
its response is sent; ``TraceService`` stores them in this deployment's database.
"""

from gateway.services.traces._capture import RequestTraces
from gateway.services.traces._collector import LlmCall, RequestTrace, ToolSpans, identifier_or_none
from gateway.services.traces._content import SpanContent
from gateway.services.traces._context import ContextWeights, context_of, read_context
from gateway.services.traces._identity import (
    RequestClient,
    SessionRef,
    is_subagent,
    resolve_session,
)
from gateway.services.traces._membership import TraceMembershipListener
from gateway.services.traces._native_tools import (
    NativeToolAccumulator,
    NativeToolCapture,
    NativeToolExtractor,
    NativeToolExtractors,
    NativeToolLimits,
    NativeToolObservation,
)
from gateway.services.traces._otlp import (
    CACHE_WRITE_ATTRIBUTES,
    CLAUDE_CODE_USAGE_SOURCE,
    HOOK_SCOPE,
    HOOK_USAGE_SOURCE,
    MAX_SPANS_PER_EXPORT,
    OtlpSpan,
    PricedRequest,
    cache_in_input,
    gate_usage_event_id,
    otlp_sessions,
    priced_requests,
    project_otlp_spans,
    record_otlp_export,
    record_priced_requests,
)
from gateway.services.traces._retention import run_trace_retention
from gateway.services.traces._service import TraceService
from gateway.services.traces._turn_content import TurnContent, read_turn_content
from gateway.services.traces._turns import AnsweredCall, Dialect, TurnFacts, read_turn
from gateway.services.traces._writer import TraceWriter

__all__ = [
    "ContextWeights",
    "AnsweredCall",
    "Dialect",
    "CACHE_WRITE_ATTRIBUTES",
    "CLAUDE_CODE_USAGE_SOURCE",
    "HOOK_SCOPE",
    "HOOK_USAGE_SOURCE",
    "MAX_SPANS_PER_EXPORT",
    "LlmCall",
    "NativeToolAccumulator",
    "NativeToolCapture",
    "NativeToolExtractor",
    "NativeToolExtractors",
    "NativeToolLimits",
    "NativeToolObservation",
    "OtlpSpan",
    "PricedRequest",
    "RequestClient",
    "RequestTrace",
    "RequestTraces",
    "SpanContent",
    "SessionRef",
    "ToolSpans",
    "TraceMembershipListener",
    "TraceService",
    "TraceWriter",
    "TurnContent",
    "TurnFacts",
    "identifier_or_none",
    "is_subagent",
    "cache_in_input",
    "context_of",
    "gate_usage_event_id",
    "otlp_sessions",
    "priced_requests",
    "project_otlp_spans",
    "read_context",
    "read_turn",
    "read_turn_content",
    "record_otlp_export",
    "record_priced_requests",
    "resolve_session",
    "run_trace_retention",
]
