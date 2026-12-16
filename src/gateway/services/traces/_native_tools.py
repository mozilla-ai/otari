"""Provider-neutral contracts for evidence-backed native tool observations."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

if TYPE_CHECKING:
    from gateway.services.traces._collector import RequestTrace

from gateway.log_config import logger
from gateway.services.traces._native_anthropic import AnthropicNativeTools
from gateway.services.traces._native_openai import OpenAINativeTools
from gateway.services.traces._native_tool_types import NativeToolAccumulator as NativeToolAccumulator
from gateway.services.traces._native_tool_types import NativeToolExtractor as NativeToolExtractor
from gateway.services.traces._native_tool_types import NativeToolLimits as NativeToolLimits
from gateway.services.traces._native_tool_types import NativeToolObservation as NativeToolObservation
from gateway.services.traces._native_tool_types import is_gateway_minted as is_gateway_minted
from gateway.streaming import close_stream_quietly
from gateway.types.traces import SPAN_CONTENT_MAX_LENGTH, SpanRecord, is_identifier


def is_native_tool(span: SpanRecord) -> bool:
    """Whether a span is a provider-native observation, outside measured time."""
    return span.kind == "tool" and span.attributes.get("otari.tool.executor") == "provider"


_FACTORIES: Mapping[str, Callable[[NativeToolLimits], NativeToolExtractor]] = {
    "anthropic": AnthropicNativeTools,
    "openai": OpenAINativeTools,
}


class NativeToolCapture:
    """Keep one candidate's observations until its usage row supplies an identity."""

    def __init__(self, trace: RequestTrace, extractor: NativeToolExtractor) -> None:
        self._trace = trace
        self._extractor = extractor
        self._pending: list[NativeToolObservation] = []
        self._attempt_id: str | None = None
        self._ordinal = 0
        self._seen: set[str] = set()
        self._conversion_owned = False
        self._loop_round: int | None = None

    @classmethod
    def for_provider(cls, provider: str, *, trace: RequestTrace | None) -> NativeToolCapture | None:
        if trace is None:
            return None
        scope: ReferenceType[NativeToolCapture] | None = None

        def remaining() -> int:
            capture = scope() if scope is not None else None
            return trace.max_spans - (capture._ordinal if capture is not None else 0)

        def dropped(count: int) -> None:
            trace.dropped += count

        def known(identity: str) -> bool:
            capture = scope() if scope is not None else None
            return capture is not None and identity in capture._seen

        try:
            extractor = NativeToolExtractors.for_provider(
                provider,
                limits=NativeToolLimits(
                    trace.max_spans,
                    trace.keeps_content,
                    trace.keeps_content and trace.keep_tool_output,
                    remaining=remaining,
                    on_drop=dropped,
                    known=known,
                ),
            )
            if extractor is None:
                return None
            capture = cls(trace, extractor)
            scope = ref(capture)
            # A replaced candidate, or a stream body never started, has no cleanup of its own to count drops.
            trace.settle_on_finish(capture.finish)
            return capture
        except Exception as exc:  # noqa: BLE001
            trace.dropped += 1
            logger.debug("Trace span not recorded (%s)", type(exc).__name__)
            return None

    def begin_round(self, loop_round: int) -> None:
        """Set the round before a bridge can observe the original response."""
        self._loop_round = loop_round

    def observe_original(self, response: object) -> None:
        """Own evidence before converting the provider's response envelope."""
        self._conversion_owned = True
        self.observe(response, _original=True)

    def stream_original[T](self, stream: AsyncIterator[T]) -> AsyncGenerator[T]:
        """Own parsed provider events before their envelopes are converted."""
        self._conversion_owned = True
        return self.stream(stream, _original=True)

    def observe(self, response: object, *, loop_round: int | None = None, _original: bool = False) -> None:
        if self._conversion_owned and not _original:
            return
        try:
            self._keep(
                self._extractor.extract(response), loop_round=loop_round if loop_round is not None else self._loop_round
            )
        except Exception as exc:  # noqa: BLE001
            self._trace.dropped += 1
            logger.debug("Trace span not recorded (%s)", type(exc).__name__)

    def _keep(self, observations: Sequence[NativeToolObservation], *, loop_round: int | None) -> None:
        for observation in observations:
            if is_gateway_minted(observation.identity) or observation.identity in self._seen:
                continue
            if self._ordinal >= self._trace.max_spans:
                self._trace.dropped += 1
                continue
            projected = replace(
                observation,
                ordinal=self._ordinal,
                loop_round=loop_round,
                error_code=observation.error_code
                if isinstance(observation.error_code, str) and is_identifier(observation.error_code)
                else None,
                input=observation.input[:SPAN_CONTENT_MAX_LENGTH]
                if self._trace.keeps_content and observation.input
                else None,
                output=observation.output[:SPAN_CONTENT_MAX_LENGTH]
                if self._trace.keeps_content and self._trace.keep_tool_output and observation.output
                else None,
            )
            self._ordinal += 1
            self._seen.add(observation.identity)
            if self._attempt_id is None:
                self._pending.append(projected)
            else:
                self._trace.record_native_tool(attempt_id=self._attempt_id, observation=projected)

    async def stream[T](
        self, stream: AsyncIterator[T], *, loop_round: int | None = None, _original: bool = False
    ) -> AsyncGenerator[T]:
        loop_round = loop_round if loop_round is not None else self._loop_round
        accumulator: NativeToolAccumulator | None = None
        if _original or not self._conversion_owned:
            try:
                accumulator = self._extractor.accumulator()
            except Exception as exc:  # noqa: BLE001
                self._failed(exc)
        try:
            async for event in stream:
                if accumulator is not None:
                    try:
                        accumulator.feed(event)
                    except Exception as exc:  # noqa: BLE001
                        self._failed(exc)
                yield event
        finally:
            try:
                await close_stream_quietly(stream)
            finally:
                if accumulator is not None:
                    try:
                        self._keep(accumulator.finalize(), loop_round=loop_round)
                    except Exception as exc:  # noqa: BLE001
                        self._failed(exc)

    def _failed(self, exc: Exception) -> None:
        self._trace.dropped += 1
        logger.debug("Trace span not recorded (%s)", type(exc).__name__)

    def finish(self) -> None:
        """Discard observations for a candidate settlement never recorded."""
        self._trace.dropped += len(self._pending)
        self._pending.clear()

    async def closing[T](self, stream: AsyncIterator[T]) -> AsyncGenerator[T]:
        try:
            async for event in stream:
                yield event
        finally:
            try:
                await close_stream_quietly(stream)
            finally:
                self.finish()

    def bind(self, attempt_id: str) -> None:
        """Hand finalized observations to their actual settlement attempt."""
        if self._attempt_id is not None:
            return
        self._attempt_id = attempt_id
        for observation in self._pending:
            self._trace.record_native_tool(attempt_id=attempt_id, observation=observation)
        self._pending.clear()


class NativeToolExtractors:
    """Select fresh extractors by executing provider, without discovery."""

    @staticmethod
    def for_provider(provider: str, *, limits: NativeToolLimits) -> NativeToolExtractor | None:
        factory = _FACTORIES.get(provider)
        return factory(limits) if factory is not None else None
