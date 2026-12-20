"""Tracing never waits and drops whole requests that do not fit, so a stored trace is never a
fragment and no store problem holds a response.
"""

import asyncio
import contextlib
from collections import deque
from collections.abc import Awaitable, Callable
from time import monotonic

from gateway.core.database import DATA_ERRORS, database_refusal
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter, Gauge
from gateway.types.traces import TraceWrite, WriteResult

# A deadlock, or a serialization failure: the transaction lost a race, and trying again can win it.
_RETRYABLE_SQLSTATES = frozenset({"40P01", "40001"})

SPANS_DROPPED = Counter(
    "gateway_trace_spans_dropped",
    "Trace spans the gateway recorded and did not store, by reason",
    ["reason"],
    registry=REGISTRY,
)
SPANS_WRITTEN = Counter(
    "gateway_trace_spans_written",
    "Trace spans handed to the trace store, by how the store accounted for them",
    ["result"],
    registry=REGISTRY,
)
QUEUED_SPANS = Gauge(
    "gateway_trace_queue_spans",
    "Trace spans waiting to be written",
    registry=REGISTRY,
)


# How long an erased user's new traces are refused: longer than any request of
# theirs that was already running when they were erased can still take.
_ERASED_FOR_S = 3600.0

StoreTraces = Callable[[tuple[TraceWrite, ...]], Awaitable[WriteResult]]


class TraceWriter:
    def __init__(
        self,
        store: StoreTraces,
        *,
        max_queued_spans: int,
        batch_spans: int,
        interval_s: float,
        write_timeout_s: float,
        shutdown_s: float,
    ) -> None:
        self._store = store
        self._max_queued = max_queued_spans
        self._batch_spans = batch_spans
        self._interval = interval_s
        self._write_timeout = write_timeout_s
        self._shutdown = shutdown_s
        self._queue: deque[TraceWrite] = deque()
        self._queued_spans = 0
        self._ready = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._erased: dict[str, float] = {}
        self._task: asyncio.Task[None] | None = None

    async def erase_user(self, user_id: str) -> int:
        """What is queued is dropped, the batch in flight commits before the erasure deletes it, and
        later submits are refused.
        """
        now = monotonic()
        self._erased = {erased: at for erased, at in self._erased.items() if now - at < _ERASED_FOR_S}
        self._erased[user_id] = now
        kept = deque(trace for trace in self._queue if trace.user_id != user_id)
        dropped = self._queued_spans - sum(len(trace.spans) for trace in kept)
        self._queue = kept
        self._queued_spans -= dropped
        QUEUED_SPANS.set(self._queued_spans)
        if dropped:
            SPANS_DROPPED.labels(reason="erased").inc(dropped)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._idle.wait(), timeout=self._write_timeout)
        return dropped

    def _is_erased(self, user_id: str | None) -> bool:
        erased_at = self._erased.get(user_id) if user_id is not None else None
        return erased_at is not None and monotonic() - erased_at < _ERASED_FOR_S

    def submit(self, trace: TraceWrite, *, truncated: int = 0) -> None:
        if truncated:
            SPANS_DROPPED.labels(reason="truncated").inc(truncated)
        size = len(trace.spans)
        if not size:
            return
        if self._is_erased(trace.user_id):
            SPANS_DROPPED.labels(reason="erased").inc(size)
            return
        if self._queued_spans + size > self._max_queued:
            SPANS_DROPPED.labels(reason="queue_full").inc(size)
            return
        self._queue.append(trace)
        self._queued_spans += size
        QUEUED_SPANS.set(self._queued_spans)
        if self._queued_spans >= self._batch_spans:
            self._ready.set()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="trace-writer")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        deadline = monotonic() + self._shutdown
        while self._queue:
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            await self._write(self._take_batch(), timeout=min(self._write_timeout, remaining), on_timeout="shutdown")
        if self._queued_spans:
            SPANS_DROPPED.labels(reason="shutdown").inc(self._queued_spans)
            self._queue.clear()
            self._queued_spans = 0
            QUEUED_SPANS.set(0)

    async def _run(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._ready.wait(), timeout=self._interval)
            self._ready.clear()
            while self._queue:
                self._idle.clear()
                try:
                    await self._write(self._take_batch(), timeout=self._write_timeout, on_timeout="timeout")
                finally:
                    self._idle.set()

    def _take_batch(self) -> tuple[TraceWrite, ...]:
        batch: list[TraceWrite] = []
        spans = 0
        while self._queue and (not batch or spans + len(self._queue[0].spans) <= self._batch_spans):
            trace = self._queue.popleft()
            batch.append(trace)
            spans += len(trace.spans)
        self._queued_spans -= spans
        QUEUED_SPANS.set(self._queued_spans)
        return tuple(batch)

    async def _write(
        self, batch: tuple[TraceWrite, ...], *, timeout: float, on_timeout: str, retried: bool = False
    ) -> None:
        size = sum(len(trace.spans) for trace in batch)
        try:
            result = await asyncio.wait_for(self._store(batch), timeout=timeout)
        except TimeoutError:
            SPANS_DROPPED.labels(reason=on_timeout).inc(size)
            return
        # Stopping cancels the write in flight, and its transaction rolls back.
        except asyncio.CancelledError:
            SPANS_DROPPED.labels(reason="shutdown").inc(size)
            raise
        # One trace the database refuses would sink every tenant's spans, so that batch retries per
        # trace; any other error drops the batch at once.
        except DATA_ERRORS as exc:
            if len(batch) > 1:
                for position, trace in enumerate(batch):
                    try:
                        await self._write((trace,), timeout=timeout, on_timeout=on_timeout)
                    except asyncio.CancelledError:
                        rest = batch[position + 1 :]
                        SPANS_DROPPED.labels(reason="shutdown").inc(sum(len(t.spans) for t in rest))
                        raise
                return
            self._drop(size, exc)
            return
        # Best-effort by contract: whatever storing raises, the writer keeps serving.
        except Exception as exc:  # noqa: BLE001
            # Chosen as a deadlock's victim (a workspace deleted as its content is stored,
            # say), the batch rolled back whole and goes through once more as it is.
            if not retried and database_refusal(exc)[0] in _RETRYABLE_SQLSTATES:
                await self._write(batch, timeout=timeout, on_timeout=on_timeout, retried=True)
                return
            self._drop(size, exc)
            return
        SPANS_WRITTEN.labels(result="accepted").inc(result.accepted)
        SPANS_WRITTEN.labels(result="duplicate").inc(result.duplicate)
        SPANS_WRITTEN.labels(result="rejected").inc(result.rejected)

    @staticmethod
    def _drop(size: int, exc: BaseException) -> None:
        # Logged by type only, because a database error's text carries the batch's bound values.
        logger.warning("Trace writer could not store %d spans (%s)", size, type(exc).__name__)
        SPANS_DROPPED.labels(reason="store_error").inc(size)
