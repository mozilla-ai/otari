from __future__ import annotations

import asyncio
import contextlib
import time
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from gateway.core.database import DATA_ERRORS, DATABASE_IO_ERRORS, create_log_session
from gateway.core.metered_pricing import billable_usage
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter, Gauge, Histogram
from gateway.models.money import to_usd_or_none
from gateway.models.usage import PLAYGROUND_USAGE_ENDPOINT, SERVED_HERE_SLUG, UsageLog
from gateway.ports.usage_signal_port import RecordedUsage, UsageSignalPort
from gateway.repositories.usage_and_telemetry import rows_to_insert_again
from gateway.schemas.usage_and_telemetry import OfferingRatesRecord, read_routing_plan
from gateway.services.pricing import routing_outcome
from gateway.services.traces import LlmCall, RequestTraces

QUEUE_DEPTH = Gauge(
    "gateway_usage_log_queue_depth",
    "Number of usage log entries waiting to be written",
    registry=REGISTRY,
)

BATCH_SIZE = Histogram(
    "gateway_usage_log_batch_size",
    "Number of rows per flush batch",
    ["writer"],
    registry=REGISTRY,
)

FLUSH_DURATION = Histogram(
    "gateway_usage_log_flush_duration_seconds",
    "Time spent flushing usage log batches",
    ["writer", "result"],
    registry=REGISTRY,
)

ROWS = Counter(
    "gateway_usage_log_rows",
    "Total usage log rows by outcome",
    ["writer", "result"],
    registry=REGISTRY,
)


class LogWriter(Protocol):
    async def put(self, log: UsageLog) -> bool:
        """Accepted means committed for an inline writer and queued for a batching one, which can
        still drop a queued row when a flush fails.
        """
        ...

    async def after_commit(self, logs: list[UsageLog]) -> None: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


class SingleLogWriter:
    def __init__(self, retries: int = 3, retry_backoff: float = 0.1) -> None:
        self._retries = retries
        self._retry_backoff = retry_backoff

    async def _write(self, log: UsageLog, *, again: bool = False) -> None:
        async with create_log_session() as db:
            try:
                # The writer only logs, because the reservation reconcile path owns spend.
                rows = await rows_to_insert_again(db, [log]) if again else [log]
                if rows:
                    db.add(rows[0])
                    await db.commit()
            except DATABASE_IO_ERRORS:
                with contextlib.suppress(*DATABASE_IO_ERRORS):
                    await db.rollback()
                raise

    async def put(self, log: UsageLog) -> bool:
        for attempt in range(self._retries + 1):
            try:
                await self._write(log, again=attempt > 0)
            except DATA_ERRORS as e:
                logger.error("SingleLogWriter failed: %s", e)
                ROWS.labels(writer="single", result="dropped").inc()
                return False
            except DATABASE_IO_ERRORS as e:
                if attempt < self._retries:
                    logger.warning("SingleLogWriter failed, retrying: %s", e)
                    await asyncio.sleep(self._retry_backoff * 2**attempt)
                    continue
                logger.error("SingleLogWriter failed: %s", e)
                ROWS.labels(writer="single", result="dropped").inc()
                return False
            ROWS.labels(writer="single", result="written").inc()
            return True
        return False  # pragma: no cover - unreachable

    async def after_commit(self, logs: list[UsageLog]) -> None:
        ROWS.labels(writer="single", result="written").inc(len(logs))

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


class BatchLogWriter:
    """A flush is retried with backoff; a row refused for its contents is salvaged one by one, and a
    full queue drops the row rather than block the request.
    """

    def __init__(
        self,
        max_batch: int = 100,
        flush_interval: float = 1.0,
        max_queue: int = 10_000,
        retries: int = 3,
        retry_backoff: float = 0.5,
        stop_timeout: float = 30.0,
    ) -> None:
        self._queue: asyncio.Queue[UsageLog] = asyncio.Queue(maxsize=max_queue)
        self._max_batch = max_batch
        self._flush_interval = flush_interval
        self._retries = retries
        self._retry_backoff = retry_backoff
        self._stop_timeout = stop_timeout
        self._stopping = asyncio.Event()
        # Separate from ``_stopping`` so a put during the drain is still taken and only a put after
        # it is refused.
        self._closed = False
        self._flushing = False
        self._taken = 0
        self._task: asyncio.Task[None] | None = None

    async def put(self, log: UsageLog) -> bool:
        if self._closed:
            logger.error("BatchLogWriter is stopped; dropping a usage row")
            ROWS.labels(writer="batch", result="dropped").inc()
            return False
        try:
            self._queue.put_nowait(log)
        except asyncio.QueueFull:
            logger.error("BatchLogWriter queue is full; dropping a usage row")
            ROWS.labels(writer="batch", result="dropped").inc()
            return False
        finally:
            QUEUE_DEPTH.set(self._queue.qsize())
        return True

    async def after_commit(self, logs: list[UsageLog]) -> None:
        ROWS.labels(writer="batch", result="written").inc(len(logs))

    async def start(self) -> None:
        self._closed = False
        self._stopping.clear()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stopping.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._drain(), timeout=self._stop_timeout)
        self._closed = True
        lost = self._queue.qsize() + self._taken
        if lost:
            self._taken = 0
            logger.error("BatchLogWriter did not drain within %ss; dropping %d rows", self._stop_timeout, lost)
            ROWS.labels(writer="batch", result="dropped").inc(lost)

    async def _drain(self) -> None:
        if self._task:
            if not self._flushing:
                self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
            # A stop deadline landing while the loop is flushing is swallowed by the loop, so it is
            # raised again here.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
        await self._flush_all()

    async def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                batch = await self._collect_batch()
                if batch:
                    self._flushing = True
                    self._taken += len(batch)
                    try:
                        await self._flush(batch)
                        self._taken -= len(batch)
                    finally:
                        self._flushing = False
            except asyncio.CancelledError:  # pragma: no cover - cooperative cancel
                break
            except Exception as e:  # pragma: no cover - defensive logging
                logger.error("BatchLogWriter loop error: %s", e)

    async def _collect_batch(self) -> list[UsageLog]:
        batch: list[UsageLog] = []
        try:
            item = await asyncio.wait_for(self._queue.get(), timeout=self._flush_interval)
            batch.append(item)
            self._queue.task_done()
        except TimeoutError:
            return batch

        while len(batch) < self._max_batch:
            try:
                item = self._queue.get_nowait()
                batch.append(item)
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break
        QUEUE_DEPTH.set(self._queue.qsize())
        return batch

    async def _write(self, rows: list[UsageLog], *, again: bool = False) -> None:
        async with create_log_session() as db:
            if again:
                rows = await rows_to_insert_again(db, rows)
            db.add_all(rows)
            await db.commit()

    async def _flush(self, batch: list[UsageLog]) -> None:
        start = time.monotonic()
        BATCH_SIZE.labels(writer="batch").observe(len(batch))
        for attempt in range(self._retries + 1):
            try:
                await self._write(batch, again=attempt > 0)
            except DATA_ERRORS as e:
                logger.error("BatchLogWriter flush of %d rows refused; writing them one at a time: %s", len(batch), e)
                FLUSH_DURATION.labels(writer="batch", result="error").observe(time.monotonic() - start)
                await self._salvage(batch)
                return
            except DATABASE_IO_ERRORS as e:
                if attempt < self._retries:
                    logger.warning("BatchLogWriter flush of %d rows failed, retrying: %s", len(batch), e)
                    await asyncio.sleep(self._retry_backoff * 2**attempt)
                    continue
                logger.error("BatchLogWriter flush failed, dropping %d rows: %s", len(batch), e)
                ROWS.labels(writer="batch", result="dropped").inc(len(batch))
                FLUSH_DURATION.labels(writer="batch", result="error").observe(time.monotonic() - start)
                return
            ROWS.labels(writer="batch", result="written").inc(len(batch))
            FLUSH_DURATION.labels(writer="batch", result="ok").observe(time.monotonic() - start)
            return

    async def _salvage(self, batch: list[UsageLog]) -> None:
        # Shared by the rows until a write succeeds, so a lasting outage is not waited out once per row.
        failures = 0
        for log in batch:
            while True:
                try:
                    await self._write([log], again=True)
                except DATABASE_IO_ERRORS as e:
                    if not isinstance(e, DATA_ERRORS) and failures < self._retries:
                        await asyncio.sleep(self._retry_backoff * 2**failures)
                        failures += 1
                        continue
                    logger.error("BatchLogWriter dropped a usage row: %s", e)
                    ROWS.labels(writer="batch", result="dropped").inc()
                else:
                    failures = 0
                    ROWS.labels(writer="batch", result="written").inc()
                break

    async def _flush_all(self) -> None:
        """Draining once is not enough: a request finishing mid-write still hands the writer its
        row; ``stop_timeout`` bounds the whole drain.
        """
        while True:
            batch: list[UsageLog] = []
            while not self._queue.empty():
                try:
                    batch.append(self._queue.get_nowait())
                    self._queue.task_done()
                except asyncio.QueueEmpty:  # pragma: no cover - only the loop task takes rows
                    break
            if not batch:
                return
            self._taken += len(batch)
            for offset in range(0, len(batch), self._max_batch):
                chunk = batch[offset : offset + self._max_batch]
                await self._flush(chunk)
                self._taken -= len(chunk)
            QUEUE_DEPTH.set(self._queue.qsize())


def create_log_writer(strategy: str, signal: UsageSignalPort) -> LogWriter:
    inner: LogWriter = BatchLogWriter() if strategy == "batch" else SingleLogWriter()
    return SignalingLogWriter(inner, signal)


class TracingLogWriter:
    """The call is recorded in memory first and the row then goes to the wrapped writer as before,
    so no settlement path knows traces exist.
    """

    def __init__(self, inner: LogWriter, traces: RequestTraces) -> None:
        self._inner = inner
        self._traces = traces

    async def put(self, log: UsageLog) -> bool:
        self._trace(log)
        return await self._inner.put(log)

    async def after_commit(self, logs: list[UsageLog]) -> None:
        for log in logs:
            self._trace(log)
        await self._inner.after_commit(logs)

    def _trace(self, log: UsageLog) -> None:
        trace = self._traces.get(log.request_group_id)
        if trace is not None:
            # The row is the billing record: tracing it must never be why it is not written.
            try:
                trace.record_llm_call(_llm_call(log))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Usage row not traced (%s)", type(exc).__name__)

    async def start(self) -> None:
        await self._inner.start()

    async def stop(self) -> None:
        await self._inner.stop()


def _rates(record: OfferingRatesRecord | None) -> dict[str, float]:
    if record is None:
        return {}
    rates = {"input": record.input_per_million, "output": record.output_per_million}
    if record.cache_read_per_million is not None:
        rates["cache_read"] = record.cache_read_per_million
    if record.cache_write_per_million is not None:
        rates["cache_write"] = record.cache_write_per_million
    return rates


def _llm_call(log: UsageLog) -> LlmCall:
    plan = read_routing_plan(log.routing_plan)
    outcome = routing_outcome(log, plan)
    planned = (
        next((attempt for attempt in plan.attempts if attempt.selector == f"{log.provider}:{log.model}"), None)
        if plan is not None
        else None
    )
    tokens = billable_usage(
        input_tokens=log.prompt_tokens or 0,
        output_tokens=log.completion_tokens or 0,
        cache_read_tokens=log.cache_read_tokens or 0,
        cache_write_tokens=log.cache_write_tokens or 0,
        cache_tokens_included=bool(log.cache_tokens_in_prompt),
    )
    return LlmCall(
        attempt_id=log.id,
        ended=log.timestamp,
        latency_ms=log.latency_ms,
        status=log.status,
        status_code=log.status_code,
        model=log.model,
        provider=log.provider,
        # The whole prompt, cached tokens included, whichever way the provider counted them.
        input_tokens=None if log.prompt_tokens is None else tokens.total_input_tokens,
        output_tokens=log.completion_tokens,
        cost=log.cost if isinstance(log.cost, Decimal) else None,
        cache_read_tokens=None if log.cache_read_tokens is None else tokens.cache_read_tokens,
        cache_write_tokens=None if log.cache_write_tokens is None else tokens.cache_write_tokens,
        reasoning_tokens=log.reasoning_tokens,
        policy_name=log.policy_name,
        selection_reason=log.selection_reason,
        attempt_position=log.attempt_position,
        dispatch_ms=log.dispatch_ms,
        # Recorded only on an answer encrypted to the client, so the mark never claims a privacy that did not hold.
        private_inference=log.enclave_attestation is not None,
        first_choice=plan.first_choice if plan is not None else None,
        routing_reason=planned.reason if planned is not None else None,
        routing_move=outcome.move,
        first_choice_cost=outcome.first_choice_cost,
        token_rates=log.token_rates or {},
        rates=_rates(planned.rates if planned is not None else None),
        first_choice_rates=_rates(plan.first_choice_rates if plan is not None else None),
        error_code=log.error_code,
        error_reason=log.error_reason,
        stream_cut_by=log.stream_cut_by,
    )


@dataclass(frozen=True)
class RequestOrigin:
    key_app: str | None = None
    harness: str | None = None


_request_origin: ContextVar[RequestOrigin | None] = ContextVar("usage_request_origin", default=None)


def note_request_origin(origin: RequestOrigin) -> None:
    _request_origin.set(origin)


class SignalingLogWriter:
    """The port is told only once the wrapped writer accepted the row, so a failing or slow port
    never decides whether it is kept.
    """

    def __init__(self, inner: LogWriter, signal: UsageSignalPort) -> None:
        self._inner = inner
        self._signal = signal

    async def put(self, log: UsageLog) -> bool:
        # The row is the billing record: neither building the facts nor the adapter's errors may
        # reach settlement.
        usage = _usage_facts(log, _request_origin.get())
        accepted = await self._inner.put(log)
        if accepted and usage is not None:
            await self._announce(usage)
        return accepted

    async def after_commit(self, logs: list[UsageLog]) -> None:
        await self._inner.after_commit(logs)
        for log in logs:
            usage = _usage_facts(log, None)
            if usage is not None:
                await self._announce(usage)

    async def _announce(self, usage: RecordedUsage) -> None:
        try:
            await self._signal.usage_recorded(usage)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Usage row not signaled (%s)", type(exc).__name__)

    async def start(self) -> None:
        await self._inner.start()

    async def stop(self) -> None:
        await self._inner.stop()


def _usage_facts(log: UsageLog, origin: RequestOrigin | None) -> RecordedUsage | None:
    try:
        return recorded_usage(log, origin)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Usage row not signaled (%s)", type(exc).__name__)
        return None


def recorded_usage(log: UsageLog, origin: RequestOrigin | None = None) -> RecordedUsage:
    source = log.source if log.source is not None else SERVED_HERE_SLUG
    return RecordedUsage(
        usage_id=log.id,
        request_group_id=log.request_group_id,
        timestamp=log.timestamp,
        workspace_id=log.workspace_id,
        user_id=log.user_id,
        api_key_id=log.api_key_id,
        provider=log.provider,
        model=log.model,
        endpoint=log.endpoint,
        source=source,
        status=log.status,
        status_code=log.status_code,
        prompt_tokens=log.prompt_tokens,
        completion_tokens=log.completion_tokens,
        total_tokens=log.total_tokens,
        cost=to_usd_or_none(log.cost),
        latency_ms=log.latency_ms,
        integration_traffic=_integration_traffic(source, log.endpoint),
        deployment_paid=bool(log.deployment_paid),
        key_app=origin.key_app if origin is not None else None,
        harness=origin.harness if origin is not None else None,
    )


def _integration_traffic(source: str, endpoint: str) -> bool:
    return source == SERVED_HERE_SLUG and endpoint != PLAYGROUND_USAGE_ENDPOINT
