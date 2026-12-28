"""Labeled by the provider instance and model a usage row names, so a dashboard joins them on one
key.
"""

from __future__ import annotations

from gateway.core.usage import output_tokens_per_second
from gateway.metrics import REGISTRY, Counter, Histogram

ABANDONED_ATTEMPTS = Counter(
    "gateway_abandoned_attempts",
    "Total upstream attempts abandoned before their first chunk (provider fallback / timeout waste)",
    ["provider", "model", "reason", "position"],
    registry=REGISTRY,
)


def record_abandoned_attempt(provider: str, model: str, reason: str, position: int) -> None:
    """``reason`` is timeout, build_error or upstream_error; ``position`` is the plan index, which
    bounds label cardinality.
    """
    ABANDONED_ATTEMPTS.labels(provider=provider, model=model, reason=reason, position=str(position)).inc()


UPSTREAM_ATTEMPTS = Counter(
    "gateway_upstream_attempts",
    "Upstream attempts by how they ended, failed fallback candidates included",
    ["provider", "model", "outcome", "status_code", "fallback"],
    registry=REGISTRY,
)

_LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0)

TIME_TO_FIRST_TOKEN_SECONDS = Histogram(
    "gateway_time_to_first_token_seconds",
    "Seconds from the start of the request to a streamed attempt's first chunk",
    ["provider", "model"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)

ATTEMPT_DURATION_SECONDS = Histogram(
    "gateway_attempt_duration_seconds",
    "Seconds from the start of the request to the end of an upstream attempt",
    ["provider", "model", "outcome"],
    buckets=_LATENCY_BUCKETS,
    registry=REGISTRY,
)

_THROUGHPUT_BUCKETS = (5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 120.0, 160.0, 250.0, 400.0, 800.0, 1500.0)

OUTPUT_TOKENS_PER_SECOND = Histogram(
    "gateway_output_tokens_per_second",
    "Output tokens over a successful attempt's duration, time to first token included",
    ["provider", "model"],
    buckets=_THROUGHPUT_BUCKETS,
    registry=REGISTRY,
)


def record_attempt(
    provider: str,
    model: str,
    *,
    failed: bool,
    status_code: int | None,
    fallback: bool,
    latency_ms: int | None,
    ttft_ms: int | None,
    completion_tokens: int | None,
) -> None:
    """Timings run from the request's start, so they are observed only for a plan's first candidate;
    throughput only for successes.
    """
    outcome = "error" if failed else "success"
    status = "200" if not failed else str(status_code) if status_code is not None else "none"
    UPSTREAM_ATTEMPTS.labels(
        provider=provider, model=model, outcome=outcome, status_code=status, fallback=str(fallback).lower()
    ).inc()
    if fallback:
        return
    if latency_ms is not None:
        ATTEMPT_DURATION_SECONDS.labels(provider=provider, model=model, outcome=outcome).observe(latency_ms / 1000)
    if ttft_ms is not None:
        TIME_TO_FIRST_TOKEN_SECONDS.labels(provider=provider, model=model).observe(ttft_ms / 1000)
    if not failed and (rate := output_tokens_per_second(completion_tokens, latency_ms)) is not None:
        OUTPUT_TOKENS_PER_SECOND.labels(provider=provider, model=model).observe(rate)
