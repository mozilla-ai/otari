import statistics
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import timedelta

from gateway.core.usage import output_tokens_per_second
from gateway.repositories.usage_and_telemetry import SpeedSample

SPEED_WINDOW = timedelta(days=7)

SPEED_SAMPLE_CAP = 500

MIN_SPEED_SAMPLES = 20


@dataclass(frozen=True)
class OfferingSpeed:
    """A 95th percentile is the slow tail: the time to first token 95% of requests beat and the rate
    95% reached; null below ``MIN_SPEED_SAMPLES``.
    """

    ttft_samples: int
    ttft_ms_p50: int | None
    ttft_ms_p95: int | None
    throughput_samples: int
    output_tokens_per_second_p50: float | None
    output_tokens_per_second_p95: float | None


def _cut_points(values: list[float]) -> list[float] | None:
    if len(values) < MIN_SPEED_SAMPLES:
        return None
    return statistics.quantiles(values, n=20, method="inclusive")


def offering_speed(samples: Collection[SpeedSample]) -> OfferingSpeed | None:
    ttfts = [float(sample.ttft_ms) for sample in samples if sample.ttft_ms is not None]
    rates = [
        rate
        for sample in samples
        if (rate := output_tokens_per_second(sample.completion_tokens, sample.latency_ms)) is not None
    ]
    ttft_cuts = _cut_points(ttfts)
    rate_cuts = _cut_points(rates)
    if ttft_cuts is None and rate_cuts is None:
        return None
    return OfferingSpeed(
        ttft_samples=len(ttfts),
        ttft_ms_p50=round(ttft_cuts[9]) if ttft_cuts else None,
        ttft_ms_p95=round(ttft_cuts[18]) if ttft_cuts else None,
        throughput_samples=len(rates),
        output_tokens_per_second_p50=round(rate_cuts[9], 1) if rate_cuts else None,
        # A rate's slow tail is its low end.
        output_tokens_per_second_p95=round(rate_cuts[0], 1) if rate_cuts else None,
    )


def speed_by_selector(
    samples: Iterable[SpeedSample], offerings: Collection[tuple[str, str, str]]
) -> dict[str, OfferingSpeed]:
    by_pair = {(instance, model_id): selector for selector, instance, model_id in offerings}
    selectors = set(by_pair.values())
    grouped: dict[str, list[SpeedSample]] = {}
    for sample in samples:
        selector = by_pair.get((sample.provider or "", sample.model))
        # The whole selector in ``model`` only on a row from before ``provider`` was recorded.
        if selector is None and not sample.provider and sample.model in selectors:
            selector = sample.model
        if selector is not None:
            grouped.setdefault(selector, []).append(sample)
    return {selector: speed for selector, rows in grouped.items() if (speed := offering_speed(rows)) is not None}
