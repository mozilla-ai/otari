"""Reads are synchronous and take no lock: the tuple is replaced whole, never mutated."""

from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime

from gateway.services.pricing.bundled import bundled_generation
from gateway.services.pricing.models_dev_index import ModelsDevPriceIndex, PriceGeneration, PriceTimeline

# Each generation is a parsed index of several thousand entries, so the window held in memory is
# smaller than the history the database keeps.
MAX_RESIDENT_GENERATIONS = 10

_EARLIEST = datetime.min.replace(tzinfo=UTC)

_accepted: tuple[PriceGeneration, ...] = ()
# Only from the first snapshot ever accepted does the packaged one price earlier dates; once history
# is pruned they are unpriced.
_complete = True
_timeline: PriceTimeline | None = None


def set_accepted_generations(generations: Iterable[PriceGeneration], *, complete: bool = True) -> None:
    """Dropping any generation to fit the window clears ``complete``."""
    global _accepted, _complete, _timeline
    ordered = sorted(generations, key=lambda generation: generation.effective_at)
    if len(ordered) > MAX_RESIDENT_GENERATIONS:
        ordered = ordered[-MAX_RESIDENT_GENERATIONS:]
        complete = False
    _accepted = tuple(ordered)
    _complete = complete
    _timeline = None


def add_accepted_generation(generation: PriceGeneration, *, history_pruned: bool = False) -> None:
    set_accepted_generations((*_accepted, generation), complete=_complete and not history_pruned)


def active_timeline() -> PriceTimeline:
    global _timeline
    if _timeline is None:
        if not _accepted:
            _timeline = PriceTimeline((bundled_generation(),))
        elif _complete:
            baseline = replace(bundled_generation(), effective_at=_EARLIEST)
            _timeline = PriceTimeline((baseline, *_accepted))
        else:
            _timeline = PriceTimeline(_accepted)
    return _timeline


def active_generations() -> tuple[PriceGeneration, ...]:
    return active_timeline().generations


def current_index() -> ModelsDevPriceIndex:
    return active_generations()[-1].index


def reset_generations() -> None:
    global _accepted, _complete, _timeline
    _accepted = ()
    _complete = True
    _timeline = None
