"""Ingestion's bounds that need no database: its settings, the attributes it stores, and its shutdown timing."""

import math

import pytest
from pydantic import ValidationError

from gateway import main
from gateway.core.settings.vector_stores import VectorStoreSettings
from gateway.services.vector_stores import _ingestion


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("vector_store_ingestion_poll_interval_sec", math.inf),
        ("vector_store_ingestion_poll_interval_sec", math.nan),
        ("vector_store_ingestion_poll_interval_sec", 301),
        ("vector_store_ingestion_lease_sec", 59),
        ("vector_store_ingestion_max_running_per_workspace", -1),
        ("vector_store_ingestion_max_running_per_workspace", 1025),
        ("vector_store_ingestion_lease_sec", 86_401),
        ("vector_store_ingestion_job_timeout_sec", 86_401),
    ],
)
def test_ingestion_durations_are_refused_out_of_bounds(name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        VectorStoreSettings.model_validate({name: value})


def test_non_finite_floats_are_not_stored_as_chunk_metadata() -> None:
    stored = _ingestion._storable_attributes({"a": math.nan, "b": math.inf, "c": -math.inf, "d": 1.5, "e": 2})

    assert stored == {"d": 1.5, "e": 2}


def test_a_stopped_worker_settles_and_hands_back_within_the_apps_shutdown_bound() -> None:
    """A write let finish and then the hand-back, one after the other, fit inside what shutdown waits for."""
    assert _ingestion._SETTLE_SECONDS + _ingestion._RELEASE_SECONDS < main._REFRESHER_STOP_TIMEOUT_SECONDS
