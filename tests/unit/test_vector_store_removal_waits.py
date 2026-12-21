"""How long a failed vector store removal waits before its next try, and how long late writes can still land."""

from __future__ import annotations

from datetime import timedelta

import pytest

from gateway.core.config import GatewayConfig
from gateway.services.vector_stores._database import CLOSE_SECONDS, OPERATION_SECONDS
from gateway.services.vector_stores._removals import GIVE_UP_AFTER, _wait, late_writes_window


@pytest.mark.parametrize(("attempt", "minutes"), [(0, 1), (1, 1), (2, 4), (3, 16), (4, 60), (5, 60), (50, 60)])
def test_the_wait_grows_four_times_a_try_up_to_an_hour(attempt: int, minutes: int) -> None:
    assert _wait(attempt) == timedelta(minutes=minutes)


def test_a_day_of_waits_tries_well_over_a_dozen_times_before_giving_up() -> None:
    elapsed, attempt = timedelta(0), 0
    while elapsed < GIVE_UP_AFTER:
        attempt += 1
        elapsed += _wait(attempt)
    assert attempt > 20


def test_late_writes_land_within_a_job_and_one_database_call() -> None:
    config = GatewayConfig(vector_store_ingestion_job_timeout_sec=300)
    assert late_writes_window(config) == timedelta(seconds=300 + OPERATION_SECONDS + CLOSE_SECONDS)
