"""A benchmark, run only when ``ANY_VECTOR_POSTGRES_BENCHMARK`` is set: what calls cost on this machine.

What is refused, and when a call ends, is tested without a clock in ``test_postgres_limits.py``.
"""

import os
from pathlib import Path

import pytest
from worst_case import CASES, TIMEOUT, measure

pytestmark = pytest.mark.skipif(
    not os.environ.get("ANY_VECTOR_POSTGRES_BENCHMARK"), reason="set ANY_VECTOR_POSTGRES_BENCHMARK to measure"
)

HELD_MS = 50
GREW_MB = 100
# For 40 calls at once, whose turns on the event loop add up.
TOGETHER_HELD_MS = 200
TOGETHER_MB = 640


@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
@pytest.mark.parametrize("name", CASES)
def test_what_calls_cost(name: str, loop: str, tmp_path: Path) -> None:
    if loop == "uvloop":
        pytest.importorskip("uvloop")
    case = CASES[name]
    cost = measure(name, loop, tmp_path)
    print(cost)
    held, grew = (HELD_MS, GREW_MB) if case.calls == 1 else (TOGETHER_HELD_MS, TOGETHER_MB)
    assert all(outcome.split()[0] in case.outcomes for outcome in cost["outcomes"]), cost
    assert cost["held_ms"] <= held, cost
    assert cost["grew_mb"] <= grew, cost
    assert cost["took_s"] <= TIMEOUT + 0.5, cost
    if not any(outcome.startswith("ok") for outcome in cost["outcomes"]):
        # A connection that worked may be kept; the server answered these well enough for one, or cut them short.
        assert cost["sockets_left"] <= (1 if "foreign_point" in cost["outcomes"] else 0), cost
