"""Every ``pg_stat_statements`` aggregate in the load test applies the shared exclusion list."""

from __future__ import annotations

import ast
from pathlib import Path

AB_PY = Path(__file__).resolve().parents[2] / "loadtest" / "ab.py"
AGGREGATE = "FROM pg_stat_statements"
EXCLUSION = "NOT LIKE ALL(%s)"


def _aggregate_queries() -> list[str]:
    """The SQL literals in ``loadtest/ab.py`` that read ``pg_stat_statements``."""
    return [
        node.value
        for node in ast.walk(ast.parse(AB_PY.read_text()))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and AGGREGATE in node.value
    ]


def test_both_aggregates_are_found() -> None:
    """A rule checked over a set found by search is vacuous when the search finds nothing."""
    assert len(_aggregate_queries()) >= 2, f"no pg_stat_statements aggregate found in {AB_PY.name}"


def test_every_aggregate_applies_the_shared_exclusion() -> None:
    """One list of excluded statement shapes, so a second aggregate cannot carry its own."""
    missing = [query for query in _aggregate_queries() if EXCLUSION not in query]
    assert not missing, f"{len(missing)} aggregate(s) in {AB_PY.name} do not apply FOREIGN_KEY_CHECKS"
