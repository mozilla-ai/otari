"""Every ``pg_stat_statements`` aggregate in the load test applies the shared exclusion list."""

from __future__ import annotations

import ast
import re
from pathlib import Path

AB_PY = Path(__file__).resolve().parents[2] / "loadtest" / "ab.py"
AGGREGATE = "FROM pg_stat_statements"
EXCLUSION = "NOT LIKE ALL(%s)"
SHARED_LIST = "FOREIGN_KEY_CHECKS"
RUN_OF_SPACE = re.compile(r"\s+")


def _collapsed(text: str) -> str:
    return RUN_OF_SPACE.sub(" ", text)


def _execute_source(node: ast.AST, source: str) -> str | None:
    """The collapsed source of ``node`` where it is an ``execute`` call, else None."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "execute":
        return None
    segment = ast.get_source_segment(source, node)
    return None if segment is None else _collapsed(segment)


def _aggregate_calls() -> list[str]:
    """The source of each ``execute`` call in ``loadtest/ab.py`` that reads ``pg_stat_statements``.

    Whitespace is collapsed first, so the layout of a call's SQL cannot hide it from this search.
    """
    source = AB_PY.read_text()
    found = (_execute_source(node, source) for node in ast.walk(ast.parse(source)))
    return [call for call in found if call is not None and AGGREGATE in call]


def test_every_aggregate_is_found() -> None:
    """A rule checked over a set found by search is vacuous when the search finds nothing."""
    assert len(_aggregate_calls()) >= 2, f"no pg_stat_statements aggregate found in {AB_PY.name}"


def test_every_aggregate_applies_the_shared_exclusion() -> None:
    """One list of excluded shapes, bound by every aggregate, so none carries a copy of its own."""
    missing = [call for call in _aggregate_calls() if EXCLUSION not in call or SHARED_LIST not in call]
    assert not missing, f"{len(missing)} aggregate(s) in {AB_PY.name} do not bind {SHARED_LIST}"
