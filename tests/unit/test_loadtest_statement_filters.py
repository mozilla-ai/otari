"""How the load test counts the SQL statements of a request."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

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


def _namespace() -> dict[str, Any]:
    """``_statements`` and what it uses: importing ab.py needs clients the unit tests do not install."""
    needed = {"_r", "_statements", "MIN_STATEMENT_INCREASE", "TRANSACTION_CONTROL", "VARIANTS"}
    tree = ast.parse(AB_PY.read_text())
    tree.body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in needed)
        or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in needed)
    ]
    namespace: dict[str, Any] = {"json": json, "Path": Path}
    exec(compile(tree, str(AB_PY), "exec"), namespace)
    return namespace


def test_an_added_statement_that_starts_like_another_is_a_regression(tmp_path: Path) -> None:
    read = "SELECT " + ", ".join(f"users.column_{n}" for n in range(20)) + " FROM users WHERE id = $1"
    (tmp_path / "statements-base-direct.json").write_text(json.dumps([[1.0, read]]))
    (tmp_path / "statements-head-direct.json").write_text(json.dumps([[1.0, read], [1.0, f"{read} FOR UPDATE"]]))

    judged = _namespace()["_statements"](tmp_path, "direct")

    assert (judged["base"], judged["head"], judged["verdict"]) == (1.0, 2.0, "regression")


def test_statements_saved_with_the_same_text_are_added_up(tmp_path: Path) -> None:
    read = "SELECT users.id FROM users"
    (tmp_path / "statements-base-direct.json").write_text(json.dumps([[1.0, read]]))
    (tmp_path / "statements-head-direct.json").write_text(json.dumps([[2.0, read], [1.0, read]]))

    judged = _namespace()["_statements"](tmp_path, "direct")

    assert (judged["base"], judged["head"], judged["verdict"]) == (1.0, 3.0, "regression")
