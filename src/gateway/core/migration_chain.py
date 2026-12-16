import ast
from pathlib import Path

from alembic.script import Script, ScriptDirectory
from alembic.util import CommandError


def _table_name_argument(call: ast.Call, position: int, keyword: str) -> ast.expr | None:
    if len(call.args) > position:
        return call.args[position]
    return next((argument.value for argument in call.keywords if argument.arg == keyword), None)


def tables_created_by(script: Script) -> frozenset[str]:
    """A revision must name each table with a string literal or module-level constant, or its
    ownership cannot be read.
    """
    tree = ast.parse(Path(script.path).read_text(encoding="utf-8"), filename=script.path)
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr == "create_table":
            argument = _table_name_argument(node, 0, "table_name")
        elif node.func.attr == "rename_table":
            argument = _table_name_argument(node, 1, "new_table_name")
        else:
            continue
        if isinstance(argument, ast.Constant):
            name = argument.value
        elif isinstance(argument, ast.Name):
            name = getattr(script.module, argument.id, None)
        else:
            name = None
        if not isinstance(name, str):
            written = ast.unparse(argument) if argument is not None else "no name"
            msg = (
                f"Revision {script.revision} names a table with {written}, which is neither a string nor a "
                "module-level constant, so autogenerate cannot tell whether the table belongs to otari's chain."
            )
            raise CommandError(msg)
        names.add(name)
    return frozenset(names)


def tables_the_chain_creates(scripts: ScriptDirectory) -> frozenset[str]:
    return frozenset(name for script in scripts.walk_revisions() for name in tables_created_by(script))
