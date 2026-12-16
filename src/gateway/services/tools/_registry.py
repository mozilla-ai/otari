from gateway.services.tools import _code_execution_tool, _web_fetch_tool, _web_search_tool
from gateway.services.tools._builtin_tool import BuiltinTool
from gateway.services.tools._native import Dialect, NativeRendering

BUILTIN_TOOLS: tuple[BuiltinTool, ...] = (_web_search_tool.TOOL, _web_fetch_tool.TOOL, _code_execution_tool.TOOL)


def native_rendering(name: str, dialect: Dialect) -> NativeRendering | None:
    for tool in BUILTIN_TOOLS:
        if tool.name == name:
            return tool.native.get(dialect)
    return None
