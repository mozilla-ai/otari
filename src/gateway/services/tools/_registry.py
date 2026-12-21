from collections.abc import Mapping

from gateway.services.tools import _code_execution_tool, _file_search_responses, _web_fetch_tool, _web_search_tool
from gateway.services.tools._builtin_tool import BuiltinTool
from gateway.services.tools._file_search_declaration import FILE_SEARCH_TOOL_NAME
from gateway.services.tools._native import Dialect, NativeRendering

BUILTIN_TOOLS: tuple[BuiltinTool, ...] = (_web_search_tool.TOOL, _web_fetch_tool.TOOL, _code_execution_tool.TOOL)

# Admitted on the request's own declaration rather than a deployment backend, so not among
# ``BUILTIN_TOOLS``, whose provider, pricing and listing questions they have no answer to.
_ADMITTED_TOOL_RENDERINGS: Mapping[str, Mapping[Dialect, NativeRendering]] = {
    FILE_SEARCH_TOOL_NAME: {Dialect.RESPONSES: _file_search_responses.RENDERING},
}


def native_rendering(name: str, dialect: Dialect) -> NativeRendering | None:
    for tool in BUILTIN_TOOLS:
        if tool.name == name:
            return tool.native.get(dialect)
    return _ADMITTED_TOOL_RENDERINGS.get(name, {}).get(dialect)
