"""The registry of tools the gateway runs itself.

The one list of tools a model can call that the gateway answers instead of the caller.
It is a literal tuple edited by hand: nothing is discovered and nothing registers itself on import.
Each entry names the ``BuiltinTool`` its own module declares, so nothing is built here.
"""

from collections.abc import Mapping

from gateway.services.tools import _code_execution_tool, _file_search_responses, _web_fetch_tool, _web_search_tool
from gateway.services.tools._builtin_tool import BuiltinTool
from gateway.services.tools._file_search_declaration import FILE_SEARCH_TOOL_NAME
from gateway.services.tools._native import Dialect, NativeRendering

BUILTIN_TOOLS: tuple[BuiltinTool, ...] = (_web_search_tool.TOOL, _web_fetch_tool.TOOL, _code_execution_tool.TOOL)

# Tools a request admits on its own declaration rather than on a deployment backend, so they are not
# among ``BUILTIN_TOOLS``, whose provider, pricing and listing questions they have no answer to.
# Their calls are still announced natively.
_ADMITTED_TOOL_RENDERINGS: Mapping[str, Mapping[Dialect, NativeRendering]] = {
    FILE_SEARCH_TOOL_NAME: {Dialect.RESPONSES: _file_search_responses.RENDERING},
}


def native_rendering(name: str, dialect: Dialect) -> NativeRendering | None:
    """How ``name``'s gateway-run calls are announced in ``dialect``, or ``None`` where they are not.

    ``None`` covers both a tool with nothing to announce in that dialect and a name
    the gateway does not run at all, such as one an MCP server supplied.
    """
    for tool in BUILTIN_TOOLS:
        if tool.name == name:
            return tool.native.get(dialect)
    return _ADMITTED_TOOL_RENDERINGS.get(name, {}).get(dialect)
