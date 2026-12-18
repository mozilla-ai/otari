from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Literal, cast

from anthropic.types import (
    CodeExecutionOutputBlock,
    CodeExecutionResultBlock,
    CodeExecutionToolResultBlock,
    CodeExecutionToolResultError,
    ServerToolUseBlock,
)

from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME, CodeExecution
from gateway.services.tools._code_execution_declarations import native_code_execution_dialect
from gateway.services.tools._native import SERVER_TOOL_USE_ID_PREFIX, Dialect, Refusal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._native import NativeCall


def _execution_blocks(execution: CodeExecution) -> list[Any]:
    tool_use_id = f"{SERVER_TOOL_USE_ID_PREFIX}{uuid.uuid4().hex}"
    content: CodeExecutionResultBlock | CodeExecutionToolResultError
    if execution.result is None:
        content = CodeExecutionToolResultError(
            type="code_execution_tool_result_error",
            error_code="invalid_tool_input" if execution.invalid_input else "unavailable",
        )
    else:
        result = execution.result.content
        content = CodeExecutionResultBlock(
            type="code_execution_result",
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.return_code if result.return_code is not None else 0,
            # The ids are the ones ``/v1/files`` serves, not the sandbox's own.
            content=[
                CodeExecutionOutputBlock(type="code_execution_output", file_id=file_id)
                for file_id in execution.file_ids.values()
            ],
        )
    return [
        ServerToolUseBlock(
            id=tool_use_id,
            name=cast('Literal["code_execution"]', CODE_EXECUTION_TOOL_NAME),
            input={"code": execution.code},
            type="server_tool_use",
        ),
        CodeExecutionToolResultBlock(tool_use_id=tool_use_id, type="code_execution_tool_result", content=content),
    ]


class MessagesCodeExecutionRendering:
    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        return native_code_execution_dialect(tool_entry) is Dialect.MESSAGES

    def started(self, call: NativeCall) -> list[Any]:
        return []

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        """The executions come from a buffer a loop drains right after each call it awaited, so they
        are this call's.
        """
        del call
        take_executions = getattr(pool, "take_executions", None)
        if take_executions is None:
            return []
        return [block for execution in take_executions() for block in _execution_blocks(execution)]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        del call
        if reason is not Refusal.INVALID_INPUT:
            return []
        return _execution_blocks(CodeExecution(code="", result=None, invalid_input=True))


RENDERING = MessagesCodeExecutionRendering()
