from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from gateway.services.tools._chat_tool_calls import capped, chat_entry, refusal_error
from gateway.services.tools._code_execution_responses import CODE_INTERPRETER_CALL_ID_PREFIX
from gateway.services.tools._native import Refusal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.sandbox_backend import CodeExecution
    from gateway.services.tools._native import NativeCall


class ChatCodeExecutionRendering:
    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        del tool_entry
        return True

    def started(self, call: NativeCall) -> list[Any]:
        return [_entry(call, "in_progress")]

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        take_executions = getattr(pool, "take_executions", None)
        executions: list[CodeExecution] = take_executions() if take_executions is not None else []
        execution = executions[-1] if executions else None
        if execution is None or execution.result is None:
            return [_entry(call, "failed")]
        result = execution.result.content
        stdout, stdout_cut = capped(result.stdout)
        stderr, stderr_cut = capped(result.stderr)
        exit_code = result.return_code or 0
        return [
            _entry(
                call,
                "completed" if exit_code == 0 and not call.failed else "failed",
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                file_ids=list(execution.file_ids.values()) or None,
                truncated=(stdout_cut or stderr_cut) or None,
            )
        ]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        if reason is not Refusal.INVALID_INPUT:
            return []
        return [_entry(call, "failed", error=refusal_error(reason))]


def _entry(call: NativeCall, status: Literal["in_progress", "completed", "failed"], **fields: Any) -> dict[str, Any]:
    code = call.arguments.get("code")
    return chat_entry(
        call,
        id_prefix=CODE_INTERPRETER_CALL_ID_PREFIX,
        kind="code_execution",
        status=status,
        code=code if isinstance(code, str) else None,
        **fields,
    )


RENDERING = ChatCodeExecutionRendering()
