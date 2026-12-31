from __future__ import annotations

import uuid
from functools import partial
from typing import TYPE_CHECKING, Any

from openai.types.responses import ResponseCodeInterpreterToolCall
from openai.types.responses.response_code_interpreter_tool_call import OutputImage, OutputLogs

from gateway.core.media_types import guess_mime_type
from gateway.core.usage import folded_completed_code_containers
from gateway.services.sandbox_backend import CodeExecution
from gateway.services.tools._code_execution_declarations import native_code_execution_dialect
from gateway.services.tools._native import Dialect, Refusal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._native import NativeCall

# OpenAI issues ``ci_`` ids, so a reserved prefix tells an echoed item apart from one describing a
# run OpenAI's own interpreter did.
CODE_INTERPRETER_CALL_ID_PREFIX = "otari_ci_"


def _provider_code_container(item: Any, *, completed_only: bool = False) -> str | None:
    """The container of one provider code_interpreter_call item, or None for any other item."""
    field = item.get if isinstance(item, dict) else partial(getattr, item)
    container_id = field("container_id", None)
    if (
        field("type", None) == "code_interpreter_call"
        and not str(field("id", None) or "").startswith(CODE_INTERPRETER_CALL_ID_PREFIX)
        and isinstance(container_id, str)
        and container_id
        and not (completed_only and field("status", None) not in (None, "completed"))
    ):
        return container_id
    return None


def provider_code_containers(response: Any, *, completed_only: bool = False) -> set[str]:
    """The containers OpenAI ran code in, one session each, since its usage counts none.

    OpenAI bills a container per session, however many calls ran in it, so its
    own ``code_interpreter_call`` items are counted by container.
    """
    containers: set[str] = set()
    for item in getattr(response, "output", None) or []:
        container_id = _provider_code_container(item, completed_only=completed_only)
        if container_id is not None:
            containers.add(container_id)
    return containers


def provider_stream_code_containers(chunk: Any) -> set[str]:
    """The provider code-execution containers a Responses stream event shows.

    A completed response.output_item.done carries its item before the terminal
    event carries usage, so a stream cut in between still shows the session.
    Events that carry a whole response are read like that response.
    """
    containers: set[str] = set()
    if getattr(chunk, "type", None) == "response.output_item.done":
        item = getattr(chunk, "item", None)
        container_id = _provider_code_container(item, completed_only=True) if item is not None else None
        if container_id is not None:
            containers.add(container_id)
    response_obj = getattr(chunk, "response", None)
    if response_obj is not None:
        containers.update(provider_code_containers(response_obj, completed_only=True))
        containers.update(folded_completed_code_containers(getattr(response_obj, "usage", None)))
    return containers


def _produced_image_outputs(execution: CodeExecution, files_base_url: str | None) -> list[OutputImage]:
    """OpenAI's only shape for a produced file here is a URL, so an image is announced as the
    address Otari serves it from.
    """
    if not files_base_url:
        return []
    return [
        OutputImage(type="image", url=f"{files_base_url}/{file_id}/content")
        for filename, file_id in execution.file_ids.items()
        if guess_mime_type(filename).startswith("image/")
    ]


def _code_interpreter_call_item(
    execution: CodeExecution, container_id: str, files_base_url: str | None = None
) -> ResponseCodeInterpreterToolCall:
    outputs: list[OutputLogs | OutputImage] | None = None
    status: str = "failed"
    if execution.result is not None:
        result = execution.result.content
        logs = "".join(part for part in (result.stdout, result.stderr) if part)
        outputs = [OutputLogs(type="logs", logs=logs)] if logs else None
        images = _produced_image_outputs(execution, files_base_url)
        if images:
            outputs = [*(outputs or []), *images]
        status = "completed" if result.return_code in (None, 0) else "failed"
    return ResponseCodeInterpreterToolCall(
        id=f"{CODE_INTERPRETER_CALL_ID_PREFIX}{uuid.uuid4().hex}",
        code=execution.code,
        container_id=container_id,
        outputs=outputs,
        status=status,  # type: ignore[arg-type]
        type="code_interpreter_call",
    )


class ResponsesCodeExecutionRendering:
    def declared(self, tool_entry: Mapping[str, Any] | None) -> bool:
        return native_code_execution_dialect(tool_entry) is Dialect.RESPONSES

    def started(self, call: NativeCall) -> list[Any]:
        return []

    def ran(self, call: NativeCall, pool: ToolBackend) -> list[Any]:
        """A loop drains the buffer right after each call it awaited, so the items land at that
        call's place among the batch's other native items.
        """
        del call
        take_executions = getattr(pool, "take_executions", None)
        if take_executions is None:
            return []
        container_id = str(getattr(pool, "container_id", "") or "")
        files_base_url = getattr(pool, "files_base_url", None)
        return [_code_interpreter_call_item(execution, container_id, files_base_url) for execution in take_executions()]

    def refused(self, call: NativeCall, reason: Refusal) -> list[Any]:
        del call
        if reason is not Refusal.INVALID_INPUT:
            return []
        return [_code_interpreter_call_item(CodeExecution(code="", result=None, invalid_input=True), "")]


RENDERING = ResponsesCodeExecutionRendering()
