"""OpenAI discards a container 20 minutes after its last use; Gemini answers with the bytes
themselves, stored under an ID of Otari's own.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Awaitable, Callable, Iterable
from datetime import timedelta
from typing import Any

from anthropic.types import CodeExecutionOutputBlock
from any_llm import LLMProvider

from gateway.services.tools import SERVER_TOOL_USE_ID_PREFIX
from gateway.types.provider_file import ProviderFile

# Anthropic's Files API takes an expiry between one hour and 90 days, so a copy cannot be asked for
# less than an hour.
_MINIMUM_COPY_LIFETIMES = {LLMProvider.ANTHROPIC: timedelta(hours=1), LLMProvider.OPENAI: timedelta(hours=1)}


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _anthropic_files_in(blocks: list[Any]) -> list[ProviderFile]:
    files: dict[str, ProviderFile] = {}
    for block in blocks:
        if str(_field(block, "tool_use_id") or "").startswith(SERVER_TOOL_USE_ID_PREFIX):
            continue
        content = _field(block, "content")
        for output in _field(content, "content") or []:
            file_id = _field(output, "file_id")
            if isinstance(file_id, str) and file_id and file_id not in files:
                files[file_id] = ProviderFile(file_id=file_id)
    return list(files.values())


def anthropic_produced_files(result: Any) -> list[ProviderFile]:
    """Both variants of the tool name their outputs in a block of their own and give no filename, so
    the shape is matched, not a block name.
    """
    return _anthropic_files_in(_field(result, "content") or [])


def _cited_files(annotations: Iterable[Any]) -> list[ProviderFile]:
    files: dict[str, ProviderFile] = {}
    for note in annotations:
        if _field(note, "type") != "container_file_citation":
            continue
        file_id = _field(note, "file_id")
        if not isinstance(file_id, str) or not file_id or file_id in files:
            continue
        filename, container_id = _field(note, "filename"), _field(note, "container_id")
        files[file_id] = ProviderFile(
            file_id=file_id,
            filename=filename if isinstance(filename, str) and filename else None,
            container_id=container_id if isinstance(container_id, str) and container_id else None,
        )
    return list(files.values())


def _annotations_in(parts: Any) -> list[Any]:
    return [note for part in parts or [] for note in _field(part, "annotations") or []]


def responses_produced_files(result: Any) -> list[ProviderFile]:
    """OpenAI announces a produced file as a ``container_file_citation`` annotation carrying the
    container, name and id.
    """
    items = _field(result, "output") or []
    return _cited_files(note for item in items for note in _annotations_in(_field(item, "content")))


def produced_files_for(dialect: str, obj: Any) -> list[ProviderFile]:
    """A Messages stream delivers a server tool result whole in ``content_block_start``; a Responses
    stream can name a cited file in several places.
    """
    kind = _field(obj, "type")
    if dialect == "messages":
        if kind == "content_block_start":
            return _anthropic_files_in([_field(obj, "content_block")])
        if kind == "message_start":
            return anthropic_produced_files(_field(obj, "message"))
        return anthropic_produced_files(obj)
    if dialect == "responses":
        if kind == "response.output_text.annotation.added":
            return _cited_files([_field(obj, "annotation")])
        if kind in {"response.content_part.added", "response.content_part.done"}:
            return _cited_files(_annotations_in([_field(obj, "part")]))
        if kind in {"response.output_item.added", "response.output_item.done"}:
            return _cited_files(_annotations_in(_field(_field(obj, "item"), "content")))
        if kind in {
            "response.created",
            "response.queued",
            "response.in_progress",
            "response.completed",
            "response.incomplete",
        }:
            return responses_produced_files(_field(obj, "response"))
        return responses_produced_files(obj)
    return []


InlineOutputStore = Callable[[bytes, str], Awaitable[str | None]]


def _decoded(data: Any) -> bytes | None:
    if not isinstance(data, str) or not data:
        return None
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return None


async def _stored(data: Any, mime_type: Any, store: InlineOutputStore) -> str | None:
    decoded = _decoded(data)
    return await store(decoded, str(mime_type or "")) if decoded is not None else None


async def _store_messages_outputs(block: Any, store: InlineOutputStore) -> None:
    """An output that could not be stored stays on ``inline_outputs``, as the bytes on Chat
    Completions do.
    """
    if _field(block, "type") != "code_execution_tool_result":
        return
    result = _field(block, "content")
    extra = result if isinstance(result, dict) else getattr(result, "__pydantic_extra__", None)
    if not isinstance(extra, dict) or not isinstance(outputs := extra.get("inline_outputs"), list):
        return
    produced: list[CodeExecutionOutputBlock] = []
    unstored: list[Any] = []
    for output in outputs:
        file_id = await _stored(_field(output, "data"), _field(output, "mime_type"), store)
        if file_id is None:
            unstored.append(output)
        else:
            produced.append(CodeExecutionOutputBlock(type="code_execution_output", file_id=file_id))
    if unstored:
        extra["inline_outputs"] = unstored
    else:
        del extra["inline_outputs"]
    if not produced:
        return
    if isinstance(result, dict):
        result["content"] = [*(result.get("content") or []), *(output.model_dump() for output in produced)]
    else:
        result.content = [*(result.content or []), *produced]


async def _store_chat_outputs(extra_content: Any, store: InlineOutputStore) -> None:
    google = extra_content.get("google") if isinstance(extra_content, dict) else None
    items = google.get("code_execution") if isinstance(google, dict) else None
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("type") != "code_execution_output":
            continue
        file_id = await _stored(item.get("data"), item.get("mime_type"), store)
        if file_id is not None:
            item.pop("data", None)
            item["file_id"] = file_id


async def store_inline_outputs(dialect: str, obj: Any, store: InlineOutputStore) -> None:
    """Only Gemini returns produced files as bytes, on Chat Completions ``extra_content`` and on
    Messages ``code_execution_tool_result`` blocks.
    """
    if dialect == "messages":
        blocks = (
            [_field(obj, "content_block")] if _field(obj, "type") == "content_block_start" else _field(obj, "content")
        )
        for block in blocks or []:
            await _store_messages_outputs(block, store)
    elif dialect == "chat":
        for choice in _field(obj, "choices") or []:
            holder = _field(choice, "message") or _field(choice, "delta")
            await _store_chat_outputs(_field(holder, "extra_content"), store)


def minimum_copy_lifetime(provider: LLMProvider) -> timedelta:
    return _MINIMUM_COPY_LIFETIMES.get(provider, timedelta(0))
