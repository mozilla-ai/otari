"""Wire reporting for provider-generated files the inference reply names."""

import json
from collections.abc import Callable, Iterable
from typing import Any

from fastapi import HTTPException, Request, Response

from gateway.core.config import REPORT_UNAVAILABLE_FILES_HEADER, UNAVAILABLE_FILES_HEADER
from gateway.services.files import SandboxFileBridge
from gateway.types.provider_file import ProviderFile

_HEADER_LIMIT = 4096
_EVENT = "otari.unavailable_files"


def report_unavailable_files(request: Request, invalid: Callable[[str], HTTPException]) -> bool:
    """Validate the optional streaming opt-in before either inference path starts."""
    value = ",".join(request.headers.getlist(REPORT_UNAVAILABLE_FILES_HEADER)).strip(" \t")
    if value and value != "1":
        raise invalid(f"Send 1 or omit the {REPORT_UNAVAILABLE_FILES_HEADER} header.")
    return value == "1"


def _header_payload(file_ids: list[str], *, truncated: bool) -> str:
    return json.dumps({"file_ids": file_ids, "truncated": truncated}, ensure_ascii=True, separators=(",", ":"))


def unavailable_files_header(file_ids: list[str]) -> str:
    """Encode the longest prefix that fits the ASCII header value."""
    full = _header_payload(file_ids, truncated=False)
    if len(full) <= _HEADER_LIMIT:
        return full
    remaining = _HEADER_LIMIT - len(_header_payload([], truncated=True))
    for index, file_id in enumerate(file_ids):
        remaining -= len(json.dumps(file_id, ensure_ascii=True)) + (1 if index else 0)
        if remaining < 0:
            return _header_payload(file_ids[:index], truncated=True)
    return _header_payload(file_ids, truncated=True)


def eligible_for_file_header(dialect: str, result: Any, response: Response) -> bool:
    return 200 <= (response.status_code or 200) < 300 and (
        dialect == "messages"
        or (dialect == "responses" and getattr(result, "status", None) in ("completed", "incomplete"))
    )


class UnavailableFiles:
    """Ordered references in client-visible provider replies, checked just before delivery."""

    def __init__(self, dialect: str, bridge: SandboxFileBridge | None) -> None:
        self._dialect = dialect
        self._bridge = bridge
        self._ids: dict[str, None] = {}

    def record(self, files: Iterable[ProviderFile]) -> None:
        self._ids.update(dict.fromkeys(file.file_id for file in files))

    async def _unavailable(self) -> list[str]:
        if not self._ids:
            return []
        available = await self._bridge.available_output_ids(self._ids.keys()) if self._bridge is not None else set()
        if available is None:
            return []
        return [file_id for file_id in self._ids if file_id not in available]

    async def add_header(self, response: Response) -> None:
        if file_ids := await self._unavailable():
            response.headers[UNAVAILABLE_FILES_HEADER] = unavailable_files_header(file_ids)

    def ends_stream(self, chunk: Any) -> bool:
        if not self._ids:
            return False
        kind = chunk.get("type") if isinstance(chunk, dict) else getattr(chunk, "type", None)
        if self._dialect == "messages":
            return kind == "message_stop"
        return self._dialect == "responses" and kind in {"response.completed", "response.incomplete"}

    async def terminal_prefix(self) -> str:
        if file_ids := await self._unavailable():
            data = json.dumps({"type": _EVENT, "file_ids": file_ids, "truncated": False}, separators=(",", ":"))
            return f"event: {_EVENT}\ndata: {data}\n\n"
        return ""
