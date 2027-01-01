"""Otari Files: a caller's files addressed by path, over REST and as an MCP server.

The same stored files the Files API serves, given a path in their owner's tree
so a harness can read and rewrite them by name. Skills sit at
``skills/<name>/SKILL.md``, which is what lets every harness a person points
at Otari reach one set of them.

Beside each person's tree, a workspace has a shared one (``shared=true``),
such as a team's skills library: every member and every key in the workspace
reads it, and only a workspace or organization owner or admin changes it, from
the dashboard.

A path lives in one workspace, the API key's, so the master key is refused
here: it acts in no single workspace.

The MCP endpoint speaks the Streamable HTTP transport statelessly: every
JSON-RPC request is a POST answered with one JSON body, and there is no
server-to-client stream, so a GET is refused as the transport allows.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from gateway.api.deps import (
    FileServiceDep,
    SessionFileScopeDep,
    SessionFilesWritableDep,
    SessionFileWriterScopeDep,
    get_config,
    verify_api_key_or_master_key,
    verify_master_key,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import attachment_disposition, bounded_body
from gateway.core.config import GatewayConfig
from gateway.core.surface import Surface
from gateway.exceptions import TenancyError
from gateway.exceptions.files_exceptions import FileNotServedError, FilePathNeedsWorkspaceError, FilesDisabledError
from gateway.models.api_keys import APIKey
from gateway.schemas.files import (
    FileTreeDeleted,
    FileTreeEntry,
    FileTreeFolderDeleted,
    FileTreeList,
    FileTreeMove,
    FileTreeText,
    FileTreeWrite,
)
from gateway.services.files import FileScope, FileService, FileTreePage, NewFile, SkillDocument
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from gateway.models.files import FileObject


async def _require_files_enabled(config: Annotated[GatewayConfig, Depends(get_config)]) -> None:
    """Answer like an unmounted path when the deployment serves no files."""
    if not config.files_api_enabled:
        raise FilesDisabledError


# Published by the bootstrap while ``files_api_enabled`` is on, so the dashboard
# gates its Files page on the same switch these routes answer to.
FILES_SURFACE = Surface("files")

router = APIRouter(prefix="/fs", tags=["otari-files"], dependencies=[Depends(_require_files_enabled)])
# The dashboard's view of the same tree: a signed-in person's own files in a
# workspace they belong to, behind the session rather than an API key.
session_router = APIRouter(
    prefix="/workspace-files",
    tags=["otari-files"],
    dependencies=[Depends(verify_master_key), Depends(_require_files_enabled)],
)
mcp_router = APIRouter(prefix="/mcp/files", tags=["otari-files"], dependencies=[Depends(_require_files_enabled)])

_LIST_LIMIT = 1000
# The most text one read hands a model; a bigger file is better read in the sandbox.
_MAX_READ_BYTES = 1024 * 1024
_MAX_MCP_MESSAGE_BYTES = 16 * 1024 * 1024
# The most JSON one editor save sends, read before it is parsed.
_MAX_TEXT_WRITE_BYTES = 16 * 1024 * 1024
_TEXT_TOO_LARGE = "The text is too large to save from the editor; upload the file instead"


def _scope(auth_result: tuple[APIKey | None, bool], *, shared: bool = False) -> FileScope:
    """The caller's tree, the key's user in the key's workspace, or with ``shared`` that workspace's shared tree."""
    api_key, _is_master_key = auth_result
    if api_key is None or api_key.user_id is None:
        raise FilePathNeedsWorkspaceError
    return FileScope(user_id=api_key.user_id, workspace_id=api_key.workspace_id, shared=shared)


def _key_may_write(auth_result: tuple[APIKey | None, bool]) -> bool:
    api_key, _ = auth_result
    return api_key is not None and KeyScope.FILES_WRITE in api_key.scopes


_SHARED = Query(description="Read the workspace's shared files rather than the caller's own.")
_CURSOR = Query(description="A previous page's next_cursor: the page starts after that path.")


def _listing(page: FileTreePage, *, writable: bool) -> FileTreeList:
    return FileTreeList(
        data=[FileTreeEntry.of(record) for record in page.files],
        writable=writable,
        has_more=page.next_cursor is not None,
        next_cursor=page.next_cursor,
    )


async def _one_chunk(data: bytes) -> AsyncIterator[bytes]:
    yield data


async def _write(
    files: FileService, scope: FileScope, path: str, chunks: AsyncIterator[bytes], content_type: str | None
) -> FileObject:
    return await files.store(
        NewFile(
            user_id=scope.owner,
            workspace_id=scope.workspace_id,
            filename=None,
            content_type=content_type,
            purpose="user_data",
            chunks=chunks,
            path=path,
        )
    )


async def _download(files: FileService, record: FileObject) -> Response:
    """Stream a file as an attachment, so a browser saves it rather than rendering it on Otari's origin."""
    content = await files.open(record)
    return StreamingResponse(
        content.chunks,
        media_type=content.mime_type,
        headers={"Content-Disposition": attachment_disposition((record.path or content.filename).rsplit("/", 1)[-1])},
    )


# -- REST ---------------------------------------------------------------------


@router.get("", openapi_extra=key_scope(KeyScope.FILES_READ))
async def list_tree(
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    files: FileServiceDep,
    prefix: str | None = None,
    limit: Annotated[int, Query(ge=1, le=_LIST_LIMIT)] = _LIST_LIMIT,
    shared: Annotated[bool, _SHARED] = False,
    cursor: Annotated[str | None, _CURSOR] = None,
) -> FileTreeList:
    """List the caller's files under ``prefix``, in path order, one page at a time."""
    page = await files.tree(_scope(auth_result, shared=shared), prefix=prefix, limit=limit, cursor=cursor)
    return _listing(page, writable=not shared and _key_may_write(auth_result))


@router.get("/{path:path}", response_class=StreamingResponse, openapi_extra=key_scope(KeyScope.FILES_READ))
async def read_path(
    path: str,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    files: FileServiceDep,
    shared: Annotated[bool, _SHARED] = False,
) -> Response:
    """Download the bytes of the file at ``path``."""
    return await _download(files, await files.at_path(path, _scope(auth_result, shared=shared)))


@router.put("/{path:path}", openapi_extra=key_scope(KeyScope.FILES_WRITE))
async def write_path(
    path: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    files: FileServiceDep,
) -> FileTreeEntry:
    """Write the request body to ``path``, replacing whatever was there."""
    record = await _write(
        files, _scope(auth_result), path, raw_request.stream(), raw_request.headers.get("content-type")
    )
    return FileTreeEntry.of(record)


@router.delete("/{path:path}", openapi_extra=key_scope(KeyScope.FILES_WRITE))
async def delete_path(
    path: str,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    files: FileServiceDep,
) -> FileTreeDeleted:
    """Remove the file at ``path``."""
    return FileTreeDeleted(path=await files.discard_at(path, _scope(auth_result)))


# -- Dashboard ----------------------------------------------------------------


@session_router.get("")
async def list_session_tree(
    scope: SessionFileScopeDep,
    writable: SessionFilesWritableDep,
    files: FileServiceDep,
    prefix: str | None = None,
    limit: Annotated[int, Query(ge=1, le=_LIST_LIMIT)] = _LIST_LIMIT,
    cursor: Annotated[str | None, _CURSOR] = None,
) -> FileTreeList:
    """List the signed-in person's files in the workspace, or with ``shared`` the workspace's, in path order."""
    return _listing(await files.tree(scope, prefix=prefix, limit=limit, cursor=cursor), writable=writable)


@session_router.get("/content")
async def read_session_file(path: str, scope: SessionFileScopeDep, files: FileServiceDep) -> FileTreeText:
    """Read the signed-in person's file at ``path`` as text."""
    record = await files.at_path(path, scope)
    text = await files.read_text(record, max_bytes=_MAX_READ_BYTES)
    return FileTreeText(path=record.path or path, bytes=record.bytes, mime_type=record.mime_type, text=text)


@session_router.put(
    "/content",
    responses={413: {"description": "The body is larger than an editor save may be; upload the file instead."}},
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": FileTreeWrite.model_json_schema()}},
        }
    },
)
async def write_session_file(
    path: str, raw_request: Request, scope: SessionFileWriterScopeDep, files: FileServiceDep
) -> FileTreeEntry:
    """Write ``content`` to ``path`` in the signed-in person's tree, replacing whatever was there."""
    # Read under a ceiling before it is parsed, since the per-file cap only
    # applies once the text is on its way to the store.
    raw = await bounded_body(raw_request, _MAX_TEXT_WRITE_BYTES, _TEXT_TOO_LARGE).body()
    try:
        body = FileTreeWrite.model_validate_json(raw)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors(include_url=False)) from None
    record = await _write(files, scope, path, _one_chunk(body.content.encode("utf-8")), None)
    return FileTreeEntry.of(record)


@session_router.get("/raw", response_class=StreamingResponse)
async def download_session_file(path: str, scope: SessionFileScopeDep, files: FileServiceDep) -> Response:
    """Download the bytes of the signed-in person's file at ``path``."""
    return await _download(files, await files.at_path(path, scope))


@session_router.put("/raw")
async def upload_session_file(
    path: str, raw_request: Request, scope: SessionFileWriterScopeDep, files: FileServiceDep
) -> FileTreeEntry:
    """Write the request body, as sent, to ``path`` in the signed-in person's tree."""
    record = await _write(files, scope, path, raw_request.stream(), raw_request.headers.get("content-type"))
    return FileTreeEntry.of(record)


@session_router.post("/move")
async def move_session_file(
    body: FileTreeMove, scope: SessionFileWriterScopeDep, files: FileServiceDep
) -> FileTreeEntry:
    """Move the signed-in person's file at ``body.path`` to ``body.to``, replacing whatever is there."""
    return FileTreeEntry.of(await files.move(body.path, body.to, scope))


@session_router.delete("/folder")
async def delete_session_folder(
    path: str, scope: SessionFileWriterScopeDep, files: FileServiceDep
) -> FileTreeFolderDeleted:
    """Remove the signed-in person's folder at ``path`` and every file under it."""
    folder, count = await files.discard_folder(path, scope)
    return FileTreeFolderDeleted(path=folder, files=count)


@session_router.delete("/content")
async def delete_session_file(path: str, scope: SessionFileWriterScopeDep, files: FileServiceDep) -> FileTreeDeleted:
    """Remove the signed-in person's file at ``path``."""
    return FileTreeDeleted(path=await files.discard_at(path, scope))


# -- MCP ----------------------------------------------------------------------

_SERVER_INFO = {"name": "otari-files", "title": "Otari Files", "version": "0.1.0"}
_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_INSTRUCTIONS = (
    "Otari Files is the user's own file store, shared by every coding harness and model they use through Otari. "
    "Skills live at skills/<name>/SKILL.md: call list_skills early, and load_skill when a task matches one. "
    "The user's workspace also has shared files every member reads, such as the team's skills and AGENTS.md: "
    "list_skills includes its skills, and list_files and read_file reach it with workspace set to true."
)

_PATH = {"type": "string", "description": "Path in the user's tree, such as AGENTS.md"}
_WORKSPACE = {
    "type": "boolean",
    "description": "Read the workspace's shared files, which every member reads, instead of the user's own",
}
_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_skills",
        "description": (
            "List the skills in the user's Otari Files and in their workspace's shared files, with what each is for."
        ),
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "load_skill",
        "description": (
            "Read a skill's SKILL.md instructions and list the other files it ships with. "
            "The user's own skill wins over a workspace skill of the same name."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "The skill's name, as list_skills gives it"}},
            "required": ["name"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "list_files",
        "description": "List the user's files under a path prefix, or every file when the prefix is empty.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prefix": {"type": "string", "description": "Path prefix, such as skills/"},
                "workspace": _WORKSPACE,
                "cursor": {"type": "string", "description": "Where to resume, as a previous call ended"},
            },
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "read_file",
        "description": "Read a text file from the user's Otari Files, or from their workspace's shared files.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": _PATH, "workspace": _WORKSPACE},
            "required": ["path"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "write_file",
        "description": "Write a text file to the user's Otari Files, replacing any file at that path.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": _PATH, "content": {"type": "string", "description": "The whole new text"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "delete_file",
        "description": "Delete a file from the user's Otari Files.",
        "inputSchema": {"type": "object", "properties": {"path": _PATH}, "required": ["path"]},
        "annotations": {"destructiveHint": True},
    },
]


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _rpc_error(msg_id: Any, code: int, message: str, http_status: int = status.HTTP_200_OK) -> JSONResponse:
    body = {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}
    return JSONResponse(body, status_code=http_status)


def _text(text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _arg(arguments: dict[str, Any], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str):
        raise _RpcError(-32602, f"'{name}' must be a string")
    return value


_WRITE_TOOLS = frozenset({"write_file", "delete_file"})


def _in_workspace(arguments: dict[str, Any], scope: FileScope) -> FileScope:
    """The tree a read names: the user's own, or the workspace's shared one when ``workspace`` is true."""
    return replace(scope, shared=arguments.get("workspace") is True)


async def _skill(files: FileService, name: str, scope: FileScope) -> tuple[SkillDocument, bool]:
    """The user's own skill ``name``, or the workspace's when they keep none, and whether it is the workspace's."""
    try:
        return await files.skill(name, scope), False
    except FileNotServedError:
        return await files.skill(name, replace(scope, shared=True)), True


async def _call_tool(
    name: str, arguments: dict[str, Any], files: FileService, scope: FileScope, *, may_write: bool
) -> dict[str, Any]:
    if name in _WRITE_TOOLS and not may_write:
        return _text("This API key may read Otari Files but not change them (it lacks files:write).", is_error=True)
    if name == "list_skills":
        own = await files.skills(scope)
        names = {s.name for s in own}
        shared = [s for s in await files.skills(replace(scope, shared=True)) if s.name not in names]
        if not own and not shared:
            return _text("No skills yet. A skill is a skills/<name>/SKILL.md file.")
        lines = [f"- {s.name}: {s.description or '(no description)'}" for s in own]
        lines += [f"- {s.name} (workspace): {s.description or '(no description)'}" for s in shared]
        return _text("\n".join(lines))
    if name == "load_skill":
        skill, from_workspace = await _skill(files, _arg(arguments, "name"), scope)
        listing = "\n".join(f"- {p}" for p in skill.files) or "(none)"
        if skill.more_files:
            listing += "\n(more files follow; list them with list_files)"
        how = "read_file with workspace set to true" if from_workspace else "read_file"
        return _text(f"{skill.instructions}\n\n---\nOther files in this skill (read with {how}):\n{listing}")
    if name == "list_files":
        prefix, cursor = arguments.get("prefix"), arguments.get("cursor")
        page = await files.tree(
            _in_workspace(arguments, scope),
            prefix=prefix if isinstance(prefix, str) else None,
            cursor=cursor if isinstance(cursor, str) else None,
        )
        if not page.files:
            return _text("No files.")
        lines = [f"{r.path}\t{r.bytes} bytes" for r in page.files]
        if page.next_cursor is not None:
            lines.append(f"(more files follow: call list_files again with cursor set to {page.next_cursor})")
        return _text("\n".join(lines))
    if name == "read_file":
        tree = _in_workspace(arguments, scope)
        record = await files.at_path(_arg(arguments, "path"), tree)
        text = await files.read_text(record, max_bytes=_MAX_READ_BYTES)
        if text is None:
            attach = "" if tree.shared else f" Attach it to a request by its file ID, {record.id}."
            return _text(
                f"{record.path} is {record.bytes} bytes of {record.mime_type}, not readable as text here.{attach}",
                is_error=True,
            )
        return _text(text)
    if name == "write_file":
        data = _arg(arguments, "content").encode("utf-8")
        record = await _write(files, scope, _arg(arguments, "path"), _one_chunk(data), None)
        return _text(f"Wrote {record.path} ({record.bytes} bytes).")
    if name == "delete_file":
        path = await files.discard_at(_arg(arguments, "path"), scope)
        return _text(f"Deleted {path}.")
    raise _RpcError(-32602, f"Unknown tool: {name}")


async def _dispatch(
    method: str, params: dict[str, Any], files: FileService, scope: FileScope, *, may_write: bool
) -> dict[str, Any]:
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in _PROTOCOL_VERSIONS else _PROTOCOL_VERSIONS[1]
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": _SERVER_INFO,
            "instructions": _INSTRUCTIONS,
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": _TOOLS}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise _RpcError(-32602, "tools/call needs a tool name and an arguments object")
        try:
            return await _call_tool(name, arguments, files, scope, may_write=may_write)
        except TenancyError as exc:
            # A missing file or a bad path is the model's to correct, so it
            # comes back as a tool result rather than a protocol error.
            return _text(exc.message, is_error=True)
    raise _RpcError(-32601, f"Method not found: {method}")


@mcp_router.post("", openapi_extra=key_scope(KeyScope.FILES_READ))
async def files_mcp(
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    files: FileServiceDep,
) -> Response:
    """Answer one MCP JSON-RPC message over the Streamable HTTP transport, statelessly."""
    scope = _scope(auth_result)
    body = await bounded_body(raw_request, _MAX_MCP_MESSAGE_BYTES, "MCP message too large").body()
    try:
        message = json.loads(body)
    except ValueError:
        return _rpc_error(None, -32700, "Parse error", status.HTTP_400_BAD_REQUEST)
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _rpc_error(None, -32600, "Invalid request: send one JSON-RPC 2.0 object", status.HTTP_400_BAD_REQUEST)
    if "method" not in message:
        # A response or an error from the client: nothing here asked for one.
        return Response(status_code=status.HTTP_202_ACCEPTED)
    msg_id = message.get("id")
    if msg_id is None:
        return Response(status_code=status.HTTP_202_ACCEPTED)
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return _rpc_error(msg_id, -32602, "params must be an object")
    try:
        result = await _dispatch(str(message["method"]), params, files, scope, may_write=_key_may_write(auth_result))
    except _RpcError as exc:
        return _rpc_error(msg_id, exc.code, exc.message)
    return JSONResponse({"jsonrpc": "2.0", "id": msg_id, "result": result})


@mcp_router.get("", include_in_schema=False)
@mcp_router.delete("", include_in_schema=False)
async def files_mcp_no_stream() -> Response:
    """No server-to-client stream and no session to end: this server is stateless."""
    return Response(status_code=status.HTTP_405_METHOD_NOT_ALLOWED, headers={"Allow": "POST"})
