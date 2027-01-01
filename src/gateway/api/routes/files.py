import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import Response, StreamingResponse
from pydantic import TypeAdapter
from starlette.types import Receive, Scope, Send

from gateway.api.deps import (
    BudgetServiceDep,
    FileServiceDep,
    get_config,
    verify_api_key_or_master_key,
    verify_api_key_or_master_key_for_upload,
)
from gateway.api.key_scopes import key_scope
from gateway.api.routes._helpers import USER_MISMATCH_END_USER_DETAIL, bounded_body
from gateway.api.routes._request_body import MULTIPART_OVERHEAD_BYTES, form_field
from gateway.core.config import END_USER_BUDGET_HEADER, GatewayConfig
from gateway.core.error_codes import USER_MISMATCH, error_headers
from gateway.exceptions.budget_exceptions import EndUserBudgetWithoutEndUserError, EndUserNotFoundError
from gateway.exceptions.files_exceptions import FilesDisabledError
from gateway.models.api_keys import APIKey
from gateway.schemas.files import (
    AnthropicFileDeleted,
    AnthropicFileList,
    AnthropicFileMetadata,
    OpenAIFileDeleted,
    OpenAIFileList,
    OpenAIFileObject,
)
from gateway.services.api_keys import names_end_user, resolve_user_id
from gateway.services.files import (
    FileContent,
    FileDialect,
    FileListing,
    FileScope,
    NewFile,
)
from gateway.streaming import close_stream_quietly
from gateway.types.key_scope import KeyScope

_FILES_BETA = "files-api-2025-04-14"


async def _refuse_files_beta(raw_request: Request) -> None:
    for header_value in raw_request.headers.getlist("anthropic-beta"):
        if _FILES_BETA in (beta.strip() for beta in header_value.split(",")):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"The {_FILES_BETA} beta is not supported: send Files API requests without it in anthropic-beta",
            )


async def _require_files_enabled(config: Annotated[GatewayConfig, Depends(get_config)]) -> None:
    """Router dependency so the refusal precedes parsing and auth, making a switched-off feature
    answer like an unmounted one.
    """
    if not config.files_api_enabled:
        raise FilesDisabledError


router = APIRouter(tags=["files"], dependencies=[Depends(_require_files_enabled), Depends(_refuse_files_beta)])

_DEFAULT_PURPOSE = "user_data"
_UPLOAD_FILE_ADAPTER: TypeAdapter[UploadFile] = TypeAdapter(UploadFile)
_STRING_ADAPTER: TypeAdapter[str] = TypeAdapter(str)
_OPTIONAL_STRING_ADAPTER: TypeAdapter[str | None] = TypeAdapter(str | None)

_FILE_UPLOAD_SCHEMA = {
    "title": "Body_files-create_file",
    "type": "object",
    "properties": {
        "file": {"contentMediaType": "application/octet-stream", "title": "File", "type": "string"},
        "purpose": {"default": _DEFAULT_PURPOSE, "title": "Purpose", "type": "string"},
        "user": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "User"},
    },
    "required": ["file"],
}

_MAX_LIST_IDS = 100

_READ_CHUNK_BYTES = 1024 * 1024


def _dialect(raw_request: Request) -> FileDialect:
    if "anthropic-version" in raw_request.headers:
        return FileDialect.ANTHROPIC
    return FileDialect.OPENAI


def _check_anthropic_list_params(raw_request: Request, page: str | None, ids: list[str] | None) -> None:
    params = raw_request.query_params
    if "after_id" in params or "before_id" in params:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="after_id and before_id are not supported: pass next_page back as page instead",
        )
    if ids is None:
        return
    if page is not None or "limit" in params:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="ids[] cannot be combined with page or limit"
        )
    if len(ids) > _MAX_LIST_IDS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"ids[] takes at most {_MAX_LIST_IDS} file IDs"
        )


def _request_workspace_id(auth_result: tuple[APIKey | None, bool]) -> uuid.UUID | None:
    """Read off the key, never a header, so callers cannot reach another workspace; None for the
    master key is deliberate (deployment-wide).
    """
    api_key, _is_master_key = auth_result
    return api_key.workspace_id if api_key is not None else None


def _resolve_user(
    auth_result: tuple[APIKey | None, bool],
    user: str | None,
    config: GatewayConfig,
) -> str:
    api_key, is_master_key = auth_result
    return resolve_user_id(
        user_id_from_request=user,
        api_key=api_key,
        is_master_key=is_master_key,
        master_key_error=HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="When using master key, 'user' field is required",
        ),
        no_api_key_error=HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key validation failed",
        ),
        no_user_error=HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key has no associated user",
        ),
        forbidden_user_error=HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=USER_MISMATCH_END_USER_DETAIL,
            headers=error_headers(USER_MISMATCH),
        ),
        reject_mismatch=config.reject_user_mismatch,
    )


async def _owner(
    auth_result: tuple[APIKey | None, bool],
    user: str | None,
    config: GatewayConfig,
    budgets: BudgetServiceDep,
    *,
    create: bool = False,
    requested_budget_id: str | None = None,
) -> str:
    """Only an upload creates the end user; any other verb naming an end user the key never used is
    a 404.
    """
    api_key, _is_master_key = auth_result
    if api_key is not None and user is not None and names_end_user(api_key, user):
        if create:
            end_user = await budgets.resolve_end_user(
                api_key=api_key, external_id=user, requested_budget_id=requested_budget_id
            )
            return end_user.user_id
        return (await budgets.get_end_user(api_key=api_key, external_id=user)).user_id
    if requested_budget_id:
        raise EndUserBudgetWithoutEndUserError()
    return _resolve_user(auth_result, user, config)


async def _scope(
    auth_result: tuple[APIKey | None, bool], user: str | None, config: GatewayConfig, budgets: BudgetServiceDep
) -> FileScope:
    return FileScope(
        user_id=await _owner(auth_result, user, config, budgets),
        workspace_id=_request_workspace_id(auth_result),
    )


async def _upload_chunks(file: UploadFile) -> AsyncIterator[bytes]:
    while chunk := await file.read(_READ_CHUNK_BYTES):
        yield chunk


def _content_disposition(filename: str) -> str:
    """filename is user-controlled, so it is emitted ASCII-sanitized plus an RFC 5987 filename* to
    prevent CRLF and quote header injection.
    """
    ascii_name = (
        "".join(c for c in filename if c.isprintable() and c not in '"\\').encode("ascii", "ignore").decode("ascii")
    )
    ascii_name = ascii_name.strip() or "download"
    encoded = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded}"


@router.post(
    "/files",
    responses={
        413: {
            "description": (
                "The upload exceeds the configured maximum size, or would take its workspace past "
                "the number of files or bytes the deployment allows."
            )
        },
        422: {
            "description": "Validation Error",
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/HTTPValidationError"}}},
        },
    },
    openapi_extra=key_scope(
        KeyScope.FILES_WRITE,
        requestBody={
            "required": True,
            "content": {"multipart/form-data": {"schema": _FILE_UPLOAD_SCHEMA}},
        },
    ),
)
async def create_file(
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key_for_upload)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    files: FileServiceDep,
    budgets: BudgetServiceDep,
) -> OpenAIFileObject | AnthropicFileMetadata:
    """Upload a file. Answers in the OpenAI or Anthropic file shape, following the caller's headers."""
    async with bounded_body(
        raw_request,
        config.files_max_bytes + MULTIPART_OVERHEAD_BYTES,
        "File upload request exceeds the configured maximum size.",
    ).form() as form:
        file = form_field(form, "file", _UPLOAD_FILE_ADAPTER, required=True)
        purpose = form_field(form, "purpose", _STRING_ADAPTER, default=_DEFAULT_PURPOSE)
        user = form_field(form, "user", _OPTIONAL_STRING_ADAPTER)
        record = await files.store(
            NewFile(
                user_id=await _owner(
                    auth_result,
                    user,
                    config,
                    budgets,
                    create=True,
                    requested_budget_id=raw_request.headers.get(END_USER_BUDGET_HEADER) or None,
                ),
                workspace_id=_request_workspace_id(auth_result),
                filename=file.filename,
                content_type=file.content_type,
                purpose=purpose or _DEFAULT_PURPOSE,
                chunks=_upload_chunks(file),
            )
        )
        if _dialect(raw_request) is FileDialect.ANTHROPIC:
            return AnthropicFileMetadata.of(record)
        return OpenAIFileObject.of(record)


@router.get("/files", openapi_extra=key_scope(KeyScope.FILES_READ))
async def list_files(
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    files: FileServiceDep,
    budgets: BudgetServiceDep,
    user: str | None = None,
    purpose: str | None = None,
    workspace_id: uuid.UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=FileListing.MAX_LIMIT)] = FileListing.DEFAULT_LIMIT,
    after: str | None = None,
    order: Literal["asc", "desc"] = "desc",
    page: str | None = None,
    ids: Annotated[list[str] | None, Query(alias="ids[]")] = None,
) -> OpenAIFileList | AnthropicFileList:
    """List the authenticated user's uploaded files in the request's workspace.

    ``workspace_id`` narrows a master-key listing to one workspace; a keyed
    request is already confined to its key's own and cannot widen or move it.

    Each flavor pages with its own cursor.
    OpenAI's ``after`` names the last file of the previous page, and ``has_more`` says whether to ask again.
    Anthropic's ``next_page`` is passed back as ``page``, and ``ids[]`` reads up to 100 named files in one page.
    A cursor whose file has since been deleted or has expired is still a position.
    An ``after`` the caller never owned is a 404, and a ``page`` token this gateway did not issue is a 400.
    """
    dialect = _dialect(raw_request)
    if dialect is FileDialect.ANTHROPIC:
        named_ids = None if ids is None else list(dict.fromkeys(ids))
        _check_anthropic_list_params(raw_request, page, named_ids)
        cursor = page
    else:
        named_ids, cursor = None, after
    try:
        owner = await _owner(auth_result, user, config, budgets)
    except EndUserNotFoundError:
        if dialect is FileDialect.ANTHROPIC:
            return AnthropicFileList(data=[], next_page=None)
        return OpenAIFileList(data=[], has_more=False, first_id=None, last_id=None)
    scope = FileScope(user_id=owner, workspace_id=_request_workspace_id(auth_result) or workspace_id)

    result = await files.page(
        FileListing(
            scope=scope,
            dialect=dialect,
            limit=limit,
            ascending=order == "asc",
            purpose=purpose,
            file_ids=named_ids,
            cursor=cursor,
        )
    )
    if dialect is FileDialect.ANTHROPIC:
        return AnthropicFileList(
            data=[AnthropicFileMetadata.of(record) for record in result.files],
            next_page=result.next_cursor,
        )
    return OpenAIFileList(
        data=[OpenAIFileObject.of(record) for record in result.files],
        has_more=result.next_cursor is not None,
        first_id=result.files[0].id if result.files else None,
        last_id=result.files[-1].id if result.files else None,
    )


@router.get("/files/{file_id}", openapi_extra=key_scope(KeyScope.FILES_READ))
async def get_file(
    file_id: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    files: FileServiceDep,
    budgets: BudgetServiceDep,
    user: str | None = None,
) -> OpenAIFileObject | AnthropicFileMetadata:
    """Retrieve metadata for a single file."""
    record = await files.stored_file(file_id, await _scope(auth_result, user, config, budgets))
    if _dialect(raw_request) is FileDialect.ANTHROPIC:
        return AnthropicFileMetadata.of(record)
    return OpenAIFileObject.of(record)


class _DownloadResponse(StreamingResponse):
    """Starlette never closes the body it streams, so a client that leaves early would leave it open."""

    def __init__(self, content: FileContent) -> None:
        super().__init__(
            content.chunks,
            media_type=content.mime_type,
            headers={"Content-Disposition": _content_disposition(content.filename)},
        )
        self._chunks = content.chunks

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await close_stream_quietly(self._chunks)


@router.get(
    "/files/{file_id}/content",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "File content. Content-Type reflects the stored media type; application/octet-stream is the fallback."
            ),
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
                "*/*": {"schema": {"type": "string", "format": "binary"}},
            },
            "headers": {
                "Content-Disposition": {
                    "description": "Attachment filename, with a UTF-8 filename* parameter for non-ASCII names.",
                    "schema": {"type": "string"},
                }
            },
        }
    },
    openapi_extra=key_scope(KeyScope.FILES_READ),
)
async def get_file_content(
    file_id: str,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    files: FileServiceDep,
    budgets: BudgetServiceDep,
    user: str | None = None,
) -> Response:
    """Download the raw bytes of a file, streamed rather than buffered whole."""
    content = await files.content(file_id, await _scope(auth_result, user, config, budgets))
    # No Content-Length: the row's byte count could diverge from the storage body, and clients trust
    # that header over what arrives.
    return _DownloadResponse(content)


@router.delete("/files/{file_id}", openapi_extra=key_scope(KeyScope.FILES_WRITE))
async def delete_file(
    file_id: str,
    raw_request: Request,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    files: FileServiceDep,
    budgets: BudgetServiceDep,
    user: str | None = None,
) -> OpenAIFileDeleted | AnthropicFileDeleted:
    """Soft-delete a file's metadata and remove its bytes from the backend."""
    await files.discard(file_id, await _scope(auth_result, user, config, budgets))
    if _dialect(raw_request) is FileDialect.ANTHROPIC:
        return AnthropicFileDeleted(id=file_id)
    return OpenAIFileDeleted(id=file_id)
