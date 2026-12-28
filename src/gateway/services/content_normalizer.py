"""An unreadable block the model reads is left in place, but one a provider container reads fails
the request if unresolved.
"""

from __future__ import annotations

import base64
import binascii
import mimetypes
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from any_llm import LLMProvider
from any_llm.types.completion import CompletionUsage

from gateway.core.config import GatewayConfig
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.files_exceptions import (
    AttachedFileUnavailableError,
    InlineAttachmentsTooLargeError,
    ProviderUploadFailedError,
)
from gateway.log_config import logger
from gateway.services.file_extractors import extract_text_from_file, ocr_image, rasterize_pdf
from gateway.services.files import FileScope, FileService, StagedFile
from gateway.services.model_capabilities import Capabilities
from gateway.services.provider_kwargs import effective_credential, get_provider_kwargs
from gateway.services.providers import CountryNotServedError
from gateway.services.vision import describe_image
from gateway.types.country_gate import CountryGate
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import VisionSpend
from gateway.types.provider_account import ResolvedCredential

WireFormat = Literal["openai", "anthropic", "responses"]

_IMAGE = "image"
_DOCUMENT = "document"
# Anthropic's block for a file the code-execution container should see: staged with a sandbox in the
# request, treated as a document without one.
_CONTAINER = "container_upload"
_EMBEDDED_DOCUMENT = "application/vnd.otari.document-from-content"


@dataclass
class NormalizationStats:
    files_extracted: int = 0
    images_described: int = 0
    dropped: int = 0
    chars_added: int = 0
    # Vision side-call usage is shared with the caller so it is billed even if normalization fails.
    vision_spend: VisionSpend = field(default_factory=VisionSpend)
    details: list[str] = field(default_factory=list)
    sandbox_inputs: list[StagedFile] = field(default_factory=list)
    container_inputs: list[StagedFile] = field(default_factory=list)
    inline_bytes: int = 0
    uploaded: int = 0
    oversized: int = 0

    def hold_for_container(self, staged: StagedFile) -> None:
        if all(existing.file_id != staged.file_id for existing in self.container_inputs):
            self.container_inputs.append(staged)

    def stage(self, staged: StagedFile) -> StagedFile:
        """A file referenced twice is staged once, and uploads named alike get distinct names so
        they do not overwrite each other.
        """
        for existing in self.sandbox_inputs:
            if existing.file_id == staged.file_id:
                return existing
        named = staged.named_for_sandbox({existing.filename for existing in self.sandbox_inputs})
        self.sandbox_inputs.append(named)
        return named

    @property
    def touched(self) -> bool:
        return bool(self.files_extracted or self.images_described or self.dropped)

    def vision_usage(self) -> CompletionUsage | None:
        return self.vision_spend.usage()


ProviderUpload = Callable[[bytes, str, str], Awaitable[str]]


@dataclass(frozen=True)
class InlineLimit:
    """Gemini refuses a request past 20 MB of inline attachments; past ``max_bytes`` each further
    one goes through ``upload``, else counts as ``oversized``.
    """

    max_bytes: int
    upload: ProviderUpload | None = None


# Vertex AI is left out: its provider serves Claude and Mistral as well as Gemini, under limits of
# their own.
_INLINE_LIMITED_PROVIDERS = frozenset({LLMProvider.GEMINI})


def inline_limit_for(
    config: GatewayConfig,
    provider: LLMProvider,
    fmt: WireFormat,
    *,
    files: FileService | None,
    candidates: Sequence[LLMProvider | None],
    instance: str | None,
    workspace_id: uuid.UUID | None,
    hosted_credential: Callable[[], Awaitable[ResolvedCredential | None]] | None = None,
) -> InlineLimit | None:
    """Only where every candidate shares the limit: a request that may fall back to a provider
    without it is sent as it is.
    """
    if fmt == "responses" or not candidates or any(c not in _INLINE_LIMITED_PROVIDERS for c in candidates):
        return None
    upload = None
    if files is not None and files.uploads_attachments(provider):
        attachments = files

        async def upload(data: bytes, mime: str, filename: str) -> str:
            kwargs = get_provider_kwargs(config, provider, instance, workspace_id=workspace_id)
            try:
                credential = effective_credential(provider, kwargs)
            except LookupError:
                # No stored key: dispatch falls back to the deployment's hosted provider, so the upload does too.
                hosted = await hosted_credential() if hosted_credential is not None else None
                if hosted is None:
                    raise
                credential = hosted
            return await attachments.attachment_uri(
                data,
                provider=provider,
                credential=credential,
                workspace_id=workspace_id,
                mime_type=mime,
                filename=filename,
            )

    return InlineLimit(max_bytes=config.files_gemini_inline_max_bytes, upload=upload)


@dataclass
class _Source:
    kind: str
    data: bytes | None  # None for a remote URL we won't fetch (SSRF-safe)
    mime: str
    filename: str | None
    data_url: str | None
    # True only when bytes came from a stored file_id; already-inline or remote blocks pass through
    # unchanged.
    needs_inline: bool = False
    staged: StagedFile | None = None


def _text_block(fmt: WireFormat, text: str) -> dict[str, Any]:
    if fmt == "responses":
        return {"type": "input_text", "text": text}
    return {"type": "text", "text": text}


def _sandbox_file_text(fmt: WireFormat, filename: str) -> dict[str, Any]:
    return _text_block(fmt, f"[File available in the code execution sandbox: {filename}]")


def _decode_data_url(url: str) -> tuple[bytes | None, str]:
    if not url.startswith("data:"):
        return None, ""
    header, _, payload = url[5:].partition(",")
    mime = header.split(";", 1)[0] or "application/octet-stream"
    if "base64" not in header:
        return payload.encode("utf-8"), mime
    try:
        return base64.b64decode(payload), mime
    except (binascii.Error, ValueError):
        return None, mime


def _to_data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


@dataclass
class _Resolved:
    data: bytes | None
    mime: str
    filename: str | None
    staged: StagedFile | None = None

    def source(self, kind: str) -> _Source:
        return _Source(kind, self.data, self.mime, self.filename, None, self.staged is not None, self.staged)

    def attachment(self) -> _Source:
        """An image is rewritten to the image part a provider reads, because no provider's document
        part takes one.
        """
        if image_type := _image_type(self.mime):
            return replace(self.source(_IMAGE), mime=image_type, needs_inline=True)
        return self.source(_DOCUMENT)


# Any other image format (SVG, TIFF, BMP) stays a document and goes through extraction.
_PROVIDER_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


def _image_type(mime: str) -> str | None:
    bare = mime.split(";", 1)[0].strip().lower()
    return bare if bare in _PROVIDER_IMAGE_TYPES else None


async def _resolve_from_ref(
    ref: dict[str, Any],
    *,
    files: FileService | None,
    user_id: str | None,
    may_read_files: bool,
    workspace_id: uuid.UUID | None,
    read_bytes: bool = True,
) -> _Resolved | None:
    """``read_bytes=False`` resolves a ``file_id`` to its record without loading the blob, for a
    block only staged into the sandbox.
    """
    filename = ref.get("filename")
    file_id = ref.get("file_id")
    if file_id and files is not None:
        if not may_read_files:
            raise KeyScopeMissingError(KeyScope.FILES_READ, "attaching a stored file")
        scope = None if user_id is None else FileScope(user_id, workspace_id)
        staged = None if scope is None else await files.staged_upload(str(file_id), scope)
        if staged is None:
            raise AttachedFileUnavailableError(str(file_id))
        data = await files.read_bytes(staged) if read_bytes else None
        return _Resolved(data, staged.mime_type, staged.filename, staged)

    url = ref.get("file_data") or ref.get("url")
    if isinstance(url, str) and url.startswith("data:"):
        decoded, mime = _decode_data_url(url)
        if decoded is not None:
            return _Resolved(decoded, mime, filename)
    return None


async def _classify(
    block: dict[str, Any],
    fmt: WireFormat,
    *,
    files: FileService | None,
    user_id: str | None,
    may_read_files: bool,
    workspace_id: uuid.UUID | None,
    sandbox_requested: bool = False,
    provider_container: bool = False,
) -> _Source | None:
    btype = block.get("type")

    if fmt == "anthropic" and btype == _CONTAINER:
        resolved = await _resolve_from_ref(
            block,
            files=files,
            user_id=user_id,
            may_read_files=may_read_files,
            workspace_id=workspace_id,
            read_bytes=not sandbox_requested and not provider_container,
        )
        return resolved.source(_CONTAINER) if resolved else None

    if (fmt in ("openai", "responses") and btype in ("image_url", "input_image", "computer_screenshot")) or (
        fmt == "anthropic" and btype == "image"
    ):
        if fmt == "anthropic":
            src = block.get("source", {})
            if src.get("type") == "base64":
                data = _decode_data_url(f"data:{src.get('media_type', '')};base64,{src.get('data', '')}")[0]
                return _Source(_IMAGE, data, src.get("media_type", "image/png"), None, None)
            if src.get("type") == "file":
                resolved = await _resolve_from_ref(
                    src, files=files, user_id=user_id, may_read_files=may_read_files, workspace_id=workspace_id
                )
                if resolved:
                    return resolved.source(_IMAGE)
            return _Source(_IMAGE, None, "image/png", None, src.get("url"))
        image_url = block.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        if block.get("file_id"):
            resolved = await _resolve_from_ref(
                block, files=files, user_id=user_id, may_read_files=may_read_files, workspace_id=workspace_id
            )
            if resolved:
                return resolved.source(_IMAGE)
        if isinstance(url, str):
            data, mime = _decode_data_url(url)
            return _Source(_IMAGE, data, mime or "image/png", None, None if data else url)
        return None

    if (fmt in ("openai", "responses") and btype in ("file", "input_file")) or (
        fmt == "anthropic" and btype == "document"
    ):
        if fmt == "anthropic":
            src = block.get("source", {})
            if not isinstance(src, dict):
                return None
            if src.get("type") == "content":
                return _Source(_DOCUMENT, None, _EMBEDDED_DOCUMENT, None, None)
            if src.get("type") == "text":
                return _Source(_DOCUMENT, str(src.get("data", "")).encode("utf-8"), "text/plain", None, None)
            if src.get("type") == "base64":
                data = _decode_data_url(f"data:{src.get('media_type', '')};base64,{src.get('data', '')}")[0]
                return _Resolved(data, src.get("media_type", "application/pdf"), None).attachment()
            if src.get("type") == "file":
                resolved = await _resolve_from_ref(
                    src, files=files, user_id=user_id, may_read_files=may_read_files, workspace_id=workspace_id
                )
                if resolved:
                    return resolved.attachment()
            return _Source(_DOCUMENT, None, "application/pdf", None, src.get("url"))
        ref = block.get("file", block) if btype == "file" else block
        resolved = await _resolve_from_ref(
            ref, files=files, user_id=user_id, may_read_files=may_read_files, workspace_id=workspace_id
        )
        if resolved:
            return resolved.attachment()
        return None

    return None


def _inline_passthrough(block: dict[str, Any], fmt: WireFormat, src: _Source) -> dict[str, Any]:
    if src.data is None:
        return block
    data_url = _to_data_url(src.data, src.mime)
    if fmt == "anthropic":
        atype = "image" if src.kind == _IMAGE else "document"
        return {
            "type": atype,
            "source": {"type": "base64", "media_type": src.mime, "data": base64.b64encode(src.data).decode("ascii")},
        }
    if src.kind == _IMAGE:
        if fmt == "responses":
            return {"type": "input_image", "image_url": data_url}
        return {"type": "image_url", "image_url": {"url": data_url}}
    file_obj = {"file_data": data_url}
    if src.filename:
        file_obj["filename"] = src.filename
    if fmt == "responses":
        return {"type": "input_file", "file_data": data_url, **({"filename": src.filename} if src.filename else {})}
    return {"type": "file", "file": file_obj}


def _uploaded_file_block(src: _Source, uri: str) -> dict[str, Any]:
    """A provider file URI has no extension, so any-llm reads the MIME type from the filename; the
    Anthropic bridge forwards the part unchanged.
    """
    filename = src.filename or f"attachment{mimetypes.guess_extension(src.mime) or ''}"
    return {"type": "file", "file": {"file_data": uri, "filename": filename}}


def _encoded_size(data: bytes) -> int:
    return 4 * ((len(data) + 2) // 3)


async def _within_inline_limit(
    block: dict[str, Any], src: _Source, limit: InlineLimit, stats: NormalizationStats
) -> dict[str, Any] | None:
    if src.data is None:
        return None
    size = _encoded_size(src.data)
    if stats.inline_bytes + size <= limit.max_bytes:
        stats.inline_bytes += size
        return None
    if limit.upload is not None:
        try:
            uri = await limit.upload(src.data, src.mime, src.filename or "")
        except CountryNotServedError:
            raise
        except Exception as exc:  # noqa: BLE001 - counted as oversized and refused by the caller
            logger.warning(
                "content normalizer: provider upload failed for a %d byte %s: %s", size, src.kind, type(exc).__name__
            )
        else:
            stats.uploaded += 1
            return _uploaded_file_block(src, uri)
    stats.oversized += 1
    return block


async def _extract_to_text(
    src: _Source,
    config: GatewayConfig,
    stats: NormalizationStats,
    upstream_user: str | None,
    country_gate: CountryGate | None,
    billed_workspace_id: uuid.UUID | None,
) -> str | None:
    if src.data is None:
        stats.details.append(f"skip remote {src.kind} url (not fetched)")
        return None

    if src.kind == _DOCUMENT:
        result = await extract_text_from_file(src.data, src.mime, src.filename)
        if result.ok:
            label = src.filename or "document"
            return f"[Attached file: {label}]\n{result.text}\n[End of {label}]"
        if src.mime.split(";", 1)[0] == "application/pdf":
            return await _describe_pdf_pages(src, config, stats, upstream_user, country_gate, billed_workspace_id)
        stats.details.append(f"document extract failed: {result.detail}")
        return None

    return await _render_image(src, config, stats, upstream_user, country_gate, billed_workspace_id)


async def _render_image(
    src: _Source,
    config: GatewayConfig,
    stats: NormalizationStats,
    upstream_user: str | None,
    country_gate: CountryGate | None,
    billed_workspace_id: uuid.UUID | None,
) -> str | None:
    assert src.data is not None
    strategy = config.vision_strategy
    if strategy == "describe":
        described, usage = await describe_image(
            config,
            _to_data_url(src.data, src.mime),
            upstream_user=upstream_user,
            country_gate=country_gate,
            workspace_id=billed_workspace_id,
        )
        if usage is not None:
            stats.vision_spend.add(usage)
        if described:
            return f"[Attached image description]\n{described}"
    if strategy in ("describe", "ocr"):
        text = await ocr_image(src.data)
        if text:
            return f"[Attached image — extracted text]\n{text}"
    stats.details.append(f"image dropped (strategy={strategy}, no description available)")
    return None


async def _describe_pdf_pages(
    src: _Source,
    config: GatewayConfig,
    stats: NormalizationStats,
    upstream_user: str | None,
    country_gate: CountryGate | None,
    billed_workspace_id: uuid.UUID | None,
) -> str | None:
    assert src.data is not None
    pages = await rasterize_pdf(src.data)
    if not pages:
        stats.details.append("scanned PDF: rasterization unavailable")
        return None
    descriptions: list[str] = []
    for index, page_png in enumerate(pages, start=1):
        page_src = _Source(_IMAGE, page_png, "image/png", None, None)
        rendered = await _render_image(page_src, config, stats, upstream_user, country_gate, billed_workspace_id)
        if rendered:
            descriptions.append(f"-- Page {index} --\n{rendered}")
    if not descriptions:
        return None
    label = src.filename or "document.pdf"
    return f"[Attached scanned file: {label}]\n" + "\n".join(descriptions) + f"\n[End of {label}]"


def _is_native_document(src: _Source) -> bool:
    """OpenAI's document part accepts only PDFs, so an uploaded Markdown or CSV file is extracted
    instead; a block the caller wrote inline is forwarded.
    """
    return not src.needs_inline or src.mime.split(";", 1)[0] == "application/pdf"


def _is_embedded_document(src: _Source) -> bool:
    return src.kind == _DOCUMENT and src.mime == _EMBEDDED_DOCUMENT


def _is_container_block(block: dict[str, Any], fmt: WireFormat) -> bool:
    """Where the provider runs the code, such a block may not be forwarded as written: its
    ``file_id`` would be one the caller chose.
    """
    return fmt == "anthropic" and block.get("type") == _CONTAINER


def name_container_copies(messages: list[dict[str, Any]], copies: Mapping[str, str]) -> list[dict[str, Any]]:

    def _named(block: Any) -> Any:
        if isinstance(block, dict) and _is_container_block(block, "anthropic") and block.get("file_id") in copies:
            return {**block, "file_id": copies[block["file_id"]]}
        return block

    return [
        {**message, "content": [_named(block) for block in message["content"]]}
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        else message
        for message in messages
    ]


def stage_container_blocks(messages: list[dict[str, Any]], staged: Sequence[StagedFile]) -> list[dict[str, Any]]:
    names = {file.file_id: file.filename for file in staged}

    def _staged(block: Any) -> Any:
        if isinstance(block, dict) and _is_container_block(block, "anthropic") and block.get("file_id") in names:
            return _sandbox_file_text("anthropic", names[block["file_id"]])
        return block

    return [
        {**message, "content": [_staged(block) for block in message["content"]]}
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        else message
        for message in messages
    ]


def has_container_blocks(messages: Any, fmt: WireFormat) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(block, dict) and _is_container_block(block, fmt)
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for block in message["content"]
    )


async def _normalize_block(
    block: Any,
    fmt: WireFormat,
    caps: Capabilities,
    config: GatewayConfig,
    stats: NormalizationStats,
    *,
    files: FileService | None,
    user_id: str | None,
    may_read_files: bool,
    workspace_id: uuid.UUID | None,
    upstream_user: str | None,
    country_gate: CountryGate | None = None,
    billed_workspace_id: uuid.UUID | None = None,
    sandbox_requested: bool = False,
    provider_container: bool = False,
    inline_limit: InlineLimit | None = None,
) -> Any:
    if not isinstance(block, dict):
        return block
    try:
        src = await _classify(
            block,
            fmt,
            files=files,
            user_id=user_id,
            may_read_files=may_read_files,
            workspace_id=workspace_id,
            sandbox_requested=sandbox_requested,
            provider_container=provider_container,
        )
    except (AttachedFileUnavailableError, KeyScopeMissingError):
        raise
    except Exception as exc:  # noqa: BLE001
        # Log the class only: the scan reads this request's own payload.
        logger.warning("content normalizer: failed to classify a block: %s", type(exc).__name__)
        if provider_container and _is_container_block(block, fmt):
            # The file may well exist; saying it does not would blame the caller for a store or
            # database failure.
            raise ProviderUploadFailedError from exc
        if mentions_file_id(block):
            # Returning the block as it arrived would hand the provider a file ID Otari never
            # resolved.
            raise ProviderUploadFailedError from exc
        return block
    if src is None:
        if provider_container and _is_container_block(block, fmt):
            raise AttachedFileUnavailableError
        return block

    staged = stats.stage(src.staged) if sandbox_requested and src.staged is not None else None
    if src.kind == _CONTAINER:
        if provider_container and _is_container_block(block, fmt):
            if src.staged is None:
                # Resolved to no stored file; falling back would show the model contents its code
                # cannot open.
                raise AttachedFileUnavailableError
            # The block keeps naming the upload because the account whose copy it must name is
            # unknown until a candidate is chosen.
            stats.hold_for_container(src.staged)
            return {**block, "file_id": src.staged.file_id}
        if staged is not None:
            return _sandbox_file_text(fmt, staged.filename)
        if image_type := _image_type(src.mime):
            src.kind, src.mime, src.needs_inline = _IMAGE, image_type, True
        else:
            src.kind = _DOCUMENT

    if _is_embedded_document(src):
        # Providers take no attachment URI for a part of a document, so only a sandbox-run request
        # gets the document without it.
        if staged is not None:
            return _sandbox_file_text(fmt, staged.filename)
        return block

    native = caps.image if src.kind == _IMAGE else caps.pdf and _is_native_document(src)
    if native:
        if inline_limit is not None and (moved := await _within_inline_limit(block, src, inline_limit, stats)):
            return moved
        return _inline_passthrough(block, fmt, src) if src.needs_inline else block

    try:
        text = await _extract_to_text(src, config, stats, upstream_user, country_gate, billed_workspace_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("content normalizer: extraction failed for %s: %s", src.kind, exc)
        if src.needs_inline:
            raise ProviderUploadFailedError from exc
        return block

    if text is None:
        stats.dropped += 1
        logger.info("content normalizer: dropped a %s block (no text rendering)", src.kind)
        # Leaving the block would let the provider silently ignore it; a short marker keeps the turn
        # coherent for the model.
        return _text_block(fmt, f"[Unprocessable {src.kind} attachment omitted]")

    if src.kind == _IMAGE:
        stats.images_described += 1
    else:
        stats.files_extracted += 1
    stats.chars_added += len(text)
    return _text_block(fmt, text)


_RESPONSES_ITEM_TYPES = frozenset({"input_file", "input_image"})


def mentions_file_id(value: Any) -> bool:
    """A payload the scan stops short of counts as naming a ``file_id``, because one may lie past
    where it stopped.
    """
    stack = [value]
    seen = 0
    while stack and seen < _FILE_ID_SCAN_LIMIT:
        seen += 1
        item = stack.pop()
        if isinstance(item, dict):
            if "file_id" in item:
                return True
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return bool(stack)


_FILE_ID_SCAN_LIMIT = 100_000

# Nothing a client sends comes close to this depth, so a deeper nest is refused rather than followed
# until the stack runs out.
_MAX_NEST_DEPTH = 64


def _embedded_document_blocks(block: Any, fmt: WireFormat) -> dict[str, Any] | None:
    if not isinstance(block, dict) or fmt != "anthropic" or block.get("type") != "document":
        return None
    source = block.get("source")
    if isinstance(source, dict) and source.get("type") == "content" and isinstance(source.get("content"), list):
        return block
    return None


_NESTED_CONTENT_FIELDS = {
    "tool_result": "content",
    "function_call_output": "output",
    "custom_tool_call_output": "output",
    "computer_call_output": "output",
}

_RESPONSES_WALKED_ITEM_TYPES = _RESPONSES_ITEM_TYPES | _NESTED_CONTENT_FIELDS.keys()


def _wrap_bare_responses_item(item: Any) -> Any:
    """``input_text`` only lives inside a message, so the text a bare file or image item extracts to
    is not valid at the top level of ``input``.
    """
    if isinstance(item, dict) and item.get("type") == "input_text":
        return {"role": "user", "content": [item]}
    return item


async def normalize_messages(
    messages: list[dict[str, Any]],
    *,
    config: GatewayConfig,
    caps: Capabilities,
    fmt: WireFormat,
    files: FileService | None,
    user_id: str | None,
    may_read_files: bool,
    workspace_id: uuid.UUID | None = None,
    upstream_user: str | None = None,
    country_gate: CountryGate | None = None,
    billed_workspace_id: uuid.UUID | None = None,
    sandbox_requested: bool = False,
    provider_container: bool = False,
    inline_limit: InlineLimit | None = None,
    vision_spend: VisionSpend | None = None,
) -> tuple[list[dict[str, Any]], NormalizationStats]:
    """``workspace_id`` None means any, which is what a master-key request gets, so the provider
    filters read ``billed_workspace_id``; nesting past ``_MAX_NEST_DEPTH`` is refused, not forwarded
    as it came.
    """
    stats = NormalizationStats(vision_spend=vision_spend if vision_spend is not None else VisionSpend())
    if not isinstance(messages, list):
        return messages, stats

    async def _block(block: Any) -> Any:
        return await _normalize_block(
            block,
            fmt,
            caps,
            config,
            stats,
            files=files,
            user_id=user_id,
            may_read_files=may_read_files,
            workspace_id=workspace_id,
            upstream_user=upstream_user,
            country_gate=country_gate,
            billed_workspace_id=billed_workspace_id,
            sandbox_requested=sandbox_requested,
            provider_container=provider_container,
            inline_limit=inline_limit,
        )

    async def _blocks(blocks: list[Any], depth: int = 0) -> list[Any]:
        return [await _one_nest(block, depth) for block in blocks]

    async def _one_nest(block: Any, depth: int) -> Any:
        if depth > _MAX_NEST_DEPTH:
            raise ProviderUploadFailedError
        rewritten = await _block(block)
        document = _embedded_document_blocks(rewritten, fmt)
        if document is not None:
            source = document["source"]
            return {
                **document,
                "source": {**source, "content": await _blocks(list(source["content"]), depth + 1)},
            }
        if not isinstance(rewritten, dict):
            return rewritten
        field = _NESTED_CONTENT_FIELDS.get(str(rewritten.get("type")))
        if field is None or field not in rewritten:
            return rewritten
        holder = rewritten.get(field)
        nested = holder if isinstance(holder, list) else [holder]
        walked = [await _one_nest(item, depth + 1) for item in nested]
        # A field that held one item still holds one, as a computer screenshot's output does.
        return {**rewritten, field: walked if isinstance(rewritten[field], list) else walked[0]}

    try:
        out: list[dict[str, Any]] = []
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                item_type = str(message.get("type")) if isinstance(message, dict) else ""
                if fmt == "responses" and item_type in _RESPONSES_WALKED_ITEM_TYPES:
                    out.append(_wrap_bare_responses_item((await _blocks([message]))[0]))
                else:
                    out.append(message)
                continue
            out.append({**message, "content": await _blocks(content)})
    except (
        AttachedFileUnavailableError,
        KeyScopeMissingError,
        InlineAttachmentsTooLargeError,
        ProviderUploadFailedError,
        CountryNotServedError,
    ):
        raise
    except Exception as exc:
        # Returning messages as they arrived would carry a file ID Otari never resolved to the
        # provider.
        raise ProviderUploadFailedError from exc

    if stats.touched:
        logger.info(
            "content normalizer: extracted=%d described=%d dropped=%d (+%d chars)",
            stats.files_extracted,
            stats.images_described,
            stats.dropped,
            stats.chars_added,
        )
    if inline_limit is not None and stats.oversized:
        raise InlineAttachmentsTooLargeError(inline_limit.max_bytes)
    return out, stats
