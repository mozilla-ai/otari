"""Unit tests for the content normalizer.

The extraction and vision boundaries (file extraction, the vision side-call)
are monkeypatched and the files service is a stand-in, so these tests run with
no optional deps and no database.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any, cast

import pytest
from any_llm import AnyLLM
from any_llm.types.completion import CompletionUsage

from gateway.core.config import GatewayConfig
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.files_exceptions import (
    AttachedFileUnavailableError,
    InlineAttachmentsTooLargeError,
    ProviderUploadFailedError,
)
from gateway.services import content_normalizer as cn
from gateway.services.content_normalizer import name_container_copies, normalize_messages, stage_container_blocks
from gateway.services.file_extractors import ExtractionResult
from gateway.services.files import FileScope, StagedFile
from gateway.services.model_capabilities import Capabilities
from gateway.services.providers import CountryNotServedError
from gateway.types.normalization_target import VisionSpend

_NATIVE = Capabilities(image=True, pdf=True, source="test")
# The normalizer's own bounds, copied so a test of one is still a test on the
# commit before it: the scan's visit count and the walk's nest depth.
_FILE_ID_SCAN_LIMIT = 100_000
_MAX_NEST_DEPTH = 64
_TEXT_ONLY = Capabilities(image=False, pdf=False, source="test")

_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
_PNG_DATA_URL = f"data:image/png;base64,{_PNG_B64}"


def _image_msg(url: str = _PNG_DATA_URL) -> list[dict[str, Any]]:
    content = [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": url}}]
    return [{"role": "user", "content": content}]


@pytest.mark.asyncio
async def test_string_content_untouched() -> None:
    cfg = GatewayConfig()
    msgs = [{"role": "user", "content": "plain text"}]
    out, stats = await normalize_messages(
        msgs, config=cfg, caps=_TEXT_ONLY, fmt="openai", files=None, user_id="u", may_read_files=True
    )
    assert out == msgs
    assert not stats.touched


@pytest.mark.asyncio
async def test_bare_string_messages_untouched() -> None:
    # The Responses endpoint accepts a bare-string ``input``. Iterating it would
    # walk the string character-by-character; it must be returned verbatim.
    cfg = GatewayConfig()
    text = "What is the capital of France?"
    out, stats = await normalize_messages(
        cast("list[dict[str, Any]]", text),
        config=cfg,
        caps=_TEXT_ONLY,
        fmt="responses",
        files=None,
        user_id="u",
        may_read_files=True,
    )
    assert cast("Any", out) == text
    assert not stats.touched


@pytest.mark.asyncio
async def test_native_image_passthrough() -> None:
    cfg = GatewayConfig()
    msg = _image_msg()
    out, stats = await normalize_messages(
        msg, config=cfg, caps=_NATIVE, fmt="openai", files=None, user_id="u", may_read_files=True
    )
    block = out[0]["content"][1]
    assert block["type"] == "image_url"
    # An already-inline block must pass through byte-identical — no decode/
    # re-encode round-trip for a native model.
    assert block["image_url"]["url"] == _PNG_DATA_URL
    assert not stats.touched


@pytest.mark.asyncio
async def test_text_only_image_described(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_describe(
        config: GatewayConfig, data_url: str, **_: Any
    ) -> tuple[str | None, CompletionUsage | None]:
        return "a red circle", CompletionUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18)

    monkeypatch.setattr(cn, "describe_image", fake_describe)
    cfg = GatewayConfig(vision_strategy="describe")
    out, stats = await normalize_messages(
        _image_msg(), config=cfg, caps=_TEXT_ONLY, fmt="openai", files=None, user_id="u", may_read_files=True
    )
    block = out[0]["content"][1]
    assert block["type"] == "text"
    assert "a red circle" in block["text"]
    assert stats.images_described == 1
    # The describe side-call's usage is surfaced so the pipeline can bill it.
    usage = stats.vision_usage()
    assert usage is not None
    assert usage.prompt_tokens == 11
    assert usage.completion_tokens == 7


@pytest.mark.asyncio
async def test_text_only_image_dropped_when_off() -> None:
    cfg = GatewayConfig(vision_strategy="off")
    out, stats = await normalize_messages(
        _image_msg(), config=cfg, caps=_TEXT_ONLY, fmt="openai", files=None, user_id="u", may_read_files=True
    )
    block = out[0]["content"][1]
    assert block["type"] == "text"
    assert "omitted" in block["text"]
    assert stats.dropped == 1


@pytest.mark.asyncio
async def test_remote_image_url_not_fetched_and_passed_through() -> None:
    cfg = GatewayConfig(vision_strategy="off")
    out, _ = await normalize_messages(
        _image_msg("https://example.com/a.png"),
        config=cfg,
        caps=_TEXT_ONLY,
        fmt="openai",
        files=None,
        user_id="u",
        may_read_files=True,
    )
    # Remote URLs are never fetched (SSRF-safe); the block is left for the model
    # turn marker since it can't be rendered.
    assert out[0]["content"][1]["type"] == "text"


@pytest.mark.asyncio
async def test_document_extracted_to_text(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_extract(data: bytes, mime: str, filename: str | None) -> ExtractionResult:
        return ExtractionResult("Quarterly numbers up.", True, "ok")

    monkeypatch.setattr(cn, "extract_text_from_file", fake_extract)
    cfg = GatewayConfig()
    pdf_data_url = "data:application/pdf;base64," + base64.b64encode(b"%PDF-1.4").decode("ascii")
    msgs = [
        {
            "role": "user",
            "content": [{"type": "file", "file": {"file_data": pdf_data_url, "filename": "q3.pdf"}}],
        }
    ]
    out, stats = await normalize_messages(
        msgs, config=cfg, caps=_TEXT_ONLY, fmt="openai", files=None, user_id="u", may_read_files=True
    )
    block = out[0]["content"][0]
    assert block["type"] == "text"
    assert "q3.pdf" in block["text"]
    assert "Quarterly numbers up." in block["text"]
    assert stats.files_extracted == 1


@pytest.mark.asyncio
async def test_anthropic_image_passthrough_native() -> None:
    cfg = GatewayConfig()
    msgs = [
        {
            "role": "user",
            "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64}}],
        }
    ]
    out, stats = await normalize_messages(
        msgs, config=cfg, caps=_NATIVE, fmt="anthropic", files=None, user_id="u", may_read_files=True
    )
    assert out[0]["content"][0]["type"] == "image"
    assert out[0]["content"][0]["source"]["type"] == "base64"
    assert not stats.touched


@pytest.mark.asyncio
async def test_responses_uses_input_text_block() -> None:
    cfg = GatewayConfig(vision_strategy="off")
    msgs = [{"role": "user", "content": [{"type": "input_image", "image_url": _PNG_DATA_URL}]}]
    out, _ = await normalize_messages(
        msgs, config=cfg, caps=_TEXT_ONLY, fmt="responses", files=None, user_id="u", may_read_files=True
    )
    assert out[0]["content"][0]["type"] == "input_text"


@pytest.mark.asyncio
async def test_file_id_resolved_and_inlined_for_native() -> None:
    files = _files(_stored("file-x", "pic.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")

    cfg = GatewayConfig()
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}, "file_id": "file-x"}]}]
    out, _ = await normalize_messages(
        msgs,
        config=cfg,
        caps=_NATIVE,
        fmt="openai",
        files=files,
        user_id="u",
        may_read_files=True,
    )
    block = out[0]["content"][0]
    # file_id rewritten to an inline data URL the upstream provider understands.
    assert block["type"] == "image_url"
    assert block["image_url"]["url"].startswith("data:image/png;base64,")


def _stored(file_id: str = "file-csv", filename: str = "data.csv", mime: str = "text/csv") -> StagedFile:
    return StagedFile(file_id=file_id, filename=filename, mime_type=mime, storage_ref=f"x/{file_id}")


class _FakeFiles:
    """The files service as the normalizer uses it, serving the uploads it was given."""

    def __init__(self, *staged: StagedFile, data: bytes = b"") -> None:
        self._staged = {upload.file_id: upload for upload in staged}
        self._data = data
        self.reads: list[str] = []

    async def staged_upload(self, file_id: str, scope: FileScope) -> StagedFile | None:
        return self._staged.get(file_id)

    async def read_bytes(self, staged: StagedFile) -> bytes:
        self.reads.append(staged.file_id)
        return self._data


def _files(*staged: StagedFile, data: bytes = b"") -> Any:
    """A stand-in files service holding ``staged``, for the normalizer's parameter."""
    return _FakeFiles(*staged, data=data)


class _BrokenLookup:
    """A files service whose lookup fails the way a store outage does."""

    async def staged_upload(self, file_id: str, scope: Any) -> None:
        raise RuntimeError("database unavailable")

    async def read_bytes(self, staged: StagedFile) -> bytes:
        raise AssertionError("no bytes are read for a lookup that failed")


def _embedded_document(*parts: dict[str, Any]) -> dict[str, Any]:
    """An Anthropic document built from content, which is the blocks it is given."""
    return {"type": "document", "source": {"type": "content", "content": list(parts)}}


def _stored_image(file_id: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "file", "file_id": file_id}}


def _inline_image() -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64}}


async def _normalize(msgs: list[dict[str, Any]], files: Any, *, fmt: str = "anthropic") -> list[dict[str, Any]]:
    out, _ = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt=cast(Any, fmt), files=files, user_id="u", may_read_files=True
    )
    return out


@pytest.mark.asyncio
async def test_container_upload_staged_for_sandbox_without_reading_bytes() -> None:
    files = _files(_stored(), data=b"a,b\n1,2\n")
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Plot this."},
                {"type": "container_upload", "file_id": "file-csv"},
            ],
        }
    ]
    out, stats = await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_TEXT_ONLY,
        fmt="anthropic",
        files=files,
        user_id="u",
        may_read_files=True,
        sandbox_requested=True,
    )
    # Staged for the sandbox, named for the model, and the blob never loaded here.
    assert [s.file_id for s in stats.sandbox_inputs] == ["file-csv"]
    assert stats.sandbox_inputs[0].filename == "data.csv"
    marker = out[0]["content"][1]
    assert marker["type"] == "text"
    assert "data.csv" in marker["text"]
    assert files.reads == []


@pytest.mark.asyncio
async def test_container_upload_without_sandbox_is_read_as_document(monkeypatch: pytest.MonkeyPatch) -> None:
    files = _files(_stored(), data=b"a,b\n1,2\n")

    async def fake_extract(data: bytes, mime: str, filename: str | None) -> ExtractionResult:
        return ExtractionResult("| a | b |", True, "ok")

    monkeypatch.setattr(cn, "extract_text_from_file", fake_extract)
    msgs = [{"role": "user", "content": [{"type": "container_upload", "file_id": "file-csv"}]}]
    out, stats = await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_TEXT_ONLY,
        fmt="anthropic",
        files=files,
        user_id="u",
        may_read_files=True,
    )
    assert stats.sandbox_inputs == []
    assert stats.files_extracted == 1
    assert "| a | b |" in out[0]["content"][0]["text"]


@pytest.mark.asyncio
async def test_document_file_id_is_also_staged_when_sandbox_runs() -> None:
    files = _files(_stored("file-pdf", "report.pdf", "application/pdf"), data=b"%PDF")
    msgs = [
        {"role": "user", "content": [{"type": "document", "source": {"type": "file", "file_id": "file-pdf"}}]},
        {"role": "user", "content": [{"type": "document", "source": {"type": "file", "file_id": "file-pdf"}}]},
    ]
    out, stats = await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_NATIVE,
        fmt="anthropic",
        files=files,
        user_id="u",
        may_read_files=True,
        sandbox_requested=True,
    )
    # The model still gets the document (inlined for a native model), and the
    # sandbox gets it once even though it was referenced twice.
    assert out[0]["content"][0]["source"]["type"] == "base64"
    assert [s.file_id for s in stats.sandbox_inputs] == ["file-pdf"]


@pytest.mark.asyncio
async def test_bare_responses_input_file_item_is_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    files = _files(_stored("file-txt", "notes.txt", "text/plain"), data=b"hello")

    async def fake_extract(data: bytes, mime: str, filename: str | None) -> ExtractionResult:
        return ExtractionResult(data.decode(), True, "ok")

    monkeypatch.setattr(cn, "extract_text_from_file", fake_extract)
    items = [
        {"role": "user", "content": "Summarize."},
        {"type": "input_file", "file_id": "file-txt"},
    ]
    out, stats = await normalize_messages(
        items,
        config=GatewayConfig(),
        caps=_TEXT_ONLY,
        fmt="responses",
        files=files,
        user_id="u",
        may_read_files=True,
    )
    assert stats.files_extracted == 1
    # Extracted text cannot sit bare in ``input``; it is wrapped in a user message.
    assert out[1]["role"] == "user"
    assert out[1]["content"][0]["type"] == "input_text"
    assert "hello" in out[1]["content"][0]["text"]


@pytest.mark.asyncio
async def test_bare_responses_input_file_item_inlined_for_native() -> None:
    files = _files(_stored("file-pdf", "r.pdf", "application/pdf"), data=b"%PDF")
    items = [{"type": "input_file", "file_id": "file-pdf"}]
    out, _ = await normalize_messages(
        items,
        config=GatewayConfig(),
        caps=_NATIVE,
        fmt="responses",
        files=files,
        user_id="u",
        may_read_files=True,
    )
    # Stays a bare item, now carrying inline data the provider can read.
    assert out[0]["type"] == "input_file"
    assert out[0]["file_data"].startswith("data:application/pdf;base64,")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fmt", "block"),
    [
        ("openai", {"type": "file", "file": {"file_id": "file-md"}}),
        ("responses", {"type": "input_file", "file_id": "file-md"}),
        ("anthropic", {"type": "document", "source": {"type": "file", "file_id": "file-md"}}),
    ],
)
async def test_text_document_is_extracted_for_a_pdf_capable_model(
    monkeypatch: pytest.MonkeyPatch, fmt: cn.WireFormat, block: dict[str, Any]
) -> None:
    # A model that reads PDFs natively is not one that reads Markdown natively:
    # the provider's document part refuses that MIME type.
    async def fake_extract(data: bytes, mime: str, filename: str | None) -> ExtractionResult:
        return ExtractionResult(data.decode("utf-8"), True, "ok")

    monkeypatch.setattr(cn, "extract_text_from_file", fake_extract)
    files = _files(_stored("file-md", "README.md", "text/markdown"), data=b"# Otari")
    msgs = [{"role": "user", "content": [block]}]
    out, stats = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt=fmt, files=files, user_id="u", may_read_files=True
    )
    text_type = "input_text" if fmt == "responses" else "text"
    assert out[0]["content"][0]["type"] == text_type
    assert "# Otari" in out[0]["content"][0]["text"]
    assert stats.files_extracted == 1


_IMAGE_FILE_BLOCKS = [
    ("openai", {"type": "file", "file": {"file_id": "file-png"}}),
    ("responses", {"type": "input_file", "file_id": "file-png"}),
    ("anthropic", {"type": "document", "source": {"type": "file", "file_id": "file-png"}}),
    ("anthropic", {"type": "container_upload", "file_id": "file-png"}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("fmt", "block"), _IMAGE_FILE_BLOCKS)
async def test_an_uploaded_image_in_a_file_block_reaches_a_vision_model_as_an_image(
    fmt: cn.WireFormat, block: dict[str, Any]
) -> None:
    files = _files(_stored("file-png", "post.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [{"role": "user", "content": [block]}]
    out, stats = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt=fmt, files=files, user_id="u", may_read_files=True
    )
    part = out[0]["content"][0]
    if fmt == "anthropic":
        assert part == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64}}
    elif fmt == "responses":
        assert part == {"type": "input_image", "image_url": _PNG_DATA_URL}
    else:
        assert part == {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}}
    assert stats.dropped == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("fmt", "block"), _IMAGE_FILE_BLOCKS)
async def test_an_uploaded_image_in_a_file_block_is_described_for_a_text_only_model(
    monkeypatch: pytest.MonkeyPatch, fmt: cn.WireFormat, block: dict[str, Any]
) -> None:
    async def fake_describe(
        config: GatewayConfig, data_url: str, **_: Any
    ) -> tuple[str | None, CompletionUsage | None]:
        return "a red circle", None

    monkeypatch.setattr(cn, "describe_image", fake_describe)
    files = _files(_stored("file-png", "post.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [{"role": "user", "content": [block]}]
    out, stats = await normalize_messages(
        msgs,
        config=GatewayConfig(vision_strategy="describe"),
        caps=_TEXT_ONLY,
        fmt=fmt,
        files=files,
        user_id="u",
        may_read_files=True,
    )
    assert "a red circle" in out[0]["content"][0]["text"]
    assert stats.images_described == 1
    assert stats.dropped == 0


@pytest.mark.asyncio
async def test_an_inline_image_in_a_file_block_is_rewritten_to_an_image_part() -> None:
    msgs = [{"role": "user", "content": [{"type": "file", "file": {"file_data": _PNG_DATA_URL}}]}]
    out, _ = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt="openai", files=None, user_id="u", may_read_files=True
    )
    assert out[0]["content"][0] == {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        {"type": "document", "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64}},
        {"type": "container_upload", "file_data": _PNG_DATA_URL},
    ],
)
async def test_an_inline_anthropic_image_in_a_file_block_is_rewritten_to_an_image_part(block: dict[str, Any]) -> None:
    msgs = [{"role": "user", "content": [block]}]
    out, _ = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt="anthropic", files=None, user_id="u", may_read_files=True
    )
    assert out[0]["content"][0] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64},
    }


@pytest.mark.asyncio
async def test_an_uploaded_image_type_loses_its_parameters() -> None:
    files = _files(_stored("file-png", "post.png", "image/PNG; charset=binary"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [{"role": "user", "content": [{"type": "document", "source": {"type": "file", "file_id": "file-png"}}]}]
    out, _ = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt="anthropic", files=files, user_id="u", may_read_files=True
    )
    assert out[0]["content"][0]["source"]["media_type"] == "image/png"


@pytest.mark.asyncio
async def test_an_uploaded_image_no_provider_reads_stays_a_document(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_extract(data: bytes, mime: str, filename: str | None) -> ExtractionResult:
        return ExtractionResult(data.decode("utf-8"), True, "ok")

    monkeypatch.setattr(cn, "extract_text_from_file", fake_extract)
    files = _files(_stored("file-svg", "logo.svg", "image/svg+xml"), data=b"<svg/>")
    msgs = [{"role": "user", "content": [{"type": "file", "file": {"file_id": "file-svg"}}]}]
    out, stats = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt="openai", files=files, user_id="u", may_read_files=True
    )
    assert "<svg/>" in out[0]["content"][0]["text"]
    assert stats.files_extracted == 1


@pytest.mark.parametrize(
    ("filename", "taken", "expected"),
    [
        ("data.csv", set(), "data.csv"),
        ("reports/q3/data.csv", set(), "data.csv"),
        ("..\\..\\etc\\passwd", set(), "passwd"),
        ("../", set(), "file"),
        ("data.csv", {"data.csv"}, "data-2.csv"),
        ("data.csv", {"data.csv", "data-2.csv"}, "data-3.csv"),
        ("Makefile", {"Makefile"}, "Makefile-2"),
        (".env", {".env"}, ".env-2"),
    ],
)
def test_named_for_sandbox(filename: str, taken: set[str], expected: str) -> None:
    assert _stored(filename=filename).named_for_sandbox(taken).filename == expected


@pytest.mark.asyncio
async def test_two_uploads_named_alike_are_both_staged_and_the_model_learns_both_names() -> None:
    files = _files(_stored("file-a", "data.csv"), _stored("file-b", "data.csv"))
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "container_upload", "file_id": "file-a"},
                {"type": "container_upload", "file_id": "file-b"},
                # The same file again is staged once, under the name it already has.
                {"type": "container_upload", "file_id": "file-a"},
            ],
        }
    ]
    out, stats = await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_TEXT_ONLY,
        fmt="anthropic",
        files=files,
        user_id="u",
        may_read_files=True,
        sandbox_requested=True,
    )
    assert [(s.file_id, s.filename) for s in stats.sandbox_inputs] == [("file-a", "data.csv"), ("file-b", "data-2.csv")]
    markers = [block["text"] for block in out[0]["content"]]
    assert "data.csv" in markers[0]
    assert "data-2.csv" in markers[1]
    assert "data.csv" in markers[2] and "data-2" not in markers[2]


@pytest.mark.asyncio
async def test_container_upload_is_held_for_the_providers_container() -> None:
    files = _files(_stored(), data=b"a,b\n1,2\n")
    block = {"type": "container_upload", "file_id": "file-csv"}
    msgs = [{"role": "user", "content": [block, dict(block)]}]

    out, stats = await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_TEXT_ONLY,
        fmt="anthropic",
        files=files,
        user_id="u",
        may_read_files=True,
        provider_container=True,
    )

    # The block keeps naming the upload, which each candidate is sent a copy of
    # in its own account. The model is shown nothing, and the blob is not read.
    assert out[0]["content"] == [block, block]
    assert [staged.file_id for staged in stats.container_inputs] == ["file-csv"]
    assert stats.files_extracted == 0
    assert files.reads == []


@pytest.mark.asyncio
async def test_container_upload_is_held_and_staged_when_candidates_split() -> None:
    """Some attempts run the code in the provider's container and others on the sandbox."""
    files = _files(_stored(), data=b"a,b\n1,2\n")
    block = {"type": "container_upload", "file_id": "file-csv"}
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Plot this."}, block]}]

    out, stats = await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_TEXT_ONLY,
        fmt="anthropic",
        files=files,
        user_id="u",
        may_read_files=True,
        sandbox_requested=True,
        provider_container=True,
    )

    assert out[0]["content"][1] == block
    assert [staged.file_id for staged in stats.container_inputs] == ["file-csv"]
    assert [staged.file_id for staged in stats.sandbox_inputs] == ["file-csv"]
    assert files.reads == []
    # A sandbox attempt is told where its sandbox holds the file instead.
    staged = stage_container_blocks(out, stats.sandbox_inputs)
    assert staged[0]["content"] == [
        {"type": "text", "text": "Plot this."},
        {"type": "text", "text": "[File available in the code execution sandbox: data.csv]"},
    ]
    assert out[0]["content"][1] == block


def test_container_copies_are_named_without_changing_the_request() -> None:
    msgs: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [{"type": "container_upload", "file_id": "file-csv"}, {"type": "text", "text": "x"}],
        },
        {"role": "assistant", "content": "plain"},
    ]

    named = name_container_copies(msgs, {"file-csv": "file_011Cq"})

    assert named[0]["content"][0] == {"type": "container_upload", "file_id": "file_011Cq"}
    assert named[0]["content"][1] == {"type": "text", "text": "x"}
    assert named[1] == {"role": "assistant", "content": "plain"}
    assert msgs[0]["content"][0]["file_id"] == "file-csv"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fmt", "block"),
    [
        ("openai", {"type": "file", "file": {"file_id": "file-nope"}}),
        ("openai", {"type": "image_url", "image_url": {"url": ""}, "file_id": "file-nope"}),
        ("openai", {"type": "input_file", "file_id": "file-nope"}),
        ("anthropic", {"type": "document", "source": {"type": "file", "file_id": "file-nope"}}),
        ("anthropic", {"type": "image", "source": {"type": "file", "file_id": "file-nope"}}),
    ],
)
async def test_a_block_naming_a_file_the_caller_cannot_reach_refuses(fmt: Any, block: dict[str, Any]) -> None:
    """The ID would otherwise reach the provider, which fails or ignores it with no word of why."""
    msgs = [{"role": "user", "content": [block]}]

    with pytest.raises(AttachedFileUnavailableError, match="file-nope"):
        await normalize_messages(
            msgs,
            config=GatewayConfig(),
            caps=_TEXT_ONLY,
            fmt=fmt,
            files=_files(_stored()),
            user_id="u",
            may_read_files=True,
        )


@pytest.mark.asyncio
async def test_container_upload_naming_an_unknown_file_refuses() -> None:
    """A provider file ID of the caller's choosing must never reach the provider."""
    msgs = [{"role": "user", "content": [{"type": "container_upload", "file_id": "file_someone_elses"}]}]

    with pytest.raises(AttachedFileUnavailableError):
        await normalize_messages(
            msgs,
            config=GatewayConfig(),
            caps=_TEXT_ONLY,
            fmt="anthropic",
            files=_files(_stored()),
            user_id="u",
            may_read_files=True,
            provider_container=True,
        )


@pytest.mark.asyncio
async def test_nested_text_is_rendered_in_the_format_of_the_block_that_holds_it() -> None:
    """Content inside a tool result is rewritten like top-level content, keeping the block around it."""
    msgs: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": [{"type": "image", "source": {"type": "file", "file_id": "file-csv"}}],
                }
            ],
        }
    ]

    out, _ = await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_TEXT_ONLY,
        fmt="anthropic",
        files=_files(_stored()),
        user_id="u",
        may_read_files=True,
    )

    tool_result = out[0]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "toolu_01"
    assert tool_result["content"][0]["type"] == "text"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fmt", "message"),
    [
        (
            "anthropic",
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [{"type": "image", "source": {"type": "file", "file_id": "file-nope"}}],
                    }
                ],
            },
        ),
        (
            "anthropic",
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [{"type": "document", "source": {"type": "file", "file_id": "file-nope"}}],
                    }
                ],
            },
        ),
        (
            "anthropic",
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [{"type": "container_upload", "file_id": "file-nope"}],
                    }
                ],
            },
        ),
        (
            "responses",
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_file", "file_id": "file-nope"}],
            },
        ),
        (
            "responses",
            {
                "type": "custom_tool_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_file", "file_id": "file-nope"}],
            },
        ),
        (
            "responses",
            {
                "type": "custom_tool_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_image", "file_id": "file-nope"}],
            },
        ),
        (
            "responses",
            {
                "type": "computer_call_output",
                "call_id": "call_1",
                "output": {"type": "computer_screenshot", "file_id": "file-nope"},
            },
        ),
        (
            "anthropic",
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "ok"}]},
                    {
                        "type": "document",
                        "source": {
                            "type": "content",
                            "content": [{"type": "image", "source": {"type": "file", "file_id": "file-nope"}}],
                        },
                    },
                ],
            },
        ),
        (
            "anthropic",
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "ok"}]},
                    {
                        "type": "document",
                        "source": {
                            "type": "content",
                            "content": [
                                {"type": "text", "text": "one"},
                                {"type": "image", "source": {"type": "file", "file_id": "file-gone"}},
                            ],
                        },
                    },
                ],
            },
        ),
    ],
)
async def test_a_file_id_inside_a_tool_result_refuses(fmt: Any, message: dict[str, Any]) -> None:
    """A block nested under a tool result names a provider file the same way a top-level block does."""
    with pytest.raises(AttachedFileUnavailableError, match="file-nope|file-gone"):
        await normalize_messages(
            [message],
            config=GatewayConfig(),
            caps=_TEXT_ONLY,
            fmt=fmt,
            files=_files(_stored()),
            user_id="u",
            may_read_files=True,
        )


@pytest.mark.parametrize("strategy", ["describe", "off"])
@pytest.mark.asyncio
async def test_a_document_part_is_judged_by_the_requests_own_vision_strategy(
    monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    """Every part is normalized with the request's config, so the reader of one is the reader of the whole."""
    files = _files(_stored("file-pic", "pic.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")

    async def fake_describe(
        config: GatewayConfig, data_url: str, **_: Any
    ) -> tuple[str | None, CompletionUsage | None]:
        return "an image of a chart", None

    monkeypatch.setattr(cn, "describe_image", fake_describe)
    document = {
        "type": "document",
        "source": {
            "type": "content",
            "content": [
                {"type": "text", "text": "one"},
                {"type": "image", "source": {"type": "file", "file_id": "file-pic"}},
            ],
        },
    }
    out, stats = await normalize_messages(
        [{"role": "user", "content": [document]}],
        config=GatewayConfig(vision_strategy=strategy),
        caps=_TEXT_ONLY,
        fmt="anthropic",
        files=files,
        user_id="u",
        may_read_files=True,
    )

    parts = out[0]["content"][0]["source"]["content"]
    assert parts[0] == {"type": "text", "text": "one"}
    assert parts[1]["type"] == "text"
    if strategy == "describe":
        assert "an image of a chart" in parts[1]["text"]
        assert (stats.images_described, stats.dropped) == (1, 0)
    else:
        assert "omitted" in parts[1]["text"]
        assert (stats.images_described, stats.dropped) == (0, 1)


@pytest.mark.asyncio
async def test_a_payload_nested_past_the_walk_is_refused() -> None:
    """A payload nested until it would overflow the stack is refused, never forwarded as it came."""
    block: Any = {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "text", "text": "deep"}]}
    for _ in range(1200):
        block = {"type": "function_call_output", "call_id": "call_1", "output": [block]}

    with pytest.raises(ProviderUploadFailedError):
        await normalize_messages(
            [{"type": "function_call_output", "call_id": "call_0", "output": [block]}],
            config=GatewayConfig(),
            caps=_TEXT_ONLY,
            fmt="responses",
            files=_files(_stored()),
            user_id="u",
            may_read_files=True,
        )


@pytest.mark.asyncio
async def test_a_computer_screenshot_naming_a_stored_file_is_resolved() -> None:
    files = _files(_stored("file-shot", "shot.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [
        {
            "type": "computer_call_output",
            "call_id": "call_1",
            "output": {"type": "computer_screenshot", "file_id": "file-shot"},
        }
    ]

    out, _ = await normalize_messages(
        msgs, config=GatewayConfig(), caps=_NATIVE, fmt="responses", files=files, user_id="u", may_read_files=True
    )

    assert out[0]["output"]["type"] == "input_image"
    assert out[0]["output"]["image_url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_a_document_built_from_a_stored_image_is_resolved_in_place() -> None:
    """The image of a document built from content is resolved inside it, and the document stays one."""
    files = _files(_stored("file-pic", "pic.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [{"role": "user", "content": [_embedded_document(_stored_image("file-pic"))]}]

    out = await _normalize(msgs, files)

    rewritten = out[0]["content"][0]
    assert rewritten["type"] == "document"
    assert rewritten["source"]["type"] == "content"
    assert rewritten["source"]["content"] == [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64}}
    ]


@pytest.mark.asyncio
async def test_a_tool_result_document_resolves_every_image_it_is_built_from() -> None:
    """A document inside a tool result is walked like a top-level one, each image of it resolved in place."""
    files = _files(_stored("file-own", "own.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": [_embedded_document(_inline_image(), _stored_image("file-own"))],
                }
            ],
        }
    ]

    out = await _normalize(msgs, files)

    document = out[0]["content"][0]["content"][0]
    assert document["type"] == "document"
    parts = document["source"]["content"]
    assert [part["type"] for part in parts] == ["image", "image"]
    assert parts[1]["source"] == {"type": "base64", "media_type": "image/png", "data": _PNG_B64}


@pytest.mark.asyncio
async def test_a_tool_result_document_naming_a_foreign_file_refuses() -> None:
    files = _files(_stored("file-own", "own.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": [_embedded_document(_inline_image(), _stored_image("file-foreign"))],
                }
            ],
        }
    ]

    with pytest.raises(AttachedFileUnavailableError, match="file-foreign"):
        await _normalize(msgs, files)


@pytest.mark.asyncio
async def test_a_document_keeps_every_own_image_it_is_built_from() -> None:
    """Both images of a document are resolved where they stand, and the document stays a document."""
    files = _files(
        _stored("file-one", "one.png", "image/png"),
        _stored("file-two", "two.png", "image/png"),
        data=b"\x89PNG\r\n\x1a\n",
    )
    msgs = [{"role": "user", "content": [_embedded_document(_stored_image("file-one"), _stored_image("file-two"))]}]

    out = await _normalize(msgs, files)

    document = out[0]["content"][0]
    assert document["type"] == "document"
    assert document["source"]["type"] == "content"
    parts = document["source"]["content"]
    assert [part["type"] for part in parts] == ["image", "image"]
    for part in parts:
        assert part["source"] == {"type": "base64", "media_type": "image/png", "data": _PNG_B64}


@pytest.mark.asyncio
async def test_a_document_with_one_foreign_image_refuses() -> None:
    files = _files(_stored("file-one", "one.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    msgs = [{"role": "user", "content": [_embedded_document(_stored_image("file-one"), _stored_image("file-two"))]}]

    with pytest.raises(AttachedFileUnavailableError, match="file-two"):
        await _normalize(msgs, files)


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_a_store_error_naming_a_file_id_refuses(nested: bool) -> None:
    """A lookup that errors must not forward the caller's own file id, at the top level or under a tool result."""
    block = _stored_image("file-own")
    if nested:
        block = {"type": "tool_result", "tool_use_id": "toolu_01", "content": [block]}
    msgs = [{"role": "user", "content": [block]}]

    with pytest.raises(ProviderUploadFailedError):
        await _normalize(msgs, cast(Any, _BrokenLookup()))


@pytest.mark.asyncio
async def test_a_document_nest_too_deep_to_walk_is_refused() -> None:
    """A document built from a document built from ... is refused past the depth the walk reads."""
    block: Any = _inline_image()
    for _ in range(1200):
        block = _embedded_document(block)

    with pytest.raises(ProviderUploadFailedError):
        await _normalize([{"role": "user", "content": [block]}], _files())


@pytest.mark.asyncio
async def test_a_deep_document_nest_under_a_tool_result_is_refused() -> None:
    block: Any = _stored_image("file-own")
    for _ in range(1200):
        block = _embedded_document(block)
    msgs = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": [block]}]}]

    with pytest.raises(ProviderUploadFailedError):
        await _normalize(msgs, _files(_stored("file-own", "own.png", "image/png"), data=b"\x89PNG\r\n\x1a\n"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fmt", "message"),
    [
        ("anthropic", {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "is_error": True}]}),
        ("responses", {"type": "function_call_output", "call_id": "c"}),
    ],
)
async def test_a_nesting_block_without_its_content_field_is_forwarded_intact(fmt: str, message: dict[str, Any]) -> None:
    """Anthropic makes a tool result's content optional, so a block that leaves it out has nothing to walk."""
    out = await _normalize([message], _files(), fmt=fmt)

    assert out == [message]


def _text_document(text: str) -> dict[str, Any]:
    """A document built from content whose content is a string, which Anthropic allows."""
    return {"type": "document", "source": {"type": "content", "content": text}}


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_a_document_whose_content_is_a_string_is_forwarded_intact(nested: bool) -> None:
    """A string content is the caller's text, not a list of parts, so it is forwarded as it stands."""
    document = _text_document("The report says the quarter closed flat.")
    block: Any = document
    if nested:
        block = {"type": "tool_result", "tool_use_id": "toolu_01", "content": [document]}
    msgs = [{"role": "user", "content": [block]}]

    out = await _normalize(msgs, _files())

    forwarded = out[0]["content"][0]["content"][0] if nested else out[0]["content"][0]
    assert forwarded == document


@pytest.mark.asyncio
async def test_a_document_keeps_a_part_that_is_not_a_block() -> None:
    """A part the normalizer does not know is passed through, not dropped from the document."""
    files = _files(_stored("file-pic", "pic.png", "image/png"), data=b"\x89PNG\r\n\x1a\n")
    document: dict[str, Any] = {
        "type": "document",
        "source": {"type": "content", "content": ["a note", _stored_image("file-pic")]},
    }
    msgs = [{"role": "user", "content": [document]}]

    out = await _normalize(msgs, files)

    parts = out[0]["content"][0]["source"]["content"]
    assert parts[0] == "a note"
    assert parts[1]["source"] == {"type": "base64", "media_type": "image/png", "data": _PNG_B64}


@pytest.mark.asyncio
async def test_a_file_id_past_the_scan_limit_is_refused_rather_than_forwarded() -> None:
    """A scan that stops at its limit refuses, because a file id may lie past where it stopped."""
    # The lookup fails on the block's own file id, so this reaches the scan. The scan
    # reads the block, its one list, then that list's items from the end, and the
    # target at the front is read last, after the limit is spent.
    items: list[Any] = [{"type": "image", "source": {"type": "file", "file_id": "file-past"}}]
    items.extend({"type": "text", "text": "filler"} for _ in range(_FILE_ID_SCAN_LIMIT))
    block: dict[str, Any] = {"type": "image", "source": {"type": "file", "file_id": "file-own"}, "items": items}

    with pytest.raises(ProviderUploadFailedError):
        await normalize_messages(
            [{"role": "user", "content": [block]}],
            config=GatewayConfig(),
            caps=_TEXT_ONLY,
            fmt="anthropic",
            files=cast(Any, _BrokenLookup()),
            user_id="u",
            may_read_files=True,
        )


@pytest.mark.asyncio
async def test_a_payload_nested_past_the_depth_bound_is_refused_without_overflowing_the_stack() -> None:
    """The walk refuses past its own depth bound, well before a nest deep enough to exhaust the stack."""
    block: Any = {"type": "text", "text": "deep"}
    for _ in range(_MAX_NEST_DEPTH + 2):
        block = {"type": "tool_result", "tool_use_id": "toolu_01", "content": [block]}

    with pytest.raises(ProviderUploadFailedError):
        await _normalize([{"role": "user", "content": [block]}], _files())


@pytest.mark.asyncio
async def test_a_nest_within_the_depth_bound_is_walked() -> None:
    block: Any = _inline_image()
    for _ in range(_MAX_NEST_DEPTH - 1):
        block = {"type": "tool_result", "tool_use_id": "toolu_01", "content": [block]}

    out = await _normalize([{"role": "user", "content": [block]}], _files())

    walked: Any = out[0]["content"][0]
    for _ in range(_MAX_NEST_DEPTH - 1):
        walked = walked["content"][0]
    assert walked == _inline_image()


@pytest.mark.asyncio
async def test_a_container_upload_whose_lookup_fails_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lookup that errors must not forward the caller's own file id to the provider.

    It refuses as an upstream fault rather than a missing file, because the file
    may well exist and the caller has nothing to correct.
    """

    class _Broken:
        async def staged_upload(self, file_id: str, scope: Any) -> None:
            raise RuntimeError("database unavailable")

    msgs = [{"role": "user", "content": [{"type": "container_upload", "file_id": "file-csv"}]}]

    with pytest.raises(ProviderUploadFailedError):
        await normalize_messages(
            msgs,
            config=GatewayConfig(),
            caps=_TEXT_ONLY,
            fmt="anthropic",
            files=cast(Any, _Broken()),
            user_id="u",
            may_read_files=True,
            provider_container=True,
        )


# --- the inline limit (Gemini) ------------------------------------------------


def _document_msg(size: int, *, filename: str | None = "report.pdf", fmt: str = "openai") -> dict[str, Any]:
    data = base64.b64encode(b"x" * size).decode("ascii")
    if fmt == "anthropic":
        block: dict[str, Any] = {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": data},
        }
    else:
        file_obj: dict[str, Any] = {"file_data": f"data:application/pdf;base64,{data}"}
        if filename:
            file_obj["filename"] = filename
        block = {"type": "file", "file": file_obj}
    return {"role": "user", "content": [block]}


class _Uploads:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[int, str, str]] = []

    async def __call__(self, data: bytes, mime: str, filename: str) -> str:
        self.calls.append((len(data), mime, filename))
        if self.fail:
            raise RuntimeError("upload refused")
        return f"https://generativelanguage.googleapis.com/v1beta/files/f{len(self.calls)}"


async def _normalize_within(
    msgs: list[dict[str, Any]], limit: cn.InlineLimit, fmt: str = "openai"
) -> tuple[list[dict[str, Any]], cn.NormalizationStats]:
    return await normalize_messages(
        msgs,
        config=GatewayConfig(),
        caps=_NATIVE,
        fmt=cast(Any, fmt),
        files=None,
        user_id="u",
        may_read_files=True,
        inline_limit=limit,
    )


@pytest.mark.asyncio
async def test_attachments_within_the_inline_limit_stay_inline() -> None:
    uploads = _Uploads()
    msgs = [_document_msg(30), _document_msg(30)]

    out, stats = await _normalize_within(msgs, cn.InlineLimit(max_bytes=100, upload=uploads))

    assert out == msgs
    assert uploads.calls == []
    # Counted as sent: 30 bytes are 40 in base64.
    assert (stats.inline_bytes, stats.uploaded, stats.oversized) == (80, 0, 0)


@pytest.mark.asyncio
async def test_the_inline_limit_counts_the_encoded_size() -> None:
    """Base64 adds a third, which Gemini counts against its limit."""
    uploads = _Uploads()

    _, stats = await _normalize_within([_document_msg(90)], cn.InlineLimit(max_bytes=100, upload=uploads))

    assert (stats.uploaded, stats.inline_bytes) == (1, 0)


@pytest.mark.asyncio
async def test_an_attachment_past_the_inline_limit_is_uploaded_and_referenced_by_uri() -> None:
    uploads = _Uploads()
    msgs = [_document_msg(60), _document_msg(60, filename=None)]

    out, stats = await _normalize_within(msgs, cn.InlineLimit(max_bytes=100, upload=uploads))

    assert out[0] == msgs[0]
    assert out[1]["content"][0] == {
        "type": "file",
        "file": {
            "file_data": "https://generativelanguage.googleapis.com/v1beta/files/f1",
            "filename": "attachment.pdf",
        },
    }
    assert uploads.calls == [(60, "application/pdf", "")]
    assert (stats.uploaded, stats.oversized) == (1, 0)


@pytest.mark.asyncio
async def test_an_anthropic_attachment_is_uploaded_as_a_file_part_the_bridge_forwards() -> None:
    out, stats = await _normalize_within(
        [_document_msg(200, fmt="anthropic")], cn.InlineLimit(max_bytes=100, upload=_Uploads()), fmt="anthropic"
    )

    assert out[0]["content"][0]["type"] == "file"
    assert out[0]["content"][0]["file"]["filename"] == "attachment.pdf"
    assert stats.uploaded == 1


@pytest.mark.asyncio
async def test_an_upload_refused_for_the_country_keeps_its_refusal() -> None:
    """A country refusal answers the caller with its own detail, so it is not turned into an upload failure."""
    refusal = CountryNotServedError.__new__(CountryNotServedError)

    async def upload(data: bytes, mime: str, filename: str) -> str:
        raise refusal

    with pytest.raises(CountryNotServedError) as raised:
        await _normalize_within([_document_msg(200)], cn.InlineLimit(max_bytes=100, upload=upload))
    assert raised.value is refusal


@pytest.mark.asyncio
@pytest.mark.parametrize("upload", [None, _Uploads(fail=True)])
async def test_an_attachment_that_cannot_be_moved_refuses_the_request(upload: Any) -> None:
    msgs = [_document_msg(200)]

    with pytest.raises(InlineAttachmentsTooLargeError):
        await _normalize_within(msgs, cn.InlineLimit(max_bytes=100, upload=upload))


@pytest.mark.asyncio
async def test_a_refusal_carries_the_describe_usage_it_already_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    """A describe call is paid for before a later block refuses, so the refusal names its usage."""
    usage = CompletionUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18)

    async def fake_describe(config: GatewayConfig, data_url: str, **_: Any) -> tuple[str | None, CompletionUsage]:
        return "a red circle", usage

    monkeypatch.setattr(cn, "describe_image", fake_describe)
    spend = VisionSpend()
    # Images are captioned (text-only) while PDFs go to the provider natively, so this one is refused on upload.
    caps = Capabilities(image=False, pdf=True, source="test")

    with pytest.raises(InlineAttachmentsTooLargeError) as refused:
        await normalize_messages(
            [*_image_msg(), _document_msg(200)],
            config=GatewayConfig(vision_strategy="describe"),
            caps=caps,
            fmt="openai",
            files=None,
            user_id="u",
            may_read_files=True,
            inline_limit=cn.InlineLimit(max_bytes=100),
            vision_spend=spend,
        )

    assert refused.value.vision_usage == usage
    assert spend.usage() == usage


@pytest.mark.asyncio
async def test_a_cancelled_pass_carries_the_describe_usage_it_already_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    """A client that drops during a slow upload cancels the pass, and its describe call is still named."""
    from gateway.api.routes._normalize import normalize_request_messages

    usage = CompletionUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18)
    uploads: list[tuple[bytes, str, str]] = []
    cancelled = asyncio.Event()

    async def fake_describe(config: GatewayConfig, data_url: str, **_: Any) -> tuple[str | None, CompletionUsage]:
        return "a red circle", usage

    async def stalling_upload(data: bytes, mime: str, filename: str) -> str:
        uploads.append((data, mime, filename))
        cancelled.set()
        await asyncio.Event().wait()
        raise AssertionError("the upload should have been cancelled")

    monkeypatch.setattr(cn, "describe_image", fake_describe)
    monkeypatch.setattr(
        "gateway.api.routes._normalize.resolve_capabilities",
        lambda *_args, **_kwargs: Capabilities(image=False, pdf=True, source="test"),
    )
    monkeypatch.setattr(
        "gateway.api.routes._normalize.inline_limit_for",
        lambda *_args, **_kwargs: cn.InlineLimit(max_bytes=100, upload=stalling_upload),
    )
    task = asyncio.create_task(
        normalize_request_messages(
            [*_image_msg(), _document_msg(200)],
            fmt="openai",
            config=GatewayConfig(vision_strategy="describe"),
            provider=cast(Any, AnyLLM.create("gemini", api_key="g-key")),
            model="gemini-2.5-flash",
            files=None,
            user_id="u",
            may_read_files=True,
        )
    )
    await cancelled.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError) as dropped:
        await task
    # The same instance the request was already unwinding, so a caller holding it
    # still sees the usage; raising a fresh one would lose what was paid for.
    assert uploads
    assert cn.vision_usage_of(dropped.value) == usage


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("block", "refused"),
    [
        ({"type": "file", "file": {"file_id": "file_1"}}, True),
        ({"type": "image_url", "file_id": "file_1"}, True),
        ({"type": "image", "source": {"type": "file", "file_id": "file_1"}}, True),
        ({"type": "text", "text": "a file_id lives in my prose"}, False),
        ({"type": "image_url", "image_url": {"url": _PNG_DATA_URL}}, False),
    ],
)
async def test_a_caller_that_may_not_read_files_is_refused_only_for_one_it_named(
    block: dict[str, Any], refused: bool
) -> None:
    """The refusal is the enforcement point for files:read on an attachment, so it must not fire on anything else."""
    messages = [{"role": "user", "content": [block]}]
    call = normalize_messages(
        messages,
        config=GatewayConfig(),
        caps=_NATIVE,
        fmt="anthropic" if block.get("type") == "image" else "openai",
        files=_FakeFiles(),  # type: ignore[arg-type]
        user_id="u",
        may_read_files=False,
    )

    if refused:
        with pytest.raises(KeyScopeMissingError, match="files:read"):
            await call
    else:
        await call


@pytest.mark.asyncio
async def test_a_normalization_given_up_keeps_what_its_describe_calls_spent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The messages are forwarded unchanged, but the caption that ran before the failure is still reported."""
    from any_llm import LLMProvider

    from gateway.api.routes import _normalize
    from gateway.types.normalization_target import VisionSpend

    async def describe_then_fail(*_: Any, vision_spend: VisionSpend, **__: Any) -> Any:
        vision_spend.add(CompletionUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18))
        raise RuntimeError("the second attachment could not be read")

    monkeypatch.setattr(_normalize, "normalize_messages", describe_then_fail)
    spend = VisionSpend()
    messages = _image_msg()

    out, stats = await _normalize.normalize_request_messages(
        messages,
        fmt="openai",
        config=GatewayConfig(vision_strategy="describe"),
        provider=LLMProvider.OPENAI,
        model="gpt-4",
        files=None,
        user_id="u",
        may_read_files=True,
        vision_spend=spend,
    )

    assert out is messages
    usage = stats.vision_usage()
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens) == (11, 7)
    assert spend.usage() == usage


@pytest.mark.asyncio
async def test_a_description_that_ran_stays_counted_when_a_later_file_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's tracker keeps the first caption's tokens through the refusal, so they are still billed."""
    from gateway.types.normalization_target import VisionSpend

    async def fake_describe(
        config: GatewayConfig, data_url: str, **_: Any
    ) -> tuple[str | None, CompletionUsage | None]:
        return "a red circle", CompletionUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18)

    monkeypatch.setattr(cn, "describe_image", fake_describe)
    spend = VisionSpend()
    content = [
        {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}},
        {"type": "file", "file": {"file_id": "file-nope"}},
    ]

    with pytest.raises(AttachedFileUnavailableError, match="file-nope"):
        await normalize_messages(
            [{"role": "user", "content": content}],
            config=GatewayConfig(vision_strategy="describe"),
            caps=_TEXT_ONLY,
            fmt="openai",
            files=_files(),
            user_id="u",
            may_read_files=True,
            vision_spend=spend,
        )

    usage = spend.usage()
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens) == (11, 7)
