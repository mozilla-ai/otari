"""Unit tests for files a provider's own sandbox produced.

Covers reading the produced IDs out of each vocabulary's response, which
providers Otari can read back from, and the requests the client makes.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from types import SimpleNamespace
from typing import Any, cast

import httpx
import httpx2
import pytest
from any_llm import LLMProvider
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice
from any_llm.types.files import AsyncFileDownload
from any_llm.utils.messages_compat import chat_completion_to_message_response

from gateway.adapters.provider_file_adapter import (
    _HTTPX2_TIMEOUT,
    _TIMEOUT,
    AnyLlmProviderFiles,
    _AnyLlmFileSession,
    _declared_size,
)
from gateway.exceptions.files_exceptions import FileOverBudgetError, ProviderFileUnavailableError
from gateway.services.files._provider_files import (
    anthropic_produced_files,
    produced_files_for,
    responses_produced_files,
    store_inline_outputs,
)
from gateway.services.tools import SERVER_TOOL_USE_ID_PREFIX
from gateway.types.provider_account import ResolvedCredential
from gateway.types.provider_file import ProviderFile


@pytest.fixture(autouse=True)
def _no_sdk_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the base URLs the provider SDKs fall back to, so a developer's shell cannot redirect a read."""
    for name in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def _anthropic_reply(*outputs: list[dict[str, str]]) -> SimpleNamespace:
    """A Messages response whose tool-result blocks carry ``outputs``."""
    return SimpleNamespace(
        content=[
            SimpleNamespace(
                type="code_execution_tool_result",
                content=SimpleNamespace(content=[SimpleNamespace(**output) for output in group]),
            )
            for group in outputs
        ]
    )


def test_anthropic_outputs_are_read_whichever_variant_ran() -> None:
    reply = _anthropic_reply(
        [{"type": "code_execution_output", "file_id": "file_01python"}],
        [{"type": "bash_code_execution_output", "file_id": "file_01bash"}],
    )

    assert [file.file_id for file in anthropic_produced_files(reply)] == ["file_01python", "file_01bash"]


def test_anthropic_reply_with_no_files_produces_nothing() -> None:
    assert anthropic_produced_files(_anthropic_reply([])) == []
    assert anthropic_produced_files(SimpleNamespace(content=[SimpleNamespace(type="text", text="hi")])) == []


def test_an_id_cited_twice_is_recorded_once() -> None:
    reply = _anthropic_reply(
        [{"type": "code_execution_output", "file_id": "file_01same"}],
        [{"type": "code_execution_output", "file_id": "file_01same"}],
    )

    assert anthropic_produced_files(reply) == [ProviderFile(file_id="file_01same")]


def test_responses_citations_carry_the_container_and_the_name() -> None:
    reply = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        type="output_text",
                        annotations=[
                            SimpleNamespace(
                                type="container_file_citation",
                                container_id="cntr_1",
                                file_id="cfile_1",
                                filename="bar_plot.png",
                            ),
                            SimpleNamespace(type="url_citation", url="https://example.com"),
                        ],
                    )
                ],
            )
        ]
    )

    assert responses_produced_files(reply) == [
        ProviderFile(file_id="cfile_1", filename="bar_plot.png", container_id="cntr_1")
    ]


def test_only_providers_otari_can_read_back_are_recorded() -> None:
    assert AnyLlmProviderFiles().serves(LLMProvider.ANTHROPIC)
    assert AnyLlmProviderFiles().serves(LLMProvider.OPENAI)
    assert not AnyLlmProviderFiles().serves(LLMProvider.NEBIUS)


def test_a_streamed_messages_result_block_names_its_files() -> None:
    reply = _anthropic_reply([{"file_id": "file_01abc"}])
    event = SimpleNamespace(type="content_block_start", index=0, content_block=reply.content[0])

    assert produced_files_for("messages", event) == [ProviderFile(file_id="file_01abc")]
    # A delta carries no block, and a completed reply is read whole.
    assert produced_files_for("messages", SimpleNamespace(type="content_block_delta", delta=None)) == []
    assert produced_files_for("messages", reply) == [ProviderFile(file_id="file_01abc")]


def test_a_gateway_minted_messages_result_is_outside_provider_file_reporting() -> None:
    reply = _anthropic_reply([{"file_id": "file_otari"}])
    block = reply.content[0]
    block.tool_use_id = f"{SERVER_TOOL_USE_ID_PREFIX}gateway"
    event = SimpleNamespace(type="content_block_start", index=0, content_block=block)

    assert produced_files_for("messages", event) == []
    assert produced_files_for("messages", reply) == []


def test_a_streamed_responses_completion_names_its_files() -> None:
    citation = SimpleNamespace(
        type="container_file_citation", file_id="cfile_1", filename="bar_plot.png", container_id="cntr_1"
    )
    response = SimpleNamespace(output=[SimpleNamespace(content=[SimpleNamespace(annotations=[citation])])])
    event = SimpleNamespace(type="response.completed", response=response)

    expected = [ProviderFile(file_id="cfile_1", filename="bar_plot.png", container_id="cntr_1")]
    assert produced_files_for("responses", event) == expected
    assert produced_files_for("responses", response) == expected
    assert produced_files_for("responses", SimpleNamespace(type="response.output_text.delta")) == []
    # Chat Completions has no native code tool, so nothing is ever read off it.
    assert produced_files_for("chat", response) == []


def test_a_responses_stream_names_a_file_before_it_completes() -> None:
    citation = {"type": "container_file_citation", "file_id": "cfile_1", "filename": "plot.png", "container_id": "c_1"}
    part = SimpleNamespace(annotations=[citation])
    expected = [ProviderFile(file_id="cfile_1", filename="plot.png", container_id="c_1")]

    annotation_added = SimpleNamespace(type="response.output_text.annotation.added", annotation=citation)
    part_added = SimpleNamespace(type="response.content_part.added", part=part)
    part_done = SimpleNamespace(type="response.content_part.done", part=part)
    item = SimpleNamespace(content=[part])
    item_added = SimpleNamespace(type="response.output_item.added", item=item)
    item_done = SimpleNamespace(type="response.output_item.done", item=item)
    snapshot = SimpleNamespace(type="response.in_progress", response=SimpleNamespace(output=[item]))

    for event in (annotation_added, part_added, part_done, item_added, item_done, snapshot):
        assert produced_files_for("responses", event) == expected


def test_a_citation_field_that_is_not_text_is_dropped() -> None:
    citation = SimpleNamespace(type="container_file_citation", file_id="cfile_1", filename=7, container_id=["c_1"])
    event = SimpleNamespace(type="response.output_text.annotation.added", annotation=citation)

    assert produced_files_for("responses", event) == [ProviderFile(file_id="cfile_1")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("file_id", "container_id"), [("../cfile_1", "cntr_1"), ("cfile_1", "cntr/1")])
async def test_an_openai_id_that_could_escape_its_path_reaches_no_provider(
    monkeypatch: pytest.MonkeyPatch, file_id: str, container_id: str
) -> None:
    # any-llm rejects these rather than Otari, as on the Anthropic path below.
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    with pytest.raises(ProviderFileUnavailableError):
        await _read_all(
            _client("openai").read(ProviderFile(file_id=file_id, container_id=container_id), budget_bytes=5)
        )
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("file_id", ["../secret", "..", "a\\b", ""])
async def test_an_anthropic_id_that_could_escape_its_path_reaches_no_provider(
    monkeypatch: pytest.MonkeyPatch, file_id: str
) -> None:
    # any-llm rejects these rather than Otari, so this pins the behavior the
    # Anthropic path relies on instead of validating the ID itself.
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    with pytest.raises(ProviderFileUnavailableError):
        await _read_all(_client().read(ProviderFile(file_id=file_id), budget_bytes=5))
    assert seen == []


def test_a_provider_whose_files_otari_cannot_read_is_refused() -> None:
    # The adapter names the set it serves, and reads back from no other provider.
    with pytest.raises(LookupError, match="nebius"):
        _AnyLlmFileSession(
            provider=LLMProvider.NEBIUS, provider_instance="nebius", credential=ResolvedCredential(api_key="sk-test")
        )


@pytest.mark.asyncio
async def test_both_providers_read_under_one_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))
    anthropic, openai = _client(), _client("openai")

    # Without this each path would inherit its SDK's own 600s read timeout.
    for client, timeout in ((anthropic, _HTTPX2_TIMEOUT), (openai, _TIMEOUT)):
        assert cast("Any", client._llm).client.timeout == timeout
        assert client._connection.timeout == timeout


@pytest.mark.asyncio
async def test_a_failed_read_is_tried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # The copy shares one deadline across every file of a request, so retrying
    # here spends the time the remaining files need.
    seen = _serving(monkeypatch, lambda request, http: http.Response(500))

    with pytest.raises(ProviderFileUnavailableError):
        await _read_all(_client().read(ProviderFile(file_id="file_01abc"), budget_bytes=5))

    assert len(seen) == 1


@pytest.mark.asyncio
async def test_a_connection_that_will_not_close_does_not_reach_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()

    async def _refuses() -> None:
        raise RuntimeError("event loop is closed")

    monkeypatch.setattr(client._connection, "aclose", _refuses)

    await client.aclose()


@pytest.mark.asyncio
async def test_aclose_releases_the_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))
    client = _client()

    await _read_all(client.read(ProviderFile(file_id="file_01abc"), budget_bytes=5))
    await client.aclose()

    assert client._connection.is_closed


@pytest.mark.asyncio
async def test_a_declared_size_is_read_whatever_case_the_header_arrives_in() -> None:
    # AsyncFileDownload promises a plain mapping, which no HTTP header class need back.
    download = AsyncFileDownload(status_code=200, headers={"Content-Length": "9"}, chunks=_no_chunks())

    assert _declared_size(download) == 9


def _serving(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[Any]:
    """Route every httpx and httpx2 ``AsyncClient`` the client opens to ``handler``, returning the requests it saw.

    ``handler`` is called with the request and the module it came from
    (Anthropic's SDK runs on httpx2, OpenAI's on httpx), and answers with that
    module's ``Response``. Patches the constructors rather than passing a
    transport, because the provider SDK builds clients of its own that a caller
    cannot reach.
    """
    seen: list[Any] = []

    def _patch(http: Any) -> None:
        def _recording(request: Any) -> Any:
            seen.append(request)
            return handler(request, http)

        original_init = http.AsyncClient.__init__

        def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = http.MockTransport(_recording)
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(http.AsyncClient, "__init__", patched_init)

    _patch(httpx)
    _patch(httpx2)
    return seen


def _client(
    provider: str = "anthropic", api_base: str | None = None, client_args: dict[str, Any] | None = None
) -> _AnyLlmFileSession:
    member = LLMProvider(provider)
    credential = ResolvedCredential(api_key="sk-test", api_base=api_base, client_args=client_args or {})
    return _AnyLlmFileSession(provider=member, provider_instance=provider, credential=credential)


def _metadata(filename: str = "bar_plot.png") -> dict[str, Any]:
    """Anthropic's file metadata, with every field its SDK requires."""
    return {
        "id": "file_01abc",
        "type": "file",
        "filename": filename,
        "mime_type": "image/png",
        "size_bytes": 5,
        "created_at": "2026-01-01T00:00:00Z",
    }


async def _no_chunks() -> AsyncIterator[bytes]:
    return
    yield  # pragma: no cover


async def _read_all(chunks: AsyncGenerator[bytes, None]) -> bytes:
    async with aclosing(chunks) as stream:
        return b"".join([chunk async for chunk in stream])


@pytest.mark.asyncio
async def test_read_streams_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    data = await _read_all(_client().read(ProviderFile(file_id="file_01abc"), budget_bytes=5))

    assert data == b"chart"
    assert seen[0].url.path == "/v1/files/file_01abc/content"
    assert seen[0].headers["x-api-key"] == "sk-test"


@pytest.mark.asyncio
async def test_an_instances_own_client_args_reach_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    # A proxy an instance is configured to dispatch through has to serve its
    # file reads too, so the settings that reach it are the same ones.
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    client = _client(client_args={"default_headers": {"x-proxy-token": "let-me-in"}})
    await _read_all(client.read(ProviderFile(file_id="file_01abc"), budget_bytes=5))

    assert seen[0].headers["x-proxy-token"] == "let-me-in"


@pytest.mark.asyncio
async def test_an_instance_cannot_widen_the_budget_a_read_runs_under(monkeypatch: pytest.MonkeyPatch) -> None:
    # The copy shares one deadline across every file, so these three stay Otari's.
    seen = _serving(monkeypatch, lambda request, http: http.Response(500))
    client = _client(client_args={"timeout": httpx.Timeout(600.0), "max_retries": 5})

    with pytest.raises(ProviderFileUnavailableError):
        await _read_all(client.read(ProviderFile(file_id="file_01abc"), budget_bytes=5))

    assert len(seen) == 1
    assert cast("Any", client._llm).client.timeout == _HTTPX2_TIMEOUT


@pytest.mark.asyncio
async def test_a_download_that_redirects_is_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    # The connection is handed to the provider SDK, which would otherwise have
    # built one of its own that follows a redirect.
    def _redirects(request: Any, http: Any) -> Any:
        if request.url.host == "cdn.example":
            return http.Response(200, content=b"chart")
        return http.Response(302, headers={"location": "https://cdn.example/blob"})

    _serving(monkeypatch, _redirects)

    data = await _read_all(_client().read(ProviderFile(file_id="file_01abc"), budget_bytes=5))

    assert data == b"chart"


@pytest.mark.asyncio
async def test_a_configured_api_base_is_where_the_download_goes(monkeypatch: pytest.MonkeyPatch) -> None:
    # An instance's api_base names the server, not a versioned prefix.
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    client = _client(api_base="https://anthropic.internal")
    await _read_all(client.read(ProviderFile(file_id="file_01abc"), budget_bytes=5))

    assert str(seen[0].url) == "https://anthropic.internal/v1/files/file_01abc/content"


@pytest.mark.asyncio
async def test_read_refuses_a_declared_size_past_the_budget_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    with pytest.raises(FileOverBudgetError):
        await _read_all(_client().read(ProviderFile(file_id="file_01abc"), budget_bytes=4))


@pytest.mark.asyncio
async def test_read_stops_an_undeclared_size_past_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _body() -> AsyncIterator[bytes]:
        yield b"cha"
        yield b"rt"

    _serving(monkeypatch, lambda request, http: http.Response(200, content=_body()))

    with pytest.raises(FileOverBudgetError):
        await _read_all(_client().read(ProviderFile(file_id="file_01abc"), budget_bytes=4))


@pytest.mark.asyncio
async def test_read_raises_when_the_provider_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _serving(monkeypatch, lambda request, http: http.Response(404))

    with pytest.raises(ProviderFileUnavailableError):
        await _read_all(_client().read(ProviderFile(file_id="file_01abc"), budget_bytes=5))


@pytest.mark.asyncio
async def test_read_raises_when_the_connection_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def _drop(request: Any, http: Any) -> Any:
        raise http.ConnectError("connection refused", request=request)

    _serving(monkeypatch, _drop)

    with pytest.raises(ProviderFileUnavailableError):
        await _read_all(_client().read(ProviderFile(file_id="file_01abc"), budget_bytes=5))


@pytest.mark.asyncio
async def test_an_openai_download_is_keyed_on_the_container(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    data = await _read_all(
        _client("openai").read(ProviderFile(file_id="cfile_1", container_id="cntr_1"), budget_bytes=5)
    )

    assert data == b"chart"
    assert str(seen[0].url) == "https://api.openai.com/v1/containers/cntr_1/files/cfile_1/content"
    assert seen[0].headers["authorization"] == "Bearer sk-test"


@pytest.mark.asyncio
async def test_an_openai_api_base_is_where_the_container_download_goes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, content=b"chart"))

    client = _client("openai", api_base="https://openai.internal/v1")
    await _read_all(client.read(ProviderFile(file_id="cfile_1", container_id="cntr_1"), budget_bytes=5))

    assert str(seen[0].url) == "https://openai.internal/v1/containers/cntr_1/files/cfile_1/content"


@pytest.mark.asyncio
async def test_an_openai_refusal_is_unavailable_and_tried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # With unified exceptions off any-llm re-raises the OpenAI SDK's own error.
    seen = _serving(monkeypatch, lambda request, http: http.Response(404, json={"error": {"message": "gone"}}))

    with pytest.raises(ProviderFileUnavailableError):
        await _read_all(_client("openai").read(ProviderFile(file_id="cfile_1", container_id="cntr_1"), budget_bytes=5))
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_read_refuses_an_openai_file_with_no_container() -> None:
    # The reason reaches the caller, which is what an operator reads in the log.
    with pytest.raises(ProviderFileUnavailableError, match="names no container"):
        await _read_all(_client("openai").read(ProviderFile(file_id="cfile_1"), budget_bytes=5))


@pytest.mark.asyncio
async def test_filename_of_reads_anthropic_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, json=_metadata()))

    assert await _client().filename_of("file_01abc") == "bar_plot.png"
    assert seen[0].url.path == "/v1/files/file_01abc"


@pytest.mark.asyncio
async def test_filename_of_is_none_when_the_lookup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _serving(monkeypatch, lambda request, http: http.Response(404))

    assert await _client().filename_of("file_01abc") is None


@pytest.mark.asyncio
async def test_filename_of_is_none_when_the_metadata_is_not_an_object(monkeypatch: pytest.MonkeyPatch) -> None:
    # A body no reader expects costs the caller the name, never the file it holds.
    _serving(monkeypatch, lambda request, http: http.Response(200, json=["bar_plot.png"]))

    assert await _client().filename_of("file_01abc") is None


@pytest.mark.asyncio
async def test_filename_of_asks_nothing_of_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    # OpenAI's citation already names the file, so there is no metadata call to make.
    seen = _serving(monkeypatch, lambda request, http: http.Response(200, json=_metadata()))

    assert await _client("openai").filename_of("cfile_1") is None
    assert seen == []


@pytest.mark.asyncio
async def test_a_file_the_provider_returns_is_held(monkeypatch: pytest.MonkeyPatch) -> None:
    _serving(monkeypatch, lambda request, http: http.Response(200, json=_metadata()))

    assert await _client().holds("file_01abc") is True


@pytest.mark.asyncio
async def test_a_file_the_provider_does_not_find_is_not_held(monkeypatch: pytest.MonkeyPatch) -> None:
    error = {"type": "error", "error": {"type": "not_found_error", "message": "File not found"}}
    _serving(monkeypatch, lambda request, http: http.Response(404, json=error))

    assert await _client().holds("file_01gone") is False


@pytest.mark.asyncio
async def test_a_lookup_that_fails_otherwise_keeps_the_file_held(monkeypatch: pytest.MonkeyPatch) -> None:
    error = {"type": "error", "error": {"type": "api_error", "message": "unavailable"}}
    _serving(monkeypatch, lambda request, http: http.Response(500, json=error))

    assert await _client().holds("file_01abc") is True


_PNG = "iVBORw0KGgo="  # base64 of the PNG signature, eight bytes


def _gemini_completion() -> ChatCompletion:
    """A chat completion carrying Gemini code execution with one produced image."""
    items = [
        {"type": "executable_code", "id": "code_exec_0", "language": "PYTHON", "code": "plot()"},
        {"type": "code_execution_result", "id": "code_exec_0", "outcome": "OUTCOME_OK", "output": "done"},
        {"type": "code_execution_output", "id": "code_exec_0", "mime_type": "image/png", "data": _PNG},
    ]
    message = ChatCompletionMessage(
        role="assistant", content="Here it is.", extra_content={"google": {"code_execution": items}}
    )
    return ChatCompletion(
        id="c",
        choices=[Choice(index=0, finish_reason="stop", message=message)],
        created=0,
        model="m",
        object="chat.completion",
    )


class _Store:
    def __init__(self, answer: str | None = "file-1") -> None:
        self.answer = answer
        self.stored: list[tuple[bytes, str]] = []

    async def __call__(self, data: bytes, mime_type: str) -> str | None:
        self.stored.append((data, mime_type))
        return self.answer


def _execution_result(reply: Any) -> dict[str, Any]:
    result = next(block for block in reply.content if block.type == "code_execution_tool_result")
    return cast(dict[str, Any], result.model_dump()["content"])


@pytest.mark.asyncio
async def test_a_bridged_gemini_reply_names_its_produced_file_like_anthropic_does() -> None:
    reply = chat_completion_to_message_response(_gemini_completion())
    store = _Store()

    await store_inline_outputs("messages", reply, store)

    dumped = _execution_result(reply)
    assert store.stored == [(b"\x89PNG\r\n\x1a\n", "image/png")]
    assert dumped["content"] == [{"type": "code_execution_output", "file_id": "file-1"}]
    assert "inline_outputs" not in dumped
    assert [file.file_id for file in produced_files_for("messages", reply)] == ["file-1"]


@pytest.mark.asyncio
async def test_a_bridged_output_that_could_not_be_stored_keeps_its_bytes() -> None:
    reply = chat_completion_to_message_response(_gemini_completion())

    await store_inline_outputs("messages", reply, _Store(answer=None))

    dumped = _execution_result(reply)
    assert dumped["content"] == []
    assert dumped["inline_outputs"] == [{"mime_type": "image/png", "data": _PNG}]


@pytest.mark.asyncio
async def test_a_gemini_chat_reply_keeps_the_file_id_instead_of_the_bytes() -> None:
    completion = _gemini_completion()
    store = _Store()

    await store_inline_outputs("chat", completion, store)

    output = completion.choices[0].message.extra_content["google"]["code_execution"][2]  # type: ignore[index]
    assert output == {
        "type": "code_execution_output",
        "id": "code_exec_0",
        "mime_type": "image/png",
        "file_id": "file-1",
    }


@pytest.mark.asyncio
async def test_an_output_that_could_not_be_stored_is_left_as_sent() -> None:
    completion = _gemini_completion()

    await store_inline_outputs("chat", completion, _Store(answer=None))

    output = completion.choices[0].message.extra_content["google"]["code_execution"][2]  # type: ignore[index]
    assert output["data"] == _PNG
    assert "file_id" not in output


@pytest.mark.asyncio
async def test_undecodable_bytes_and_other_dialects_store_nothing() -> None:
    completion = _gemini_completion()
    completion.choices[0].message.extra_content["google"]["code_execution"][2]["data"] = "not base64!"  # type: ignore[index]
    store = _Store()

    await store_inline_outputs("chat", completion, store)
    await store_inline_outputs("responses", _gemini_completion(), store)

    assert store.stored == []
