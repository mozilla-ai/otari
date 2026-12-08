"""Integration tests for the provider files a routing candidate is sent and the ones it produces.

A provider file ID exists only in the account of the key that uploaded it, so a
candidate that falls over to another key must be sent a copy in that key's
account, and a candidate that cannot hold a copy must not be sent the request.
A file a candidate's own sandbox produced is likewise read back with the key of
the candidate that served. Anthropic's Files API is stubbed at the HTTP level,
and mints IDs per key.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import pytest
from anthropic.types import CodeExecutionOutputBlock, CodeExecutionResultBlock, CodeExecutionToolResultBlock
from any_llm.types.messages import (
    ContentBlockStartEvent,
    MessageResponse,
    MessageStartEvent,
    MessageStopEvent,
    MessageStreamEvent,
    TextBlock,
)
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.models.files import FileObject, FileProviderCopy
from gateway.models.routing import RoutingConfig
from gateway.models.usage import UsageLog
from gateway.ports.model_provider_port import HostedCredential

from .hosted_port_helpers import HostedModelProvider, bind_model_provider

_CODE_TOOL = {"type": "code_execution_20250825", "name": "code_execution"}
_MODEL = "claude-sonnet-4-5"


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={
            "claude-a": {"provider_type": "anthropic", "api_key": "sk-ant-a"},
            "claude-b": {"provider_type": "anthropic", "api_key": "sk-ant-b"},
            "openai": {"api_key": "sk-openai"},
        },
        routing=RoutingConfig.model_validate(
            {
                "policies": {
                    "two-keys": {"select": [{"default": f"claude-a:{_MODEL}"}], "on_failure": [f"claude-b:{_MODEL}"]},
                    "then-openai": {"select": [{"default": f"claude-a:{_MODEL}"}], "on_failure": ["openai:gpt-5"]},
                    # Nothing declares ``anthropic``, so the fallback is served on the deployment's credential.
                    "then-hosted": {
                        "select": [{"default": f"claude-a:{_MODEL}"}],
                        "on_failure": [f"anthropic:{_MODEL}"],
                    },
                }
            }
        ),
    )


@pytest.fixture
def file_store(client: TestClient, tmp_path: Path) -> Generator[None]:
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))
    yield


class _AccountFiles:
    """Anthropic's Files API, minting each copy's ID from the key that uploaded it."""

    def __init__(self) -> None:
        self.uploads: list[str] = []
        self.reads: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and request.url.path.endswith("/content"):
            self.reads.append(request.headers.get("x-api-key", ""))
            return httpx2.Response(200, content=b"chart")
        if request.method == "GET" and "/v1/files/" in request.url.path:
            self.reads.append(request.headers.get("x-api-key", ""))
            return httpx2.Response(200, json=self._metadata(request.url.path.rsplit("/", 1)[-1]))
        if request.method != "POST" or not request.url.path.endswith("/v1/files"):
            return httpx2.Response(404)
        key = request.headers.get("x-api-key", "")
        self.uploads.append(key)
        return httpx2.Response(200, json=self._metadata(f"file_copy_for_{key}"))

    @staticmethod
    def _metadata(file_id: str) -> dict[str, Any]:
        now = datetime.now(UTC)
        return {
            "id": file_id,
            "type": "file",
            "filename": "data.csv",
            "mime_type": "text/csv",
            "size_bytes": 8,
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(hours=1)).isoformat(),
            "downloadable": False,
        }


@pytest.fixture
def account_files(monkeypatch: pytest.MonkeyPatch) -> _AccountFiles:
    stub = _AccountFiles()
    original_init = httpx2.AsyncClient.__init__

    def patched_init(self: httpx2.AsyncClient, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = httpx2.MockTransport(stub.handle)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx2.AsyncClient, "__init__", patched_init)
    return stub


def _reply() -> MessageResponse:
    return MessageResponse(
        id="msg_test",
        type="message",
        role="assistant",
        model=_MODEL,
        content=[TextBlock(type="text", text="ok", citations=None)],
        stop_reason=cast(Any, "end_turn"),
        stop_sequence=None,
        usage=cast(Any, {"input_tokens": 3, "output_tokens": 2}),
    )


def _upload_file(client: TestClient, headers: dict[str, str]) -> str:
    stored = client.post(f"{API_ROOT}/files", headers=headers, files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")})
    assert stored.status_code == 200, stored.text
    return str(stored.json()["id"])


def _run(client: TestClient, headers: dict[str, str], policy: str, file_id: str, provider: AsyncMock) -> Any:
    body = {
        "model": policy,
        "messages": [{"role": "user", "content": [{"type": "container_upload", "file_id": file_id}]}],
        "max_tokens": 100,
        "tools": [_CODE_TOOL],
    }
    with patch("gateway.api.routes.messages.amessages", new=provider):
        return client.post(f"{API_ROOT}/messages", json=body, headers=headers)


def _unavailable() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return httpx.HTTPStatusError("503", request=request, response=httpx.Response(503, request=request))


def test_a_fallover_to_another_key_is_sent_a_copy_in_that_keys_account(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session: Session,
    file_store: None,
    account_files: _AccountFiles,
) -> None:
    file_id = _upload_file(client, api_key_header)
    provider = AsyncMock(side_effect=[_unavailable(), _reply()])

    response = _run(client, api_key_header, "two-keys", file_id, provider)

    assert response.status_code == 200, response.text
    sent = [call.kwargs["messages"][0]["content"][0]["file_id"] for call in provider.await_args_list]
    assert sent == ["file_copy_for_sk-ant-a", "file_copy_for_sk-ant-b"]
    rows = db_session.scalars(select(FileProviderCopy).where(FileProviderCopy.file_id == file_id)).all()
    assert {row.provider_instance for row in rows} == {"claude-a", "claude-b"}
    assert len({row.account_identity for row in rows}) == 2


def test_a_fallover_to_a_provider_that_cannot_hold_a_copy_is_not_sent_the_request(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session: Session,
    file_store: None,
    account_files: _AccountFiles,
) -> None:
    file_id = _upload_file(client, api_key_header)
    provider = AsyncMock(side_effect=[_unavailable(), _reply()])

    response = _run(client, api_key_header, "then-openai", file_id, provider)

    assert response.status_code == 502, response.text
    assert provider.await_count == 1, "the request reached a candidate that cannot open the file"
    rows = db_session.scalars(select(UsageLog)).all()
    assert [(row.provider, row.status) for row in rows if row.status == "error"] == [("claude-a", "error")], (
        "the failure was not recorded against the only provider called"
    )
    # The candidate that could not hold a copy is on record as skipped, not as failed.
    skipped = [row for row in rows if row.status == "absorbed"]
    assert [row.provider for row in skipped] == ["openai"]
    assert (skipped[0].error_message or "").startswith("Skipped: ")


# --- a fallback whose code runs on the sandbox ------------------------------------------------


class _Sandboxed:
    """The sandbox loops and sandboxes a request opened."""

    def __init__(self) -> None:
        self.loop_kwargs: list[dict[str, Any]] = []
        self.sandboxes: list[dict[str, Any]] = []

    async def loop(self, *, completion_kwargs: Any, pool: Any, max_iterations: int, **extra: Any) -> MessageResponse:
        self.loop_kwargs.append(completion_kwargs)
        return _reply()

    def sandbox(self, **kwargs: Any) -> Any:
        self.sandboxes.append(kwargs)
        backend = AsyncMock()
        backend.purpose_hints = lambda: []
        backend.__aenter__ = AsyncMock(return_value=backend)
        backend.__aexit__ = AsyncMock(return_value=None)
        return backend


def _run_with_sandbox(
    client: TestClient, headers: dict[str, str], file_id: str, provider: AsyncMock
) -> tuple[Any, _Sandboxed]:
    sandboxed = _Sandboxed()
    with (
        patch("gateway.api.routes.messages.anthropic_tool_loop", new=sandboxed.loop),
        patch("gateway.api.routes._pipeline.SandboxBackend", new=sandboxed.sandbox),
    ):
        response = _run(client, headers, "then-openai", file_id, provider)
    return response, sandboxed


def test_a_native_head_is_sent_its_copy_and_no_sandbox_opens(
    client: TestClient,
    api_key_header: dict[str, str],
    file_store: None,
    account_files: _AccountFiles,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")
    file_id = _upload_file(client, api_key_header)
    provider = AsyncMock(return_value=_reply())

    response, sandboxed = _run_with_sandbox(client, api_key_header, file_id, provider)

    assert response.status_code == 200, response.text
    sent = [call.kwargs["messages"][0]["content"][0] for call in provider.await_args_list]
    assert sent == [{"type": "container_upload", "file_id": "file_copy_for_sk-ant-a"}]
    assert sandboxed.sandboxes == []


def test_a_fallback_that_runs_the_code_on_the_sandbox_is_given_the_file_there(
    client: TestClient,
    api_key_header: dict[str, str],
    file_store: None,
    account_files: _AccountFiles,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OpenAI fallback cannot hold a copy, and needs none: its sandbox holds the upload."""
    monkeypatch.setenv("OTARI_SANDBOX_URL", "http://127.0.0.1:9999/sandbox")
    file_id = _upload_file(client, api_key_header)
    provider = AsyncMock(side_effect=[_unavailable()])

    response, sandboxed = _run_with_sandbox(client, api_key_header, file_id, provider)

    assert response.status_code == 200, response.text
    # Only the head was given a copy; the fallback's account was never written to.
    assert account_files.uploads == ["sk-ant-a"]
    [loop_kwargs] = sandboxed.loop_kwargs
    assert loop_kwargs["messages"][0]["content"] == [
        {"type": "text", "text": "[File available in the code execution sandbox: data.csv]"}
    ]
    [backend_kwargs] = sandboxed.sandboxes
    assert [staged.file_id for staged in backend_kwargs["files"].inputs] == [file_id]


# --- a file the candidate that served produced -------------------------------------------------

_PRODUCED = "file_01produced"


def _produced_run() -> CodeExecutionToolResultBlock:
    return CodeExecutionToolResultBlock(
        type="code_execution_tool_result",
        tool_use_id="srvtoolu_01",
        content=CodeExecutionResultBlock(
            type="code_execution_result",
            stdout="",
            stderr="",
            return_code=0,
            content=[CodeExecutionOutputBlock(type="code_execution_output", file_id=_PRODUCED)],
        ),
    )


def _producing_reply(*, stream: bool) -> Any:
    if not stream:
        reply = _reply()
        reply.content = [_produced_run()]
        return reply

    async def events() -> AsyncIterator[MessageStreamEvent]:
        yield MessageStartEvent(type="message_start", message=_reply())
        yield ContentBlockStartEvent(type="content_block_start", index=0, content_block=_produced_run())
        yield MessageStopEvent(type="message_stop")

    return events()


def _run_producing(
    client: TestClient, headers: dict[str, str], model: str, provider: AsyncMock, *, stream: bool
) -> Any:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "plot it"}],
        "max_tokens": 100,
        "tools": [_CODE_TOOL],
        "stream": stream,
    }
    with patch("gateway.api.routes.messages.amessages", new=provider):
        return client.post(f"{API_ROOT}/messages", json=body, headers=headers)


@pytest.mark.parametrize("stream", [False, True])
def test_a_file_a_fallback_produced_is_read_back_with_the_fallbacks_key(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session: Session,
    file_store: None,
    account_files: _AccountFiles,
    stream: bool,
) -> None:
    provider = AsyncMock(side_effect=[_unavailable(), _producing_reply(stream=stream)])

    response = _run_producing(client, api_key_header, "two-keys", provider, stream=stream)

    assert response.status_code == 200, response.text
    assert _PRODUCED in response.text
    assert [call.kwargs["api_key"] for call in provider.await_args_list] == ["sk-ant-a", "sk-ant-b"]
    assert account_files.reads, "the produced file was never read back"
    assert set(account_files.reads) == {"sk-ant-b"}
    row = db_session.get(FileObject, _PRODUCED)
    assert row is not None and row.storage_ref is not None
    assert (row.provider, row.provider_instance) == ("anthropic", "claude-b")


class _HostedRegion(HostedModelProvider):
    """Serves ``anthropic`` from a region, whose instance name is no provider's."""

    async def resolve_hosted_credential(
        self, *, organization_id: Any, workspace_id: Any, provider: str, model: str | None
    ) -> HostedCredential | None:
        del organization_id, workspace_id, model
        if provider != "anthropic":
            return None
        return HostedCredential(
            api_key="fleet-key", api_base=None, response_provider="anthropic@eu", implementation="anthropic"
        )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", ["then-hosted", f"anthropic:{_MODEL}"], ids=["fallback", "single"])
def test_a_file_a_hosted_region_produced_is_copied(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session: Session,
    file_store: None,
    account_files: _AccountFiles,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    stream: bool,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    bind_model_provider(client, _HostedRegion("anthropic"))
    head_fails = [_unavailable()] if model == "then-hosted" else []
    provider = AsyncMock(side_effect=[*head_fails, _producing_reply(stream=stream)])

    response = _run_producing(client, api_key_header, model, provider, stream=stream)

    assert response.status_code == 200, response.text
    assert provider.await_args_list[-1].kwargs["api_key"] == "fleet-key"
    assert account_files.reads, "the produced file was never read back"
    assert set(account_files.reads) == {"fleet-key"}
    row = db_session.get(FileObject, _PRODUCED)
    assert row is not None and row.storage_ref is not None
    assert (row.provider, row.provider_instance) == ("anthropic", "anthropic@eu")
