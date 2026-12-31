"""Wire and file-service checks for provider-generated attachment warnings."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from any_llm.types.messages import MessageResponse
from any_llm.types.responses import Response as ProviderResponse
from fastapi.testclient import TestClient
from httpx2 import Response
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseFailedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.adapters.provider_file_adapter import _AnyLlmFileSession
from gateway.core.config import (
    API_ROOT,
    DEPLOYMENT_PAID_HEADER,
    PROVIDER_HEADER,
    REPORT_UNAVAILABLE_FILES_HEADER,
    UNAVAILABLE_FILES_HEADER,
    GatewayConfig,
)
from gateway.exceptions.files_exceptions import ProviderFileUnavailableError
from gateway.models.files import FileObject
from gateway.models.tenancy import Workspace
from gateway.repositories.files.file_repository import FileRepository
from gateway.services.files import FileService
from gateway.services.files import _service as _files_service
from gateway.services.secret_box import generate_secret_key
from gateway.types.provider_file import ProviderFile

from .conftest import build_test_client
from .test_provider_file_download import CHART, _native_request, _provider_reply, _provider_run_block

_MISSING = "file_missing"
_SAVED = "file_saved"
_ANSWER = "Sales rose 18%."
_EVENT = "otari.unavailable_files"
_OPT_IN = {REPORT_UNAVAILABLE_FILES_HEADER: "1"}
_DIALECTS = ["messages", "responses"]
_DEPLOYMENT_ORIGIN = "https://dashboard.example"
_INFERENCE_ORIGIN = "https://inference.example"


@pytest.fixture
def client(test_config: GatewayConfig, clean_database: None, tmp_path: Path) -> Generator[TestClient]:
    config = test_config.model_copy(
        update={"cors_allow_origins": [_DEPLOYMENT_ORIGIN], "cors_inference_origins": [_INFERENCE_ORIGIN]}
    )
    for test_client in build_test_client(config):
        cast(Any, test_client.app).state.file_store = LocalDirFileStore(str(tmp_path))
        yield test_client


@pytest.fixture(autouse=True)
def secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


@pytest.fixture(autouse=True)
def lookup_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lift the availability lookup's one second limit: past it the reply carries no warning, by design."""
    monkeypatch.setattr(_files_service, "_OUTPUT_AVAILABILITY_TIMEOUT_SECONDS", None)


@pytest.fixture
def file_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail reads of missing files, exercising actual copy reservations and storage writes."""
    reads: list[str] = []

    async def read(_self: Any, file: ProviderFile, *, budget_bytes: int) -> AsyncIterator[bytes]:
        reads.append(file.file_id)
        if file.file_id == _SAVED or (file.file_id == "file_retry" and reads.count("file_retry") > 1):
            yield CHART
        else:
            raise ProviderFileUnavailableError("The provider refused")

    monkeypatch.setattr(_AnyLlmFileSession, "read", read)
    monkeypatch.setattr(_AnyLlmFileSession, "filename_of", AsyncMock(return_value=None))
    return reads


def _output(*ids: str, item_id: str = "msg_test") -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "id": item_id,
        "status": "completed",
        "content": [
            {
                "type": "output_text",
                "text": _ANSWER,
                "annotations": [
                    {
                        "type": "container_file_citation",
                        "file_id": file_id,
                        "container_id": "cntr_test",
                        "filename": "chart.png",
                        "start_index": 0,
                        "end_index": 1,
                    }
                    for file_id in ids
                ],
            }
        ],
    }


def _responses_reply(*ids: str, status: str | None = "completed", output: list[Any] | None = None) -> ProviderResponse:
    return ProviderResponse.model_validate(
        {
            "id": "resp_test",
            "model": "gpt-4o-mini",
            "object": "response",
            "created_at": 0,
            "status": status,
            "output": [_output(*ids)] if output is None else output,
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        }
    )


def _response_terminal(kind: str, reply: ProviderResponse, *, seq: int = 7) -> Any:
    cls = {"completed": ResponseCompletedEvent, "incomplete": ResponseIncompleteEvent, "failed": ResponseFailedEvent}[
        kind
    ]
    return cls(type=f"response.{kind}", sequence_number=seq, response=reply)


async def _stream(*events: Any) -> AsyncIterator[Any]:
    for event in events:
        yield event


def _messages_events(*ids: str) -> list[Any]:
    from anthropic.types import TextBlock
    from any_llm.types.messages import ContentBlockStartEvent, MessageStartEvent, MessageStopEvent

    return [
        MessageStartEvent(type="message_start", message=cast(Any, _provider_reply())),
        ContentBlockStartEvent(type="content_block_start", index=0, content_block=TextBlock(type="text", text=_ANSWER)),
        *(
            ContentBlockStartEvent(type="content_block_start", index=i, content_block=_provider_run_block(file_id))
            for i, file_id in enumerate(ids, start=1)
        ),
        MessageStopEvent(type="message_stop"),
    ]


def _stub_reply(
    monkeypatch: pytest.MonkeyPatch,
    dialect: str,
    *ids: str,
    stream: bool = False,
    status: str | None = "completed",
    events: list[Any] | None = None,
) -> AsyncMock:
    symbol = "amessages" if dialect == "messages" else "aresponses"
    reply: MessageResponse | ProviderResponse
    if dialect == "messages":
        from anthropic.types import TextBlock

        reply = _provider_reply(TextBlock(type="text", text=_ANSWER), *map(_provider_run_block, ids))
        stream_events = _messages_events(*ids)
    else:
        reply = _responses_reply(*ids, status=status)
        stream_events = [
            ResponseCreatedEvent(
                type="response.created", sequence_number=2, response=_responses_reply(status="in_progress")
            ),
            _response_terminal(status if status in {"incomplete", "failed"} else "completed", reply),
        ]
    provider = AsyncMock(return_value=_stream(*(stream_events if events is None else events)) if stream else reply)
    monkeypatch.setattr(f"gateway.api.routes.{dialect}.{symbol}", provider)
    return provider


def _post(
    client: TestClient, headers: dict[str, str], dialect: str, *, stream: bool = False, **kwargs: Any
) -> Response:
    body = (
        _native_request(stream=stream)
        if dialect == "messages"
        else {
            "model": "openai:gpt-4o-mini",
            "input": "plot it",
            "stream": stream,
        }
    )
    return client.post(f"{API_ROOT}/{dialect}", json={**body, **kwargs}, headers=headers)


def _events(response: Response) -> list[tuple[str, dict[str, Any]]]:
    assert response.status_code == 200, response.text
    events = []
    for frame in response.text.split("\n\n"):
        event = next((line[7:] for line in frame.splitlines() if line.startswith("event: ")), None)
        data = next((line[6:] for line in frame.splitlines() if line.startswith("data: ")), None)
        if event is not None and data is not None:
            events.append((event, json.loads(data)))
    return events


def _assert_warning(
    response: Response, dialect: str, ids: list[str], *, stream: bool, terminal: str = "completed"
) -> None:
    assert response.status_code == 200, response.text
    assert _ANSWER in response.text
    assert all(file_id in response.text for file_id in ids)
    payload = {"file_ids": ids, "truncated": False}
    if stream:
        events = _events(response)
        assert events[-2] == (_EVENT, {"type": _EVENT, **payload})
        assert events[-1][0] == ("message_stop" if dialect == "messages" else f"response.{terminal}")
        assert sum(name == _EVENT for name, _ in events) == 1
        assert UNAVAILABLE_FILES_HEADER not in response.headers
    else:
        assert json.loads(response.headers[UNAVAILABLE_FILES_HEADER]) == payload


@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["read", "write"])
def test_failed_copy_is_reported_without_losing_the_reply(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    dialect: str,
    stream: bool,
    failure: str,
) -> None:
    file_id = _MISSING if failure == "read" else _SAVED
    if failure == "write":

        async def refuse_write(_self: Any, _ref: str, chunks: AsyncIterator[bytes]) -> int:
            await anext(chunks)
            raise OSError("storage refused")

        monkeypatch.setattr(LocalDirFileStore, "put_stream", refuse_write)
    _stub_reply(monkeypatch, dialect, file_id, stream=stream)

    response = _post(client, api_key_header | (_OPT_IN if stream else {}), dialect, stream=stream)

    _assert_warning(response, dialect, [file_id], stream=stream)
    assert file_id in file_reads
    assert client.get(f"{API_ROOT}/files/{file_id}/content", headers=api_key_header).status_code == 404


@pytest.mark.parametrize("status", ["completed", "incomplete", "failed", "in_progress", None])
def test_responses_header_only_applies_to_completed_or_incomplete_bodies(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    status: str | None,
) -> None:
    _stub_reply(monkeypatch, "responses", _MISSING, status=status)
    response = _post(client, api_key_header, "responses")
    assert response.status_code == 200, response.text
    assert response.json().get("status") == status
    assert _MISSING in response.text
    if status in {"completed", "incomplete"}:
        _assert_warning(response, "responses", [_MISSING], stream=False)
    else:
        assert UNAVAILABLE_FILES_HEADER not in response.headers


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize("failure", ["provider", "credential", "database"])
def test_copy_setup_failure_still_reports_references(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    stream: bool,
    dialect: str,
    failure: str,
) -> None:
    if failure == "provider":
        monkeypatch.setattr("gateway.api.routes._pipeline._single_candidate_implementation", Mock(return_value=None))
    elif failure == "credential":
        monkeypatch.setattr(
            "gateway.services.files._sandbox_bridge.effective_credential", Mock(side_effect=LookupError)
        )
    else:
        monkeypatch.setattr(
            FileRepository, "existing_ids", AsyncMock(side_effect=OperationalError(None, None, OSError()))
        )
    _stub_reply(monkeypatch, dialect, _MISSING, stream=stream)
    response = _post(client, api_key_header | (_OPT_IN if stream else {}), dialect, stream=stream)
    _assert_warning(response, dialect, [_MISSING], stream=stream)
    assert file_reads == []


@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize("stream", [False, True])
def test_invalid_opt_in_is_rejected_before_provider_dispatch(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch, dialect: str, stream: bool
) -> None:
    provider = _stub_reply(monkeypatch, dialect, _MISSING, stream=stream)
    response = _post(client, api_key_header | {REPORT_UNAVAILABLE_FILES_HEADER: "true"}, dialect, stream=stream)
    assert response.status_code == 400
    detail = response.json()["error"]["message"] if dialect == "messages" else response.json()["detail"]
    assert REPORT_UNAVAILABLE_FILES_HEADER in detail
    assert "Send 1 or omit" in detail
    provider.assert_not_awaited()


@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize("value", [None, "", " \t"])
def test_unopted_streams_keep_the_provider_format(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    dialect: str,
    value: str | None,
) -> None:
    _stub_reply(monkeypatch, dialect, _MISSING, stream=True)
    headers = api_key_header if value is None else api_key_header | {REPORT_UNAVAILABLE_FILES_HEADER: value}
    response = _post(client, headers, dialect, stream=True)
    assert _MISSING in response.text
    assert all(name != _EVENT for name, _ in _events(response))
    assert file_reads == [_MISSING]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["disabled", "no_bridge"])
def test_reporting_runs_without_the_file_bridge(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    stream: bool,
    mode: str,
) -> None:
    headers = api_key_header | ({REPORT_UNAVAILABLE_FILES_HEADER: " \t1\t "} if stream else {})
    if mode == "disabled":
        monkeypatch.setattr(cast(Any, client.app).state.config, "files_api_enabled", False)
    else:
        monkeypatch.setattr("gateway.api.routes.messages.build_sandbox_file_bridge", Mock(return_value=None))
    _stub_reply(monkeypatch, "messages", _MISSING, _SAVED, _MISSING, stream=stream)

    response = _post(client, headers, "messages", stream=stream)

    _assert_warning(response, "messages", [_MISSING, _SAVED], stream=stream)
    _stub_reply(monkeypatch, "messages", stream=stream)
    empty = _post(client, headers, "messages", stream=stream)
    assert empty.status_code == 200
    assert UNAVAILABLE_FILES_HEADER not in empty.headers
    if stream:
        assert all(name != _EVENT for name, _ in _events(empty))
    assert file_reads == []


@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize("stream", [False, True])
def test_only_the_failed_file_is_reported(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    dialect: str,
    stream: bool,
) -> None:
    _stub_reply(monkeypatch, dialect, _MISSING, _SAVED, _MISSING, stream=stream)
    response = _post(client, api_key_header | (_OPT_IN if stream else {}), dialect, stream=stream)
    _assert_warning(response, dialect, [_MISSING], stream=stream)
    assert _SAVED in response.text
    download = client.get(f"{API_ROOT}/files/{_SAVED}/content", headers=api_key_header)
    assert download.status_code == 200
    assert download.content == CHART


def _upload(client: TestClient, headers: dict[str, str]) -> str:
    response = client.post(
        f"{API_ROOT}/files",
        headers=headers,
        files={"file": ("chart.png", CHART, "image/png")},
        data={"purpose": "user_data"},
    )
    assert response.status_code == 200, response.text
    return cast(str, response.json()["id"])


def test_lookup_uses_the_billed_user_workspace_and_metadata_state(
    client: TestClient,
    api_key_header: dict[str, str],
    test_user: dict[str, Any],
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
) -> None:
    rows = [db_session.get_one(FileObject, _upload(client, api_key_header)) for _ in range(9)]
    permanent, future, expiring_now, foreign_user, foreign_workspace, pending, deleted, expired, missing_storage = rows
    workspace = db_session.get_one(Workspace, foreign_workspace.workspace_id)
    other_workspace = Workspace(name="another workspace", organization_id=workspace.organization_id)
    db_session.add(other_workspace)
    db_session.flush()
    now = datetime.now(UTC)
    future.expires_at = now + timedelta(hours=1)
    expiring_now.expires_at = now
    foreign_user.user_id = test_user["user_id"]
    foreign_workspace.workspace_id = other_workspace.id
    pending.pending_since = now
    deleted.deleted_at = now
    expired.expires_at = now - timedelta(seconds=1)
    missing_storage.storage_ref = None
    ids = [row.id for row in rows]
    unavailable = ids[3:]
    db_session.commit()
    monkeypatch.setattr("gateway.repositories.files.file_repository.datetime", Mock(now=Mock(return_value=now)))
    observed = AsyncMock(side_effect=FileRepository.available_ids)
    monkeypatch.setattr(FileRepository, "available_ids", lambda self, *args, **kwargs: observed(self, *args, **kwargs))
    _stub_reply(monkeypatch, "responses", *ids)

    response = _post(client, api_key_header, "responses")

    _assert_warning(response, "responses", unavailable, stream=False)
    observed.assert_awaited_once()
    assert file_reads == []
    assert all(row.id in response.text for row in (permanent, future, expiring_now))


@pytest.mark.parametrize("competing_copy_finishes", [False, True])
def test_a_competing_copy_is_never_repeated(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    competing_copy_finishes: bool,
) -> None:
    file_id = _upload(client, api_key_header)
    with db_session_factory() as db:
        db.get_one(FileObject, file_id).pending_since = datetime.now(UTC)
        db.commit()

    original = FileService.existing_output_ids

    async def existing(service: FileService, ids: list[str]) -> set[str]:
        found = await original(service, ids)
        assert found == {file_id}
        if competing_copy_finishes:
            with db_session_factory() as db:
                db.get_one(FileObject, file_id).pending_since = None
                db.commit()
        return found

    monkeypatch.setattr(FileService, "existing_output_ids", existing)
    _stub_reply(monkeypatch, "messages", file_id)

    response = _post(client, api_key_header, "messages")

    assert response.status_code == 200, response.text
    if competing_copy_finishes:
        assert UNAVAILABLE_FILES_HEADER not in response.headers
    else:
        _assert_warning(response, "messages", [file_id], stream=False)
    assert file_reads == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["error", "timeout"])
def test_an_inconclusive_lookup_omits_the_warning_and_delivers_the_reply(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    stream: bool,
    failure: str,
) -> None:
    async def lookup_availability(*args: object, **kwargs: object) -> set[str]:
        if failure == "error":
            raise OperationalError(None, None, OSError())
        await asyncio.sleep(3)
        pytest.fail("The availability deadline did not interrupt the lookup")

    monkeypatch.setattr(_files_service, "_OUTPUT_AVAILABILITY_TIMEOUT_SECONDS", 1.0)
    lookup = AsyncMock(side_effect=lookup_availability)
    monkeypatch.setattr(FileRepository, "available_ids", lookup)
    _stub_reply(monkeypatch, "messages", _SAVED, stream=stream)
    headers = api_key_header | (_OPT_IN if stream else {"Idempotency-Key": "attachment-lookup-failure"})

    response = _post(client, headers, "messages", stream=stream)

    assert response.status_code == 200, response.text
    assert _ANSWER in response.text and _SAVED in response.text
    assert UNAVAILABLE_FILES_HEADER not in response.headers
    if stream:
        events = _events(response)
        assert all(name != _EVENT for name, _ in events)
        assert events[-1][0] == "message_stop"
    else:
        replay = _post(client, headers, "messages")
        assert replay.headers["Otari-Idempotent-Replayed"] == "true"
        assert UNAVAILABLE_FILES_HEADER not in replay.headers
        assert replay.json() == response.json()
    lookup.assert_awaited_once()
    assert file_reads == [_SAVED]
    assert client.get(f"{API_ROOT}/files/{_SAVED}/content", headers=api_key_header).content == CHART


def test_a_stream_copy_that_succeeds_on_retry_is_omitted(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
) -> None:
    _stub_reply(monkeypatch, "messages", "file_retry", _MISSING, "file_retry", stream=True)
    response = _post(client, api_key_header | _OPT_IN, "messages", stream=True)

    _assert_warning(response, "messages", [_MISSING], stream=True)
    assert file_reads == ["file_retry", _MISSING, "file_retry"]
    assert client.get(f"{API_ROOT}/files/file_retry/content", headers=api_key_header).content == CHART


@pytest.mark.parametrize("terminal", ["completed", "incomplete"])
def test_a_citation_first_seen_in_the_responses_terminal_event_is_checked(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    terminal: str,
) -> None:
    _stub_reply(monkeypatch, "responses", _MISSING, stream=True, status=terminal)
    opted_in = _post(client, api_key_header | _OPT_IN, "responses", stream=True)
    _stub_reply(monkeypatch, "responses", _MISSING, stream=True, status=terminal)
    plain = _post(client, api_key_header, "responses", stream=True)

    _assert_warning(opted_in, "responses", [_MISSING], stream=True, terminal=terminal)
    original_frames = _events(plain)
    assert [frame for frame in _events(opted_in) if frame[0] != _EVENT] == original_frames
    assert [payload["sequence_number"] for _, payload in original_frames] == [2, 7]
    assert file_reads == [_MISSING, _MISSING]
    if terminal == "incomplete":
        assert original_frames[-1][1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}


@pytest.mark.parametrize("ending", ["failed", "cut", "error_after_terminal"])
def test_failed_or_cut_responses_streams_keep_their_existing_behavior(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    ending: str,
) -> None:
    reply = _responses_reply(_MISSING)
    cited = ResponseOutputItemDoneEvent(
        type="response.output_item.done", sequence_number=1, output_index=0, item=reply.output[0]
    )
    if ending == "error_after_terminal":

        async def broken() -> AsyncIterator[Any]:
            yield cited
            yield _response_terminal("completed", reply)
            raise RuntimeError("provider cut off")

        monkeypatch.setattr("gateway.api.routes.responses.aresponses", AsyncMock(return_value=broken()))
    else:
        terminal = (
            [_response_terminal("failed", _responses_reply(_MISSING, status="failed"))] if ending == "failed" else []
        )
        _stub_reply(monkeypatch, "responses", stream=True, events=[cited, *terminal])

    response = _post(client, api_key_header | _OPT_IN, "responses", stream=True)

    assert _MISSING in response.text
    assert all(name != _EVENT for name, _ in _events(response))
    assert _events(response)[-1][0] == ("response.failed" if ending == "failed" else "error")
    assert _MISSING in file_reads


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_replay_preserves_the_original_warning_without_rechecking(
    client: TestClient,
    api_key_header: dict[str, str],
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    dialect: str,
) -> None:
    file_id = _upload(client, api_key_header)
    row = db_session.get_one(FileObject, file_id)
    row.pending_since = datetime.now(UTC)
    db_session.commit()
    headers = api_key_header | {"Idempotency-Key": "attachment-warning"}
    provider = _stub_reply(monkeypatch, dialect, file_id)

    first = _post(client, headers, dialect)
    _assert_warning(first, dialect, [file_id], stream=False)
    row.pending_since = None
    db_session.commit()
    copy = AsyncMock()
    lookup = AsyncMock()
    monkeypatch.setattr(FileService, "existing_output_ids", copy)
    monkeypatch.setattr(FileService, "available_output_ids", lookup)
    replayed = _post(client, headers | _OPT_IN, dialect)

    assert replayed.status_code == 200, replayed.text
    assert replayed.headers["Otari-Idempotent-Replayed"] == "true"
    assert replayed.headers[UNAVAILABLE_FILES_HEADER] == first.headers[UNAVAILABLE_FILES_HEADER]
    assert replayed.json() == first.json()
    provider.assert_awaited_once()
    copy.assert_not_awaited()
    lookup.assert_not_awaited()
    assert file_reads == []


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_a_replay_says_whether_the_deployment_paid(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    dialect: str,
) -> None:
    """docs/api-reference.md lists it among the serving headers a retry gets back."""
    _stub_reply(monkeypatch, dialect)
    headers = api_key_header | {"Idempotency-Key": "who-paid"}

    first = _post(client, headers, dialect)
    replay = _post(client, headers, dialect)

    assert first.status_code == 200, first.text
    assert replay.headers["Otari-Idempotent-Replayed"] == "true"
    assert replay.headers[DEPLOYMENT_PAID_HEADER] == first.headers[DEPLOYMENT_PAID_HEADER]
    assert replay.headers[PROVIDER_HEADER] == first.headers[PROVIDER_HEADER]


@pytest.mark.parametrize("origin", [_DEPLOYMENT_ORIGIN, _INFERENCE_ORIGIN])
@pytest.mark.parametrize("dialect", _DIALECTS)
def test_each_cors_policy_allows_opt_in_and_exposes_the_automatic_warning(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    origin: str,
    dialect: str,
) -> None:
    preflight = client.options(
        f"{API_ROOT}/{dialect}",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": REPORT_UNAVAILABLE_FILES_HEADER,
        },
    )
    assert preflight.status_code == 200, preflight.text
    assert preflight.headers["Access-Control-Allow-Origin"] == origin
    assert REPORT_UNAVAILABLE_FILES_HEADER.lower() in preflight.headers["Access-Control-Allow-Headers"].lower()
    _stub_reply(monkeypatch, dialect, _MISSING)

    response = _post(client, api_key_header | {"Origin": origin}, dialect)

    _assert_warning(response, dialect, [_MISSING], stream=False)
    assert response.headers["Access-Control-Allow-Origin"] == origin
    assert UNAVAILABLE_FILES_HEADER.lower() in response.headers["Access-Control-Expose-Headers"].lower()


@pytest.mark.parametrize("stream", [False, True])
def test_a_multi_round_tool_loop_reports_only_client_visible_references(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    serve_search_on_fake: Callable[..., None],
    stream: bool,
) -> None:
    serve_search_on_fake()
    forwarded = "file_forwarded"
    hidden = "file_internal"
    final_id = "file_final"
    call = ResponseFunctionToolCall(
        id="fc_test", type="function_call", call_id="call_test", name="web_search", arguments='{"query":"otari"}'
    )
    first = _responses_reply(
        output=[_output(forwarded, item_id="msg_visible"), _output(hidden, item_id="msg_hidden"), call]
    )
    final = _responses_reply(final_id)
    if stream:
        first_visible = _stream(
            ResponseCreatedEvent(
                type="response.created", sequence_number=0, response=_responses_reply(status="in_progress")
            ),
            ResponseOutputItemDoneEvent(
                type="response.output_item.done", sequence_number=1, output_index=0, item=first.output[0]
            ),
            ResponseOutputItemAddedEvent(
                type="response.output_item.added", sequence_number=2, output_index=2, item=call
            ),
            _response_terminal("completed", first, seq=3),
        )
        final_visible = _stream(_response_terminal("completed", final, seq=0))
        provider = AsyncMock(side_effect=[first_visible, final_visible])
    else:
        provider = AsyncMock(side_effect=[first, final])
    monkeypatch.setattr("gateway.services.mcp_loop_responses.aresponses", provider)

    response = _post(
        client,
        api_key_header | (_OPT_IN if stream else {}),
        "responses",
        stream=stream,
        tools=[{"type": "otari_web_search"}],
    )

    expected = [forwarded, final_id] if stream else [final_id]
    _assert_warning(response, "responses", expected, stream=stream)
    assert hidden not in response.text
    assert hidden not in file_reads
    assert (forwarded in response.text) == stream
    assert (forwarded in file_reads) == stream
    assert provider.await_count == 2


@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize("stream", [False, True])
def test_large_reports_truncate_only_the_http_header(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch, dialect: str, stream: bool
) -> None:
    monkeypatch.setattr(cast(Any, client.app).state.config, "files_api_enabled", False)
    ids = [f"file_{index}_" + "a" * 1400 for index in range(4)]
    _stub_reply(monkeypatch, dialect, *ids, stream=stream)

    response = _post(client, api_key_header | (_OPT_IN if stream else {}), dialect, stream=stream)

    if stream:
        _assert_warning(response, dialect, ids, stream=True)
    else:
        assert response.status_code == 200, response.text
        assert all(file_id in response.text for file_id in ids)
        warning = response.headers[UNAVAILABLE_FILES_HEADER]
        assert len(warning.encode("ascii")) <= 4096
        assert json.loads(warning) == {"file_ids": ids[:2], "truncated": True}


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_pinned_provider_sdk_helpers_can_read_an_opted_in_gateway_stream(
    client: TestClient,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    file_reads: list[str],
    dialect: str,
) -> None:
    import httpx2
    from anthropic import Anthropic
    from openai import OpenAI

    _stub_reply(monkeypatch, dialect, _MISSING, stream=True)
    response = _post(client, api_key_header | _OPT_IN, dialect, stream=True)
    _assert_warning(response, dialect, [_MISSING], stream=True)

    def serve_stream(request: httpx2.Request) -> httpx2.Response:
        assert request.headers[REPORT_UNAVAILABLE_FILES_HEADER] == "1"
        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, content=response.content)

    mock_http = httpx2.Client(transport=httpx2.MockTransport(serve_stream))
    if dialect == "messages":
        with (
            Anthropic(api_key="mock", base_url="https://sdk.example", http_client=mock_http) as anthropic_sdk,
            anthropic_sdk.messages.stream(
                model="claude-sonnet-4-5",
                max_tokens=50,
                messages=[{"role": "user", "content": "plot it"}],
                extra_headers=_OPT_IN,
            ) as messages,
        ):
            assert [event.type for event in messages][-2:] == [_EVENT, "message_stop"]
            assert messages.get_final_message().id == "msg_test"
    else:
        with OpenAI(api_key="mock", base_url="https://sdk.example", http_client=mock_http) as openai_sdk:
            with openai_sdk.responses.stream(model="gpt-4o-mini", input="plot it", extra_headers=_OPT_IN) as responses:
                assert [event.type for event in responses][-2:] == [_EVENT, "response.completed"]
                assert responses.get_final_response().id == "resp_test"
            with (
                openai_sdk.responses.stream(
                    response_id="resp_test", starting_after=2, extra_headers=_OPT_IN
                ) as resumed,
                pytest.raises(TypeError, match="NoneType"),
            ):
                list(resumed)
