"""OpenAI input copies travel through the pinned SDK before Responses dispatch."""

from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from openai.types.responses import Response

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.core.config import API_KEY_HEADER, API_ROOT

from .conftest import ALL_KEY_SCOPES
from .test_provider_file_upload import _upload_file


@pytest.fixture
def tmp_file_store(client: TestClient, tmp_path: Path) -> None:
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))


@pytest.mark.parametrize("dropped", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("executor", ["auto", "provider"])
def test_openai_stages_original_bytes(
    client: TestClient,
    api_key_header: dict[str, str],
    tmp_file_store: None,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    executor: str,
    dropped: bool,
) -> None:
    uploads: list[bytes] = []
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    original_init = httpx.AsyncClient.__init__

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and dropped:
            return httpx.Response(404, json={"error": {"message": "File not found", "type": "not_found_error"}})
        if request.method == "POST":
            uploads.append(request.content)
        return httpx.Response(
            200,
            json={
                "id": "file-provider-copy",
                "object": "file",
                "bytes": 8,
                "created_at": 1,
                "filename": "data.csv",
                "purpose": "user_data",
                "status": "processed",
            },
        )

    def init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = httpx.MockTransport(handle)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    file_id = _upload_file(client, api_key_header)

    async def fake(**kwargs: Any) -> Any:
        sent.append(kwargs)
        response = Response.model_construct(id="resp-test", model="gpt-4o", output=[], usage=None)
        if not stream:
            return response

        async def events() -> Any:
            from openai.types.responses import ResponseCompletedEvent

            yield ResponseCompletedEvent(type="response.completed", response=response, sequence_number=0)

        return events()

    with patch("gateway.api.routes.responses.aresponses", new=fake):
        for _ in range(2):
            result = client.post(
                f"{API_ROOT}/responses",
                headers={**api_key_header, "Otari-Code-Execution": executor},
                json={
                    "model": "openai:gpt-4o",
                    "input": "Read data.csv",
                    "stream": stream,
                    "tools": [
                        {
                            "type": "code_interpreter",
                            "container": {
                                "type": "auto",
                                "file_ids": [file_id, file_id],
                                "memory_limit": "4g",
                            },
                        }
                    ],
                },
            )
            assert result.status_code == 200, result.text
    assert len(uploads) == (2 if dropped else 1)
    assert b"a,b\n1,2\n" in uploads[0]
    assert b"user_data" in uploads[0]
    assert b"3600" in uploads[0]
    assert all(
        call["tools"][0]["container"]
        == {
            "type": "auto",
            "memory_limit": "4g",
            "file_ids": ["file-provider-copy"] * 2,
        }
        for call in sent
    )


@pytest.mark.parametrize("executor", ["auto", "provider", "otari"])
def test_unknown_upstream_id_never_reaches_inference(
    client: TestClient,
    api_key_header: dict[str, str],
    executor: str,
) -> None:
    with patch("gateway.api.routes.responses.aresponses") as inference:
        result = client.post(
            f"{API_ROOT}/responses",
            headers={**api_key_header, "Otari-Code-Execution": executor},
            json={
                "model": "openai:gpt-4o",
                "input": "Read it",
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "file_ids": ["file-upstream"]}}],
            },
        )
    assert result.status_code == 400, result.text
    inference.assert_not_called()


def test_another_users_attachment_is_refused_before_upload_or_inference(
    client: TestClient,
    api_key_obj: dict[str, Any],
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    tmp_file_store: None,
) -> None:
    file_id = _upload_file(client, api_key_header)
    other = client.post(
        f"{API_ROOT}/keys",
        headers=master_key_header,
        json={"key_name": "other", "user_id": "other-user", "scopes": ALL_KEY_SCOPES},
    )
    assert other.status_code == 200, other.text
    other_key = other.json()
    assert other_key["user_id"] != api_key_obj["user_id"]

    with (
        patch("gateway.api.routes.responses.aresponses") as inference,
        patch("gateway.services.files.FileService.provider_file_ids", new_callable=AsyncMock) as upload,
    ):
        result = client.post(
            f"{API_ROOT}/responses",
            headers={API_KEY_HEADER: f"Bearer {other_key['key']}", "Otari-Code-Execution": "provider"},
            json={
                "model": "openai:gpt-4o",
                "input": "Read it",
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "file_ids": [file_id]}}],
            },
        )

    assert result.status_code == 400, result.text
    assert result.json()["detail"] == f"Attached file {file_id} does not exist, or holds no bytes here"
    upload.assert_not_called()
    inference.assert_not_called()


@pytest.mark.parametrize("reason", ["disabled", "pepper", "otari", "missing_blob"])
def test_staging_refusals_do_not_upload_or_infer(
    client: TestClient,
    api_key_header: dict[str, str],
    tmp_file_store: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    file_id = _upload_file(client, api_key_header)
    config = cast(Any, client.app).state.config
    if reason == "disabled":
        monkeypatch.setattr(config, "files_provider_upload_enabled", False)
    elif reason == "pepper":
        monkeypatch.setattr(config, "provider_account_pepper", None)
    elif reason == "missing_blob":
        next(tmp_path.rglob(file_id)).unlink()
    else:
        monkeypatch.setattr(config, "sandbox_url", "http://sandbox.invalid")
    with (
        patch("gateway.api.routes.responses.aresponses") as inference,
        patch("gateway.services.files.FileService.provider_file_ids", new_callable=AsyncMock) as upload,
        patch.object(LocalDirFileStore, "get", autospec=True, side_effect=LocalDirFileStore.get) as read,
        patch.object(
            LocalDirFileStore, "get_stream", autospec=True, side_effect=LocalDirFileStore.get_stream
        ) as stream,
    ):
        result = client.post(
            f"{API_ROOT}/responses",
            headers={
                **api_key_header,
                "Otari-Code-Execution": "otari" if reason == "otari" else "provider",
            },
            json={
                "model": "openai:gpt-4o",
                "input": "Read it",
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "file_ids": [file_id]}}],
            },
        )
    assert result.status_code == 400, result.text
    if reason == "otari":
        assert "remove container.file_ids" in result.text
    elif reason == "missing_blob":
        assert f"Attached file {file_id} does not exist" in result.text
    elif reason in {"disabled", "pepper"}:
        assert "This deployment does not upload attached files" in result.text
        read.assert_not_called()
        stream.assert_not_called()
    inference.assert_not_called()
    upload.assert_not_called()


@pytest.mark.parametrize("file_ids", [42, {}, [{}], [42], "file-upstream"])
def test_invalid_file_lists_are_rejected(
    client: TestClient,
    api_key_header: dict[str, str],
    file_ids: Any,
) -> None:
    with patch("gateway.api.routes.responses.aresponses") as inference:
        result = client.post(
            f"{API_ROOT}/responses",
            headers=api_key_header,
            json={
                "model": "openai:gpt-4o",
                "input": "Read it",
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "file_ids": file_ids}}],
            },
        )
    assert result.status_code == 400, result.text
    assert "code_interpreter.container.file_ids must be an array of strings" in result.json()["detail"]
    inference.assert_not_called()


@pytest.mark.parametrize(
    ("container", "forwarded"),
    [
        ({"type": "auto"}, {"type": "auto"}),
        ({"type": "auto", "file_ids": []}, {"type": "auto", "file_ids": []}),
        ({"type": "auto", "file_ids": None}, {"type": "auto"}),
    ],
)
def test_empty_or_omitted_file_list_keeps_existing_path(
    client: TestClient,
    api_key_header: dict[str, str],
    container: dict[str, Any],
    forwarded: dict[str, Any],
) -> None:
    reply = Response.model_construct(id="resp-test", model="gpt-4o", output=[], usage=None)
    with (
        patch("gateway.api.routes.responses.aresponses", new_callable=AsyncMock, return_value=reply) as inference,
        patch("gateway.services.files.FileService.provider_file_ids", new_callable=AsyncMock) as upload,
    ):
        result = client.post(
            f"{API_ROOT}/responses",
            headers=api_key_header,
            json={
                "model": "openai:gpt-4o",
                "input": "Compute 1+1",
                "tools": [{"type": "code_interpreter", "container": container}],
            },
        )
    assert result.status_code == 200, result.text
    assert inference.call_args.kwargs["tools"][0]["container"] == forwarded
    upload.assert_not_called()


@pytest.mark.parametrize("fallback", ["second", "gemini"])
@pytest.mark.parametrize("stream", [False, True])
def test_fallback_prepares_its_own_copies_or_refuses(
    client: TestClient,
    api_key_header: dict[str, str],
    tmp_file_store: None,
    monkeypatch: pytest.MonkeyPatch,
    fallback: str,
    stream: bool,
) -> None:
    from gateway.models.routing import RoutingConfig

    config = cast(Any, client.app).state.config
    monkeypatch.setattr(
        config,
        "routing",
        RoutingConfig.model_validate(
            {
                "policies": {
                    "staging-fallback": {
                        "select": [{"default": "openai:gpt-4o"}],
                        "on_failure": [f"{fallback}:gpt-4o"],
                    }
                }
            }
        ),
    )
    monkeypatch.setitem(config.providers, "second", {"provider_type": "openai", "api_key": "sk-second"})
    file_id = _upload_file(client, api_key_header)
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    failure = httpx.HTTPStatusError("503", request=request, response=httpx.Response(503, request=request))
    reply = Response.model_construct(id="resp-test", model="gpt-4o", output=[], usage=None)

    async def events() -> Any:
        from openai.types.responses import ResponseCompletedEvent

        yield ResponseCompletedEvent(type="response.completed", response=reply, sequence_number=0)

    with (
        patch(
            "gateway.api.routes.responses.aresponses",
            new_callable=AsyncMock,
            side_effect=[failure, events() if stream else reply],
        ) as inference,
        patch(
            "gateway.services.files.FileService.provider_file_ids",
            new_callable=AsyncMock,
            side_effect=[{file_id: "file-first"}, {file_id: "file-second"}],
        ) as upload,
    ):
        result = client.post(
            f"{API_ROOT}/responses",
            headers={**api_key_header, "Otari-Code-Execution": "auto"},
            json={
                "model": "staging-fallback",
                "input": "Read it",
                "stream": stream,
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "file_ids": [file_id]}}],
            },
        )
    if fallback == "gemini":
        assert result.status_code == 400, result.text
        assert inference.await_count == 1
        assert upload.await_count == 1
    else:
        assert result.status_code == 200, result.text
        assert [call.kwargs["tools"][0]["container"]["file_ids"] for call in inference.await_args_list] == [
            ["file-first"],
            ["file-second"],
        ]
        assert upload.await_args_list[0].args[1].identity != upload.await_args_list[1].args[1].identity
