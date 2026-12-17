"""Exercise the remote programs against an isolated test directory."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("deepagents")

from langchain_otari.sandbox import OtariSandbox


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    calls = []
    monkeypatch.setenv("OTARI_API_KEY", "test-token")
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.test/api/v1/")

    def post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> httpx.Response:
        assert url == "https://gateway.test/api/v1/code/execute"
        assert headers == {"Authorization": "Bearer test-token"}
        assert "test-token" not in json["code"]
        calls.append(json)
        process = subprocess.run(
            [sys.executable, "-"], input=json["code"], cwd=tmp_path, capture_output=True, text=True, timeout=10
        )
        assert len(process.stdout.encode()) <= 1024 * 1024
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            headers={"Otari-Container-Id": "otari_cntr_test"},
            json={
                "stdout": process.stdout,
                "stderr": process.stderr or "Interpreter restarted",
                "return_code": process.returncode,
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    return calls


def test_shell(requests: list[dict[str, Any]]) -> None:
    sandbox = OtariSandbox(user="alice", environment="python")
    identity = sandbox.id
    assert sandbox.container_id is None
    result = sandbox.execute("printf 'hello\n'; printf error >&2; exit 17", timeout=5)
    assert result.output == "hello\nerror"
    assert result.exit_code == 17
    assert not result.truncated
    assert sandbox.container_id == "otari_cntr_test"
    assert sandbox.id == identity
    assert requests[0] == {
        "code": requests[0]["code"],
        "container": "auto",
        "timeout_seconds": 5,
        "user": "alice",
        "environment": "python",
    }
    resumed = OtariSandbox(container_id=sandbox.container_id)
    result = resumed.execute("head -c 3200000 /dev/zero")
    assert result.truncated
    assert requests[1]["container"] == sandbox.container_id


def test_files(requests: list[dict[str, Any]], tmp_path: Path) -> None:
    sandbox = OtariSandbox()
    name = "nested/it's a file"
    data = bytes(range(256))
    assert sandbox.upload_files([]) == sandbox.download_files([]) == []
    assert not requests
    assert sandbox.upload_files([(name, data)])[0].error is None
    files = sandbox.download_files(["missing", name, "nested"])
    assert files[0].error == "file_not_found"
    assert files[1].content == data
    assert files[2].error == "is_directory"
    path = str(tmp_path / "note")
    assert sandbox.write(path, "hello").error is None
    assert sandbox.execute("cat note").output == "hello"
    assert sandbox.read(path).error is None
    assert all(call["container"] == "otari_cntr_test" for call in requests[1:])


def test_parallel_calls_share_container(requests: list[dict[str, Any]]) -> None:
    sandbox = OtariSandbox()

    async def run() -> None:
        results = await asyncio.gather(sandbox.aexecute("echo a"), sandbox.aexecute("echo b"))
        assert [r.output for r in results] == ["a\n", "b\n"]

    asyncio.run(run())
    assert [r["container"] for r in requests] == ["auto", "otari_cntr_test"]


@pytest.mark.parametrize("status", [200, 400, 409])
def test_no_fallback(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    def post(url: str, **kwargs: Any) -> httpx.Response:
        assert kwargs["json"]["container"] == "otari_cntr_existing"
        return httpx.Response(
            status, request=httpx.Request("POST", url), headers={"Otari-Container-Id": "otari_cntr_other"}
        )

    monkeypatch.setattr(httpx, "post", post)
    sandbox = OtariSandbox(api_key="test-key", container_id="otari_cntr_existing")
    with pytest.raises(RuntimeError if status == 200 else httpx.HTTPStatusError):
        sandbox.execute("pwd")


def test_download_limit(requests: list[dict[str, Any]], tmp_path: Path) -> None:
    (tmp_path / "large").write_bytes(bytes(512 * 1024 + 1))
    (tmp_path / "empty").touch()
    large, empty = OtariSandbox().download_files(["large", "empty"])
    assert large.error == "download_limit_exceeded"
    assert large.content is None
    assert empty.content == b""


def test_gateway_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def post(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            headers={"Otari-Container-Id": "otari_cntr_test"},
            json={"stdout": "", "stderr": "Execution timed out", "return_code": 124},
        )

    monkeypatch.setattr(httpx, "post", post)
    sandbox = OtariSandbox(api_key="test-key")
    result = sandbox.execute("sleep 10", timeout=1)
    assert result.exit_code == 124
    assert result.output == "Execution timed out"
    assert sandbox.container_id == "otari_cntr_test"


@pytest.mark.parametrize("container_id", ["", "  ", "auto", " AUTO "])
def test_invalid_resume_never_executes(container_id: str, requests: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="container ID"):
        OtariSandbox(container_id=container_id).execute("pwd")
    assert not requests


def test_large_read_frames(requests: list[dict[str, Any]], tmp_path: Path) -> None:
    sandbox = OtariSandbox()
    binary = tmp_path / "binary"
    binary.write_bytes(b"\xff" * (500 * 1024))
    result = sandbox.read(str(binary))
    assert result.file_data is not None
    assert result.file_data["encoding"] == "base64"
    text = tmp_path / "text"
    text.write_text("🌍" * 120000)
    result = asyncio.run(sandbox.aread(str(text)))
    assert result.file_data is not None
    assert result.file_data["content"] == text.read_text()


def test_large_download_batch_shares_limit(requests: list[dict[str, Any]], tmp_path: Path) -> None:
    data = bytes(512 * 1024 - 1)
    (tmp_path / "large").write_bytes(data)
    (tmp_path / "two").write_bytes(b"ab")
    (tmp_path / "one").write_bytes(b"c")
    paths = ["large", *(["missing"] * 40330), "two", "one"]
    results = OtariSandbox().download_files(paths)
    assert len(requests) > 1
    assert [r.path for r in results] == paths
    assert results[0].content == data
    assert all(r.error == "file_not_found" for r in results[1:-2])
    assert results[-2].error == "download_limit_exceeded"
    assert results[-1].content == b"c"


def test_large_upload_batch(requests: list[dict[str, Any]], tmp_path: Path) -> None:
    files = [(".", b"")] * 40330 + [("last", b"done")]
    results = OtariSandbox().upload_files(files)
    assert len(requests) > 1
    assert len(results) == len(files)
    assert all(r.error == "is_directory" for r in results[:-1])
    assert results[-1].error is None
    assert (tmp_path / "last").read_bytes() == b"done"


@pytest.mark.parametrize("failure", ["timeout", "missing_header", "server_error"])
def test_uncertain_first_allocation_blocks_new_workspace(
    requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    send = httpx.post

    def post(url: str, **kwargs: Any) -> httpx.Response:
        response = send(url, **kwargs)
        if failure == "timeout":
            raise httpx.ReadTimeout("response lost")
        if failure == "server_error":
            return httpx.Response(502, request=response.request)
        del response.headers["Otari-Container-Id"]
        return response

    monkeypatch.setattr(httpx, "post", post)
    sandbox = OtariSandbox()
    monkeypatch.setattr("langchain_otari.sandbox._TRANSFER_CHUNK_SIZE", 1)
    results = sandbox.upload_files([("saved", b"first"), ("other", b"second")])
    assert results[0].error == (None if failure == "missing_header" else "outcome_unknown")
    assert results[1].error == "not_attempted"
    assert sandbox.container_id is None
    assert sandbox.allocation_uncertain
    assert sandbox.download_files(["saved"])[0].error == "not_attempted"
    assert (tmp_path / "saved").read_bytes() == b"first"
    with pytest.raises(RuntimeError, match="uncertain"):
        sandbox.execute("pwd")
    assert len(requests) == 1


def test_known_container_keeps_results_without_refresh(
    requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    send = httpx.post

    def post(url: str, **kwargs: Any) -> httpx.Response:
        response = send(url, **kwargs)
        del response.headers["Otari-Container-Id"]
        return response

    monkeypatch.setattr(httpx, "post", post)
    sandbox = OtariSandbox(container_id="otari_cntr_test")
    assert sandbox.upload_files([("note", b"hello")])[0].error is None
    assert sandbox.execute("cat note").output == "hello"
    assert sandbox.container_id == "otari_cntr_test"
    assert [r["container"] for r in requests] == ["otari_cntr_test"] * 2


@pytest.mark.parametrize("failure", ["request_refused", "outcome_unknown"])
def test_partial_upload_preserves_acknowledged_writes(
    requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    monkeypatch.setattr("langchain_otari.sandbox._TRANSFER_CHUNK_SIZE", 1)
    send = httpx.post
    sandbox = OtariSandbox()
    calls = 0

    def post(url: str, **kwargs: Any) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return send(url, **kwargs)
        if failure == "request_refused":
            return httpx.Response(409, request=httpx.Request("POST", url))
        send(url, **kwargs)
        raise httpx.ReadTimeout("response lost")

    monkeypatch.setattr(httpx, "post", post)
    results = sandbox.upload_files([("first", b"a"), ("second", b"b"), ("third", b"c")])
    assert [r.error for r in results] == [None, failure, "not_attempted"]
    assert calls == 2
    assert (tmp_path / "first").read_bytes() == b"a"
    assert (tmp_path / "second").exists() == (failure == "outcome_unknown")
    assert not (tmp_path / "third").exists()


def test_refused_first_request_does_not_bind_session(
    requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = OtariSandbox()

    def refuse(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(429, request=httpx.Request("POST", url))

    with monkeypatch.context() as patch:
        patch.setattr(httpx, "post", refuse)
        with pytest.raises(httpx.HTTPStatusError):
            sandbox.execute("pwd")
    assert sandbox.execute("echo ready").output == "ready\n"
    assert requests[0]["container"] == "auto"


def test_first_command_keeps_output_without_lease(
    requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    send = httpx.post

    def post(url: str, **kwargs: Any) -> httpx.Response:
        response = send(url, **kwargs)
        del response.headers["Otari-Container-Id"]
        return response

    monkeypatch.setattr(httpx, "post", post)
    sandbox = OtariSandbox()
    result = sandbox.execute("printf done; exit 7")
    assert (result.output, result.exit_code) == ("done", 7)
    assert sandbox.container_id is None
    assert sandbox.allocation_uncertain
    with pytest.raises(RuntimeError, match="uncertain"):
        sandbox.execute("pwd")
    assert len(requests) == 1


def test_first_transfer_refusal_returns_file_errors(
    requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(429, request=httpx.Request("POST", url))

    sandbox = OtariSandbox()
    with monkeypatch.context() as patch:
        patch.setattr(httpx, "post", refuse)
        assert sandbox.upload_files([("note", b"hello")])[0].error == "request_refused"
        download = sandbox.download_files(["note"])[0]
        assert download.error == "request_refused"
        assert download.content is None
    assert not sandbox.allocation_uncertain
    assert sandbox.upload_files([("note", b"hello")])[0].error is None
    assert requests[0]["container"] == "auto"
