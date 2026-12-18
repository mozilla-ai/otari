"""Deep Agents sandbox backed by Otari's direct code execution API."""

from __future__ import annotations

import base64
import json
import zlib
from threading import Lock
from typing import Any
from uuid import uuid4

import httpx
from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from deepagents.backends.sandbox import BaseSandbox
from pydantic import SecretStr

from ._config import gateway_settings

# Otari runs Python in a persistent interpreter. Keep helpers local and leave room
# for base64 framing under the sandbox's 1 MiB stdout limit.
_SHELL = """
def _otari_shell(command):
    import base64, json, os, signal, subprocess, zlib
    # Deep Agents can escape each byte of a 500 KiB read as six JSON characters.
    limit = 3 * 1024 * 1024
    with subprocess.Popen(["bash", "-c", command], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True) as proc:
        try:
            output = proc.stdout.read(limit + 1)
            while proc.stdout.read(65536):
                pass
            status = proc.wait()
        except BaseException:
            # The interpreter can be interrupted while Bash still has running children.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        packed = zlib.compress(output[:limit])
        if len(packed) > 750 * 1024:
            limit = 750 * 1024
            packed = zlib.compress(output[:limit])
        print(json.dumps([status, len(output) > limit, base64.b64encode(packed).decode()]))
"""

# 8192 result rows at up to 36 bytes each fit alongside 512 KiB of base64-encoded
# file content (including per-file padding) under Boxd's 1 MiB stdout limit.
_TRANSFER_CHUNK_SIZE = 8192

_TRANSFER = """
def _otari_transfer(files, remaining):
    import base64, json
    from pathlib import Path
    results = []
    for name, data in files:
        try:
            path = Path(name)
            if data is None:
                with path.open("rb") as stream:
                    content = stream.read(remaining + 1)
                if len(content) > remaining:
                    results.append(["download_limit_exceeded", None])
                    continue
                remaining -= len(content)
                data = base64.b64encode(content).decode()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(base64.b64decode(data))
                data = None
            results.append([None, data])
        except FileNotFoundError:
            results.append(["file_not_found", None])
        except PermissionError:
            results.append(["permission_denied", None])
        except IsADirectoryError:
            results.append(["is_directory", None])
        except (OSError, ValueError):
            results.append(["invalid_path", None])
    print(json.dumps(results))
"""


class OtariSandbox(BaseSandbox):
    """Run shell and filesystem operations in one lazily allocated Otari container."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        container_id: str | None = None,
        environment: str | None = None,
        user: str | None = None,
    ) -> None:
        if container_id is not None:
            container_id = container_id.strip()
        if container_id is not None and container_id.lower() in ("", "auto"):
            raise ValueError("To resume a sandbox, pass a container ID returned by Otari.")
        options = {"base_url": base_url}
        if api_key is not None:
            options["api_key"] = api_key
        settings = gateway_settings(options)
        self._url = settings["base_url"].rstrip("/") + "/code/execute"
        self._key = SecretStr(settings["api_key"])
        self._options = {k: v for k, v in {"user": user, "environment": environment}.items() if v is not None}
        self._container_id = container_id
        self._allocation_uncertain = False
        self._id = container_id or str(uuid4())
        self._lock = Lock()

    @property
    def id(self) -> str:
        """Stable backend identity, available before the first billed request."""
        return self._id

    @property
    def container_id(self) -> str | None:
        """Gateway container ID for resuming this sandbox until it expires."""
        return self._container_id

    @property
    def allocation_uncertain(self) -> bool:
        """Whether the first request may have run without a confirmed workspace."""
        return self._allocation_uncertain

    def _run(self, code: str, timeout: int | None = None) -> ExecuteResponse:
        if timeout is not None and timeout < 1:
            raise ValueError("Otari requires a positive timeout in seconds.")
        if self._allocation_uncertain:
            raise RuntimeError(
                "The first sandbox allocation is uncertain. Check its outcome before starting a new session."
            )
        body: dict[str, Any] = {**self._options, "code": code, "container": self._container_id or "auto"}
        if timeout is not None:
            body["timeout_seconds"] = timeout
        # A lost response can strand a completed write in a workspace we cannot address.
        self._allocation_uncertain = self._container_id is None
        response = httpx.post(
            self._url,
            headers={"Authorization": f"Bearer {self._key.get_secret_value()}"},
            json=body,
            timeout=(timeout or 60) + 30,
        )
        if response.is_client_error:
            self._allocation_uncertain = False
        response.raise_for_status()
        container = response.headers.get("Otari-Container-Id")
        # A failed lease write omits the header even when execution completed.
        if container is not None:
            container = container.strip()
            if container.lower() in ("", "auto") or (self._container_id and container != self._container_id):
                raise RuntimeError("Otari did not confirm the requested sandbox container.")
            self._container_id = container
            self._allocation_uncertain = False
        result = response.json()
        # Boxd can report a restarted interpreter on stderr alongside a successful frame.
        if result["return_code"] not in (0, None) or not result["stdout"].strip():
            return ExecuteResponse(output=result["stdout"] + result["stderr"], exit_code=result["return_code"] or 1)
        return ExecuteResponse(output=result["stdout"], exit_code=0)

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run Bash remotely, combining stderr and stdout in write order."""
        with self._lock:
            result = self._run(f"{_SHELL}\n_otari_shell({command!r})", timeout)
        if result.exit_code != 0:
            return result
        status, truncated, data = json.loads(result.output)
        decoder = zlib.decompressobj()
        output = decoder.decompress(base64.b64decode(data, validate=True), 3 * 1024 * 1024 + 1)
        if not decoder.eof or len(output) > 3 * 1024 * 1024:
            raise ValueError("Invalid or oversized Otari sandbox response.")
        return ExecuteResponse(output=output.decode(errors="replace"), exit_code=status, truncated=truncated)

    def _transfer_chunk(
        self, chunk: list[tuple[str, str | None]], remaining: int
    ) -> list[tuple[str | None, bytes | None]]:
        result = self._run(f"{_TRANSFER}\n_otari_transfer({chunk!r}, {remaining})")
        if result.exit_code != 0:
            raise RuntimeError("Otari sandbox file transfer failed.")
        rows = json.loads(result.output)
        if len(rows) != len(chunk):
            raise ValueError("Unexpected number of Otari sandbox file results.")
        return [(error, base64.b64decode(data, validate=True) if data is not None else None) for error, data in rows]

    def _transfer(self, files: list[tuple[str, str | None]]) -> list[tuple[str | None, bytes | None]]:
        remaining = 512 * 1024
        results: list[tuple[str | None, bytes | None]] = []
        # Keep other commands on this instance out of the workspace between chunks.
        with self._lock:
            for start in range(0, len(files), _TRANSFER_CHUNK_SIZE):
                if self._allocation_uncertain:
                    break
                chunk = files[start : start + _TRANSFER_CHUNK_SIZE]
                try:
                    rows = self._transfer_chunk(chunk, remaining)
                    remaining -= sum(len(content) for _, content in rows if content is not None)
                    if remaining < 0:
                        raise ValueError("Oversized Otari sandbox file response.")
                except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    refused = isinstance(exc, httpx.HTTPStatusError) and exc.response.is_client_error
                    error = "request_refused" if refused else "outcome_unknown"
                    results.extend([(error, None)] * len(chunk))
                    break
                results.extend(rows)
        results.extend([("not_attempted", None)] * (len(files) - len(results)))
        return results

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Write binary files, creating parent directories as needed."""
        results = self._transfer([(path, base64.b64encode(data).decode()) for path, data in files])
        return [
            FileUploadResponse(path=path, error=error) for (path, _), (error, _) in zip(files, results, strict=True)
        ]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Read up to 512 KiB per batch, reporting oversized files individually."""
        results = self._transfer([(path, None) for path in paths])
        return [
            FileDownloadResponse(path=path, error=error, content=content)
            for path, (error, content) in zip(paths, results, strict=True)
        ]
