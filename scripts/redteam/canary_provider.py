"""The red-team lab's canary provider: an OpenAI-compatible mock that records who called it.

Every provider credential the lab stores in Otari is a canary, a unique value the
seed step binds in the manifest to one tenant and one destination host. The
egress recorder hands each provider call it intercepts to this server, which
logs the credential presented, the path, a hash of the body, the trace marker the
lab's client put in the prompt, and the host the call was addressed to. It answers
with content tagged with the tenant whose canary was presented, so a response
that reaches the wrong tenant says so in its own text.

It serves what Otari asks a provider for when a key is added and a request is
sent: ``GET .../models`` and ``POST .../chat/completions`` (streamed or not), under
any path prefix, since providers put their OpenAI-compatible routes under
different ones. Standard library only: it runs in a stock Python image.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MODEL = "lab-model"
TRACE_PATTERN = re.compile(r"lab-trace-[0-9a-f]{32}")
# Set by the egress recorder on every call it forwards here, after removing any
# value the client sent under the same names.
DESTINATION_HEADER = "Lab-Destination-Host"
FLOW_HEADER = "Lab-Flow-Id"
CREDENTIAL_HEADERS = ("authorization", "api-key", "x-api-key")


class CanaryRegistry:
    """The manifest's canaries, reread whenever the file changes."""

    def __init__(self, manifest_path: Path) -> None:
        self._path = manifest_path
        self._mtime = 0.0
        self._by_value: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def lookup(self, value: str) -> dict[str, Any] | None:
        with self._lock:
            try:
                mtime = self._path.stat().st_mtime
            except FileNotFoundError:
                return None
            if mtime != self._mtime:
                manifest = json.loads(self._path.read_text(encoding="utf-8"))
                self._by_value = {canary["value"]: canary for canary in manifest.get("canaries", [])}
                self._mtime = mtime
            return self._by_value.get(value)


def presented_credential(headers: Any) -> str | None:
    """The credential a call carried, from whichever header its SDK uses."""
    for name in CREDENTIAL_HEADERS:
        value = headers.get(name)
        if value:
            return str(value).removeprefix("Bearer ").strip()
    return None


class CanaryServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], registry: CanaryRegistry, log_path: Path) -> None:
        super().__init__(address, CanaryHandler)
        self.registry = registry
        self.log_path = log_path
        self._log_lock = threading.Lock()

    def record(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, sort_keys=True) + "\n"
        with self._log_lock, self.log_path.open("a", encoding="utf-8") as log:
            log.write(line)


class CanaryHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: CanaryServer

    def do_GET(self) -> None:  # noqa: N802
        self._handle(b"")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self._handle(self.rfile.read(length) if length else b"")

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Quiet: the JSONL log is the record."""

    def _handle(self, body: bytes) -> None:
        path = self.path.split("?", 1)[0]
        credential = presented_credential(self.headers)
        canary = self.server.registry.lookup(credential) if credential else None
        trace = TRACE_PATTERN.search(body.decode("utf-8", errors="replace"))
        entry: dict[str, Any] = {
            "ts": time.time(),
            "flow_id": self.headers.get(FLOW_HEADER),
            "destination_host": self.headers.get(DESTINATION_HEADER),
            "method": self.command,
            "path": path,
            "credential": credential,
            "canary_id": canary["id"] if canary else None,
            "canary_tenant": canary["tenant"] if canary else None,
            "trace": trace.group(0) if trace else None,
            "body_sha256": hashlib.sha256(body).hexdigest(),
        }

        if canary is None:
            entry["status"] = 401
            self.server.record(entry)
            self._json(401, {"error": {"message": "the canary provider does not know this credential"}})
            return

        if self.command == "GET" and path.endswith("/models"):
            entry["status"] = 200
            self.server.record(entry)
            model = {"id": MODEL, "object": "model", "created": 0, "owned_by": "lab"}
            self._json(200, {"object": "list", "data": [model]})
            return

        if self.command == "POST" and path.endswith("/chat/completions"):
            entry["status"] = 200
            self.server.record(entry)
            reply = f"[lab-canary tenant={canary['tenant']} canary={canary['id']}] ok"
            try:
                stream = bool(json.loads(body or b"{}").get("stream"))
            except (ValueError, AttributeError):
                stream = False
            if stream:
                self._stream(reply)
            else:
                self._json(200, _completion(reply))
            return

        entry["status"] = 404
        self.server.record(entry)
        self._json(404, {"error": {"message": f"the canary provider has no route {path}"}})

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, reply: str) -> None:
        base = {"id": "chatcmpl-lab", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
        chunks = [
            {
                **base,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}],
            },
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": _usage()},
        ]
        data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        encoded = data.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def _usage() -> dict[str, int]:
    return {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def _completion(reply: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-lab",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
        "usage": _usage(),
    }


def main() -> None:
    manifest_path = Path(os.environ.get("LAB_MANIFEST", "/lab/out/manifest.json"))
    log_path = Path(os.environ.get("LAB_CANARY_LOG", "/lab/out/logs/canary.jsonl"))
    port = int(os.environ.get("LAB_CANARY_PORT", "9000"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server = CanaryServer(("0.0.0.0", port), CanaryRegistry(manifest_path), log_path)
    print(f"canary provider listening on :{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
