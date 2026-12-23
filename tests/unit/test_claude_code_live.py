"""Unit tests for the live Claude Code check (scripts/claude_code_live.py).

The check's own proof is a live run. What is pinned here is what decides a
pass: a refusal the proxy failed to recognize, most easily an ``error`` event
inside a streamed 200, would leave every session green.
"""

import importlib.util
import json
import sys
import threading
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load() -> ModuleType:
    # The script imports its gateway helpers from the smoke script beside it.
    sys.path.insert(0, str(_SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("claude_code_live", _SCRIPTS / "claude_code_live.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(_SCRIPTS))
    return module


live = _load()


def _sse(*events: dict[str, object]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


@contextmanager
def _upstream(answer: bytes) -> Iterator[str]:
    """A server that answers every POST with ``answer`` as a 200 event stream."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length") or 0))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host!s}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_an_http_error_is_a_refusal() -> None:
    assert live.refusal(400, b'{"error": "no"}') == 'HTTP 400: {"error": "no"}'


def test_an_error_event_inside_a_streamed_200_is_a_refusal() -> None:
    body = _sse(
        {"type": "message_start", "message": {}},
        {"type": "error", "error": {"type": "api_error", "message": "stopSequences refused"}},
    )

    refusal = live.refusal(200, body)

    assert refusal is not None
    assert "stopSequences refused" in refusal


def test_an_answer_is_not_a_refusal() -> None:
    assert live.refusal(200, _sse({"type": "message_start", "message": {}}, {"type": "message_stop"})) is None
    assert live.refusal(200, json.dumps({"type": "message", "content": []}).encode()) is None


def test_describe_marks_the_classifier_call_and_tool_results() -> None:
    sent = {
        "stop_sequences": ["</block>"],
        "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "5"}]}],
    }

    exchange = live.describe("/api/v1/messages", 200, json.dumps(sent).encode(), b"{}")

    assert exchange.stop_sequences
    assert exchange.tool_results
    assert not exchange.stream
    assert exchange.problem is None


def test_only_providers_with_a_key_are_configured() -> None:
    providers, models = live.configured_models({"DEEPSEEK_API_KEY": "sk-test"})

    assert providers == {"deepseek": {"api_key": "${DEEPSEEK_API_KEY}"}}
    assert models == ["deepseek:deepseek-chat"]


def test_the_proxy_passes_a_refused_stream_through_and_records_it() -> None:
    answer = _sse({"type": "error", "error": {"type": "api_error", "message": "refused"}})
    sent = json.dumps({"stream": True}).encode()

    with _upstream(answer) as upstream, live.recording_proxy(upstream) as proxy:
        request = urllib.request.Request(f"{proxy.root}/api/v1/messages", data=sent, method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.read() == answer

    [exchange] = proxy.exchanges
    assert exchange.stream
    assert exchange.problem is not None
    assert "refused" in exchange.problem
