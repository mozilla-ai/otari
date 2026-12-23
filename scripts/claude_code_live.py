#!/usr/bin/env python3
"""Run real Claude Code sessions through Otari on models other than Claude.

Claude Code sends request shapes a one-line completion never does: cache marks
on tool results and on the last assistant turn, a non-streamed auto-mode
classifier call that carries ``stop_sequences``, and content block types newer
than any provider's own Messages support. A provider that refuses one of them
fails a user's session, while every hand-written request in the test suite
still passes (Amazon Ergo on Bedrock refused both cache marks and stop
sequences for days before anyone reported it).

So this runs the client itself. For every model and every Claude Code binary
given, it starts ``claude -p`` in a scratch git repository on a task that needs
a tool loop, with every model alias pointed at the model under test, and sends
its traffic through a recording proxy in front of the gateway. A session fails
when any request it made was refused, with an HTTP error or an ``error`` event
inside a stream, when the session reports an error, or when the task is not
done.

By default it boots the checkout as the OSS edition (see
``oss_edition_smoke.py``) with every provider in ``MODELS`` whose key is set,
and names the ones it skipped. ``--base-url`` runs against a gateway that is
already running instead, such as a deployment, with ``--model`` naming what to
run.

Usage:
    uv run --frozen --no-dev python scripts/claude_code_live.py
    uv run --frozen --no-dev python scripts/claude_code_live.py --model deepseek:deepseek-chat
    uv run --frozen --no-dev python scripts/claude_code_live.py --claude ./old/claude --claude claude
    uv run --frozen --no-dev python scripts/claude_code_live.py \\
        --base-url https://otari.example --api-key-env OTARI_API_KEY --model amazon/ergo-1.0
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from oss_edition_smoke import (
    API_ROOT,
    KEY_HEADER,
    MASTER_KEY,
    SmokeFailure,
    _expect,
    _free_port,
    _request,
    _tail,
    gateway,
    log,
    oss_edition_env,
    write_config,
)

# The models each provider is run on, by the environment variable holding its key.
# A session's cost is mostly Claude Code's first prompt, so each provider runs its
# cheapest model: that catches how the provider adapts a request. A model is added
# only for a refusal of its own, as Ergo refused stop sequences on Bedrock.
MODELS: dict[str, tuple[str, tuple[str, ...]]] = {
    "bedrock": ("AWS_BEARER_TOKEN_BEDROCK", ("global.amazon.ergo-1.0",)),
    "deepinfra": ("DEEPINFRA_API_KEY", ("deepseek-ai/DeepSeek-V4.1-Flash-1017",)),
    "deepseek": ("DEEPSEEK_API_KEY", ("deepseek-chat",)),
    "mistral": ("MISTRAL_API_KEY", ("deepseek-v4-1-flash-1017",)),
    "together": ("TOGETHER_API_KEY", ("deepseek-ai/DeepSeek-V4.1-Flash-1017",)),
}

# Read and Edit are allowed outright, so auto mode asks its classifier only about
# the Bash call. A Claude Code that runs the classifier itself sends it through the
# gateway, with stop sequences; a newer one refuses the call instead, which still
# leaves the edit to check.
TASK = (
    "calc.py has a bug in add. Read it, fix it with the Edit tool, "
    "then run: python3 -c 'import calc; print(calc.add(2, 3))'"
)
BROKEN = "def add(a, b):\n    return a - b\n"
ALLOWED_TOOLS = "Read,Edit"
SESSION_TIMEOUT_SECONDS = 600
PROXY_TIMEOUT_SECONDS = 600
PARALLEL_SESSIONS = 4
# Headers that describe a hop rather than the request. Dropping accept-encoding
# also keeps the answer uncompressed, so a stream's events can be read.
_HOP_HEADERS = frozenset({"host", "content-length", "connection", "accept-encoding", "transfer-encoding"})


# --------------------------------------------------------------------------- #
# The recording proxy
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Exchange:
    """One request Claude Code sent, and whether the gateway refused it."""

    path: str
    status: int
    stream: bool
    stop_sequences: bool
    tool_results: bool
    problem: str | None


def refusal(status: int, body: bytes) -> str | None:
    """Why an answer is a refusal, or None: an HTTP error, or an ``error`` event or body behind a 200."""
    text = body.decode("utf-8", errors="replace")
    if status >= 400:
        return f"HTTP {status}: {text[:500]}"
    payloads = [line[len("data:") :].strip() for line in text.splitlines() if line.startswith("data:")] or [text]
    for payload in payloads:
        try:
            event = json.loads(payload)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "error":
            return f"error event: {json.dumps(event.get('error'))[:500]}"
    return None


def describe(path: str, status: int, request_body: bytes, answer: bytes) -> Exchange:
    try:
        sent = json.loads(request_body) if request_body else {}
    except ValueError:
        sent = {}
    if not isinstance(sent, dict):
        sent = {}
    blocks = [
        block
        for message in sent.get("messages") or []
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict)
    ]
    return Exchange(
        path=path,
        status=status,
        stream=bool(sent.get("stream")),
        stop_sequences=bool(sent.get("stop_sequences")),
        tool_results=any(block.get("type") == "tool_result" for block in blocks),
        problem=refusal(status, answer),
    )


class RecordingProxy(ThreadingHTTPServer):
    """Forwards every request to ``upstream`` unchanged, and records what came back."""

    daemon_threads = True

    def __init__(self, upstream: str) -> None:
        super().__init__(("127.0.0.1", 0), _ProxyHandler)
        self.upstream = upstream.rstrip("/")
        self.exchanges: list[Exchange] = []
        self._lock = threading.Lock()

    @property
    def root(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host!s}:{port}"

    def record(self, exchange: Exchange) -> None:
        with self._lock:
            self.exchanges.append(exchange)


class _ProxyHandler(BaseHTTPRequestHandler):
    server: RecordingProxy

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _forward(self) -> None:
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        upstream = urllib.request.Request(self.server.upstream + self.path, data=body or None, method=self.command)
        for name, value in self.headers.items():
            if name.lower() not in _HOP_HEADERS:
                upstream.add_header(name, value)
        try:
            with urllib.request.urlopen(upstream, timeout=PROXY_TIMEOUT_SECONDS) as response:
                status, headers, answer = response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            status, headers, answer = error.code, error.headers, error.read()
        self.server.record(describe(self.path, status, body, answer))
        self.send_response(status)
        for name, value in headers.items():
            if name.lower() not in _HOP_HEADERS:
                self.send_header(name, value)
        self.send_header("content-length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    do_GET = do_POST = do_HEAD = _forward


@contextmanager
def recording_proxy(upstream: str) -> Iterator[RecordingProxy]:
    proxy = RecordingProxy(upstream)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    try:
        yield proxy
    finally:
        proxy.shutdown()
        proxy.server_close()


# --------------------------------------------------------------------------- #
# One Claude Code session
# --------------------------------------------------------------------------- #


@dataclass
class Session:
    """One Claude Code binary on one model, and what it did."""

    claude: str
    version: str
    model: str
    exchanges: list[Exchange] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"Claude Code {self.version} on {self.model}"


def claude_env(home: Path, base_url: str, api_key: str, model: str) -> dict[str, str]:
    """The environment ``claude`` runs in: only what it needs, so no provider key reaches it.

    Every alias Claude Code resolves points at the model under test, so its side
    calls (titles, the classifier) exercise the same model as the main loop.
    """
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "CLAUDE_CONFIG_DIR": str(home / ".claude")}
    env.update(
        ANTHROPIC_BASE_URL=base_url,
        ANTHROPIC_API_KEY=api_key,
        ANTHROPIC_MODEL=model,
        ANTHROPIC_SMALL_FAST_MODEL=model,
        ANTHROPIC_DEFAULT_HAIKU_MODEL=model,
        ANTHROPIC_DEFAULT_SONNET_MODEL=model,
        ANTHROPIC_DEFAULT_OPUS_MODEL=model,
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
    )
    return env


def _workspace(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(BROKEN, encoding="utf-8")
    identity = ["-c", "user.name=claude-code-live", "-c", "user.email=claude-code-live@example.invalid"]
    for command in (["init", "-q"], ["add", "."], [*identity, "commit", "-qm", "init"]):
        subprocess.run(["git", *command], cwd=repo, check=True, capture_output=True)
    return repo


def run_session(session: Session, gateway_root: str, api_key: str) -> Session:
    with tempfile.TemporaryDirectory(prefix="claude-code-live-") as scratch, recording_proxy(gateway_root) as proxy:
        root = Path(scratch)
        repo = _workspace(root)
        home = root / "home"
        home.mkdir()
        command = [
            session.claude,
            "-p",
            "--bare",
            "--permission-mode",
            "auto",
            "--allowedTools",
            ALLOWED_TOOLS,
            "--model",
            session.model,
            "--output-format",
            "json",
            TASK,
        ]
        env = claude_env(home, f"{proxy.root}{API_ROOT.removesuffix('/v1')}", api_key, session.model)
        try:
            finished = subprocess.run(
                command, cwd=repo, env=env, capture_output=True, text=True, timeout=SESSION_TIMEOUT_SECONDS, check=False
            )
        except subprocess.TimeoutExpired:
            session.failures.append(f"did not finish within {SESSION_TIMEOUT_SECONDS}s")
            finished = None
        fixed = "a + b" in (repo / "calc.py").read_text(encoding="utf-8")
        session.exchanges = list(proxy.exchanges)

    for exchange in session.exchanges:
        if exchange.problem:
            kind = "classifier call" if exchange.stop_sequences else ("stream" if exchange.stream else "request")
            session.failures.append(f"{kind} to {exchange.path} refused: {exchange.problem}")
    if finished is not None:
        try:
            result = json.loads(finished.stdout)
        except ValueError:
            result = None
        if not isinstance(result, dict):
            session.failures.append(f"exited {finished.returncode} with no result: {finished.stderr[-800:]}")
        elif result.get("is_error"):
            session.failures.append(f"reported an error: {str(result.get('result'))[:800]}")
    if not fixed:
        session.failures.append("did not fix calc.py")
    if not any(exchange.tool_results for exchange in session.exchanges):
        session.failures.append("never sent a tool result, so no tool loop ran")
    return session


def claude_version(claude: str) -> str:
    finished = subprocess.run([claude, "--version"], capture_output=True, text=True, timeout=60, check=False)
    if finished.returncode != 0:
        raise SmokeFailure(f"{claude} --version exited {finished.returncode}: {finished.stderr.strip()}")
    return finished.stdout.split()[0] if finished.stdout.strip() else "unknown"


# --------------------------------------------------------------------------- #
# The gateway
# --------------------------------------------------------------------------- #


def configured_models(environ: dict[str, str]) -> tuple[dict[str, Any], list[str]]:
    """The ``providers`` block for every provider whose key is set, and the models to run on them."""
    providers: dict[str, Any] = {}
    models: list[str] = []
    for provider, (key_env, provider_models) in MODELS.items():
        if not environ.get(key_env):
            log(f"{key_env} is not set; {provider} is skipped.")
            continue
        providers[provider] = {"api_key": f"${{{key_env}}}"}
        models.extend(f"{provider}:{model}" for model in provider_models)
    return providers, models


def create_key(base_url: str) -> str:
    """Create a key as docs/claude-code.md sets one up: Claude Code fills ``metadata.user_id`` with its own value."""
    admin = {KEY_HEADER: MASTER_KEY}
    payload = {"key_name": "claude-code", "reject_user_mismatch": False}
    status, body = _request("POST", f"{base_url}{API_ROOT}/keys", headers=admin, payload=payload)
    _expect(status, 200, f"POST {API_ROOT}/keys", body)
    return str(body["key"])


@contextmanager
def local_gateway(workdir: Path, providers: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Boot the checkout as the OSS edition serving ``providers``, and yield its root and an API key."""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    config_path = workdir / "claude-code-live.yml"
    write_config(
        config_path,
        {
            "database_url": f"sqlite:///{workdir / 'claude-code-live.db'}",
            "master_key": MASTER_KEY,
            "host": "127.0.0.1",
            "port": port,
            # The point is whether a provider accepts the request, not what it costs.
            "require_pricing": False,
            # Served from the file: a copy onto a hosted provider starts with every model switched off.
            "import_configured_providers": False,
            "providers": providers,
        },
    )
    secret_key = base64.urlsafe_b64encode(os.urandom(32)).decode()
    env = oss_edition_env(dict(os.environ), secret_key, secrets.token_urlsafe(32))
    log_path = workdir / "gateway.log"
    try:
        with gateway(config_path, env, base_url, log_path):
            yield base_url, create_key(base_url)
    except Exception:
        log(_tail(log_path))
        raise


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--claude",
        action="append",
        help="A Claude Code binary to run; repeat for several versions (default: claude on PATH).",
    )
    parser.add_argument(
        "--model",
        action="append",
        help="A model to run, as the gateway names it; repeat for several (default: every MODELS entry with a key).",
    )
    parser.add_argument("--base-url", help="Run against this running gateway instead of booting the checkout.")
    parser.add_argument(
        "--api-key-env", default="OTARI_API_KEY", help="With --base-url, the variable holding its API key."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    claudes = args.claude or ["claude"]
    for claude in claudes:
        if shutil.which(claude) is None:
            log(f"{claude} is not an executable Claude Code. Install it with npm install -g @anthropic-ai/claude-code")
            return 1
    versions = {claude: claude_version(claude) for claude in claudes}

    with tempfile.TemporaryDirectory(prefix="claude-code-live-gateway-") as workdir_name:
        if args.base_url:
            api_key = os.environ.get(args.api_key_env)
            if not api_key:
                log(f"--base-url needs an API key in {args.api_key_env}")
                return 1
            if not args.model:
                log("--base-url needs at least one --model")
                return 1
            target: Any = _existing(args.base_url, api_key)
            models = args.model
        else:
            providers, models = configured_models(dict(os.environ))
            models = args.model or models
            if not models:
                log("No provider key is set, so there is nothing to run.")
                return 1
            target = local_gateway(Path(workdir_name), providers)

        with target as (base_url, api_key):
            sessions = [Session(claude, versions[claude], model) for model in models for claude in claudes]
            log(f"Running {len(sessions)} Claude Code sessions against {len(models)} models")
            with ThreadPoolExecutor(PARALLEL_SESSIONS) as pool:
                done = list(pool.map(lambda session: run_session(session, base_url, api_key), sessions))

    return report(done)


@contextmanager
def _existing(base_url: str, api_key: str) -> Iterator[tuple[str, str]]:
    yield base_url.rstrip("/"), api_key


def report(sessions: list[Session]) -> int:
    for session in sessions:
        classifier = sum(exchange.stop_sequences for exchange in session.exchanges)
        outcome = "FAILED" if session.failures else "passed"
        log(
            f"{outcome}: {session.label}, {len(session.exchanges)} requests"
            + (f", {classifier} classifier calls with stop sequences" if classifier else "")
        )
        for failure in session.failures:
            log(f"    {failure}")
    if not any(exchange.stop_sequences for session in sessions for exchange in session.exchanges):
        log("No session sent stop sequences: no Claude Code given runs its auto-mode classifier itself.")
    failed = sum(bool(session.failures) for session in sessions)
    log(f"\n{len(sessions) - failed} of {len(sessions)} Claude Code sessions passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
