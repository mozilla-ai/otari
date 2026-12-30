"""The trace id hashes in the workspace and user, so a client-chosen id can never land in another
tenant's or user's trace.
"""

import hashlib
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import assert_never

from gateway.core.config import CONVERSATION_HEADER, SESSION_NAME_HEADER
from gateway.types.traces import ClientLanguage, SessionSource, is_client_version, is_identifier

SESSION_TAG = "session_id"

# Each header name is the harness's own, so it counts from any client; an opencode or goose subagent
# runs in a session of its own.
HARNESS_SESSION_HEADERS: Mapping[str, str] = {
    "x-claude-code-session-id": "claude-code",
    "x-opencode-session-id": "opencode",
    "x-amp-thread-id": "amp",
    "agent-session-id": "goose",
    "x-deepseek-harness-session-id": "deepseek-harness",
}

# Only the Playground's route sets this harness; a client naming itself so is recorded with no
# harness (unreserved_harness).
PLAYGROUND_HARNESS = "otari-playground"

# Session headers that name no harness: LiteLLM's convention, which OpenHands sends; the harness
# then comes from User-Agent.
_SHARED_SESSION_HEADERS = ("x-litellm-session-id",)

# A subagent shares its parent's session id and works inside the parent's turn, so its task is no
# new prompt.
HARNESS_SUBAGENT_HEADERS = frozenset({"x-claude-code-agent-id"})


@dataclass(frozen=True)
class _MarkedHarness:
    harness: str
    markers: tuple[tuple[str, str], ...]
    session_headers: tuple[str, ...]


# These harnesses' session header names are generic, so they count only beside the harness's own
# mark.
_MARKED_HARNESSES = (
    _MarkedHarness("codex", (("originator", "codex"), ("user-agent", "codex")), ("thread-id", "session-id")),
    _MarkedHarness("kilo-code", (("user-agent", "kilo-code/"), ("user-agent", "kilo/")), ("x-session-id",)),
    _MarkedHarness("crush", (("user-agent", "charm-crush/"),), ("x-session-id",)),
    _MarkedHarness("pi", (("user-agent", "pi/"),), ("session-id", "session_id", "x-session-affinity", "x-session-id")),
    _MarkedHarness("roo-code", (("originator", "roo-code"), ("user-agent", "roo-code/")), ("session_id",)),
    _MarkedHarness(
        "mistral-vibe",
        (("user-agent", "mistral-vibe/"), ("user-agent", "mistral-client-python/mistral-vibe/")),
        ("x-affinity",),
    ),
    _MarkedHarness(
        "openclaw", (("originator", "openclaw"), ("user-agent", "openclaw/")), ("session_id", "x-session-affinity")
    ),
    _MarkedHarness("oh-my-pi", (("user-agent", "omp/"),), ("x-session-id",)),
)

_HARNESS_PRODUCTS: Mapping[str, str] = {
    "claude-cli": "claude-code",
    "githubcopilotchat": "github-copilot",
    "hermesagent": "hermes-agent",
    "kimi-code-cli": "kimi-code",
    "qwencode": "qwen-code",
    "google-genai-sdk": "google-genai",
    "mistralai-azure": "mistralai",
    "mistralai-gcp": "mistralai",
    "ollama-python": "ollama",
}

_LANGUAGE_NAMES: Mapping[str, ClientLanguage] = {
    "python": "python",
    "cpython": "python",
    "gl-python": "python",
    "python-httpx": "python",
    "python-requests": "python",
    "python-urllib": "python",
    "python-urllib3": "python",
    "aiohttp": "python",
    "js": "javascript",
    "javascript": "javascript",
    "typescript": "javascript",
    "node": "javascript",
    "gl-node": "javascript",
    "undici": "javascript",
    "node-fetch": "javascript",
    "axios": "javascript",
    "got": "javascript",
    "deno": "javascript",
    "bun": "javascript",
    "go": "go",
    "golang": "go",
    "go-http-client": "go",
    "java": "java",
    "java-http-client": "java",
    "okhttp": "java",
    "apache-httpclient": "java",
    "rust": "rust",
    "ruby": "ruby",
    "faraday": "ruby",
}

_LANGUAGE_HEADERS = ("x-stainless-lang", "x-fern-language")

# Only languages, never HTTP libraries: my-app/okhttp is no SDK, and the word after it is another
# product, not a version.
_STAINLESS_LANGUAGES = frozenset({"python", "js", "node", "typescript", "go", "java", "kotlin", "ruby"})

_SDK_CLIENT_CLASSES: Mapping[str, str] = {
    "azureopenai": "openai",
    "anthropicaws": "anthropic",
    "anthropicbedrock": "anthropic",
    "anthropicbedrockmantle": "anthropic",
    "anthropicfoundry": "anthropic",
    "anthropicgooglecloud": "anthropic",
    "anthropicvertex": "anthropic",
}

# Go's is the HTTP version, aiohttp's leading Python/3.12 is the interpreter's, and a browser's
# Mozilla/5.0 is a compatibility token.
_VERSIONLESS_PRODUCTS = frozenset({"go-http-client", "python", "mozilla"})

# Speakeasy User-Agent: speakeasy-sdk/<language> <sdk version> <generator version> <document
# version> <package>.
_SPEAKEASY_VERSION = 1
_SPEAKEASY_PACKAGE = 4

_MAX_KEY_LENGTH = 512


def _namespace(source: SessionSource) -> str:
    """An exporter's session id is its harness's own, so it hashes like a routed one and both land
    on one trace; a client's chosen key stays apart.
    """
    match source:
        case "harness" | "otlp":
            return "harness"
        case "client" | "none":
            return source
        case _:
            assert_never(source)


@dataclass(frozen=True)
class SessionRef:
    source: SessionSource
    key: str
    display_name: str | None = None

    def trace_id(self, workspace_id: uuid.UUID, user_id: str | None, api_key_id: str | None = None) -> str:
        owner = user_id if user_id is not None else f"key:{api_key_id or ''}"
        material = "\x00".join((str(workspace_id), owner, _namespace(self.source), self.key))
        return "s-" + hashlib.sha256(material.encode()).hexdigest()[:40]

    @property
    def name(self) -> str | None:
        """A harness's or an exporter's key is its own generated id, so it names nothing."""
        if self.source != "client":
            return None
        if self.display_name is not None:
            return self.display_name if is_identifier(self.display_name) else None
        return self.key if is_identifier(self.key) else None


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value[:_MAX_KEY_LENGTH] if value else None


def _marked_harness(headers: Mapping[str, str]) -> _MarkedHarness | None:
    for marked in _MARKED_HARNESSES:
        if any((headers.get(header) or "").strip().lower().startswith(prefix) for header, prefix in marked.markers):
            return marked
    return None


def resolve_session(
    headers: Mapping[str, str], *, session_label: str | None, tags: Mapping[str, str] | None
) -> SessionRef | None:
    """A session the client named on purpose wins over one its harness sends."""
    raw_name = _clean(headers.get(SESSION_NAME_HEADER))
    display_name = raw_name if raw_name is not None and is_identifier(raw_name) else None
    for client_key in (headers.get(CONVERSATION_HEADER), session_label, (tags or {}).get(SESSION_TAG)):
        if (key := _clean(client_key)) is not None:
            return SessionRef(source="client", key=key, display_name=display_name)
    for header in HARNESS_SESSION_HEADERS:
        if (key := _clean(headers.get(header))) is not None:
            return SessionRef(source="harness", key=key)
    marked = _marked_harness(headers)
    for header in (*(marked.session_headers if marked else ()), *_SHARED_SESSION_HEADERS):
        if (key := _clean(headers.get(header))) is not None:
            return SessionRef(source="harness", key=key)
    return None


def is_subagent(headers: Mapping[str, str]) -> bool:
    return any(_clean(headers.get(header)) is not None for header in HARNESS_SUBAGENT_HEADERS)


def unreserved_harness(harness: str | None) -> str | None:
    if harness is not None and harness.lower() == PLAYGROUND_HARNESS:
        return None
    return harness


def harness_of(headers: Mapping[str, str]) -> str | None:
    """A harness's own mark comes first, since one harness can send another's session header (oh-my-
    pi sends Claude Code's).
    """
    if (marked := _marked_harness(headers)) is not None:
        return marked.harness
    for header, harness in HARNESS_SESSION_HEADERS.items():
        if headers.get(header):
            return harness
    return unreserved_harness(_user_agent_product(headers))


def _user_agent_product(headers: Mapping[str, str]) -> str | None:
    tokens = (headers.get("user-agent") or "").split()
    if not tokens:
        return None
    segments = tokens[0].split("/")
    product = segments[0].lower()
    if product == "speakeasy-sdk" and len(tokens) > _SPEAKEASY_PACKAGE:
        product = tokens[_SPEAKEASY_PACKAGE].lower()
    elif _is_stainless(segments):
        # A Stainless SDK names itself by its client class (AsyncOpenAI/Python), so the async twin
        # and cloud variants are one SDK.
        product = product.removeprefix("async")
        product = _SDK_CLIENT_CLASSES.get(product, product)
    product = _HARNESS_PRODUCTS.get(product, product)
    return product if is_identifier(product) and len(product) <= 64 else None


def _is_stainless(segments: list[str]) -> bool:
    return len(segments) > 1 and segments[1].lower() in _STAINLESS_LANGUAGES


def _user_agent_names(headers: Mapping[str, str], harness: str) -> bool:
    if _user_agent_product(headers) == harness:
        return True
    agent = (headers.get("user-agent") or "").strip().lower()
    return any(
        marked.harness == harness and header == "user-agent" and agent.startswith(prefix)
        for marked in _MARKED_HARNESSES
        for header, prefix in marked.markers
    )


def _client_language_of(headers: Mapping[str, str]) -> ClientLanguage | None:
    for header in _LANGUAGE_HEADERS:
        if (language := _LANGUAGE_NAMES.get((headers.get(header) or "").strip().lower())) is not None:
            return language
    for token in (headers.get("user-agent") or "").split():
        for segment in token.strip("();,").split("/"):
            if (language := _LANGUAGE_NAMES.get(segment.lower())) is not None:
                return language
    return None


def _client_version_of(headers: Mapping[str, str]) -> str | None:
    """An SDK's package-version header is not read: on a harness built on the SDK it is the SDK's
    version, not the harness's.
    """
    tokens = (headers.get("user-agent") or "").split()
    if not tokens:
        return None
    segments = tokens[0].split("/")
    product = segments[0].lower()
    if product in _VERSIONLESS_PRODUCTS:
        return None
    if product == "speakeasy-sdk":
        candidates = tokens[_SPEAKEASY_VERSION : _SPEAKEASY_VERSION + 1]
    elif _is_stainless(segments):
        candidates = tokens[1:2]
    else:
        candidates = segments[1:]
    for candidate in candidates:
        version = candidate.strip().removeprefix("v")
        if is_client_version(version):
            return version
    return None


@dataclass(frozen=True)
class RequestClient:
    harness: str | None
    language: ClientLanguage | None
    version: str | None

    @classmethod
    def of(cls, headers: Mapping[str, str]) -> "RequestClient":
        """The version is kept only when the User-Agent is the harness's own, so a proxy's version
        never lands on the harness.
        """
        harness = harness_of(headers)
        version = _client_version_of(headers) if harness and _user_agent_names(headers, harness) else None
        return cls(harness, _client_language_of(headers), version)

    @classmethod
    def playground(cls) -> "RequestClient":
        return cls(PLAYGROUND_HARNESS, None, None)
