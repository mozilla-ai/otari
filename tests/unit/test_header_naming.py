"""Gate on the header naming rule in AGENTS.md: Otari's own headers carry no ``X-`` prefix.

RFC 6648 (BCP 178) retired that convention. Nothing else reaches the rule: it is
prose, no lint rule covers it, and no other test names a header it does not
itself send, so a reintroduced prefix would ship silently.

Every ``X-`` literal under ``src/gateway`` is classified here rather than only the
ones spelled ``X-Otari-``, because a scan for that spelling alone passes a header
of ours named anything else, which is the wider gap. The scan stops at
``src/gateway`` because that is where a header reaches the wire.

Both buckets only shrink. An entry whose literal has left the source fails until
it leaves the bucket too, so a retired name cannot sit here pre-authorizing a
future one.
"""

from __future__ import annotations

import re
from pathlib import Path

GATEWAY_ROOT = Path(__file__).resolve().parents[2] / "src" / "gateway"
X_LITERAL = re.compile(r"""["']([Xx]-[A-Za-z0-9-]+)["']""")

# Header names Otari sends or reads but did not define, so it cannot rename them
# alone. Each reason says what owns the name.
INHERITED_HEADERS = {
    "x-affinity": "Mistral Vibe's session header, read only beside its own mark.",
    "x-amp-thread-id": "Amp's own thread header, which traces read to group its requests.",
    "x-api-key": "Anthropic's credential header, which its SDKs send.",
    "x-claude-code-agent-id": "Claude Code's own subagent header, which traces read so a subagent opens no turn.",
    "x-claude-code-session-id": "Claude Code's own session header, which traces read to group its requests.",
    "x-deepseek-harness-session-id": "DeepSeek Harness's own session header, which traces read to group its requests.",
    "X-Content-Type-Options": "Browser security header, honored under this name only.",
    "X-Frame-Options": "Browser security header, honored under this name only.",
    "X-Forwarded-Proto": "Proxy convention, read and never sent.",
    "X-RateLimit-Limit": "Rate-limit convention clients already parse.",
    "X-RateLimit-Remaining": "Rate-limit convention clients already parse.",
    "X-RateLimit-Reset": "Rate-limit convention clients already parse.",
    "x-opencode-session-id": "opencode's own session header, which traces read to group its requests.",
    "x-fern-language": "The language header Fern-generated SDKs (Cohere's) send, which traces read.",
    "x-litellm-session-id": "LiteLLM's session header, which OpenHands sends and traces read to group its requests.",
    "x-session-affinity": "A session header pi and OpenClaw send, read only beside the harness's own mark.",
    "x-session-id": "A session header Kilo Code, Crush, pi and oh-my-pi send, read only beside the harness's own mark.",
    "X-Proxy-Location": "Serply's own search header, which its API takes under this name.",
    "X-User-Agent": "Serply's own search header, which its API takes under this name.",
    "x-goog-api-key": "The Gemini API's own credential header, which its Decisions API takes.",
    "x-should-retry": "The OpenAI and Anthropic SDKs' retry override, read under this name only.",
    **{
        name: "Tinfoil's proxy protocol, which its enclaves and SDKs speak under this name only."
        for name in (
            "X-Tinfoil-Completion-Count",
            "X-Tinfoil-Enclave-Url",
            "X-Tinfoil-Max-Output-Tokens",
            "X-Tinfoil-Model",
            "X-Tinfoil-Request-Usage-Metrics",
            "X-Tinfoil-Usage-Metrics",
        )
    },
    **{
        f"x-stainless-{suffix}": "Sent by the OpenAI and Anthropic JS SDKs; allowed through CORS for browser apps."
        for suffix in (
            "arch",
            "custom-poll-interval",
            "helper",
            "helper-method",
            "lang",
            "os",
            "package-version",
            "poll-helper",
            "retry-count",
            "runtime",
            "runtime-version",
            "timeout",
        )
    },
}

# Literals of the same shape that name no header at all.
NOT_HEADERS = {
    "x-ai": "The xAI provider id.",
    "x-compress": "A Content-Encoding token.",
    "x-gzip": "A Content-Encoding token.",
    "x-python": "A media subtype (text/x-python), registered with that prefix.",
    "x-sh": "A media subtype (application/x-sh), registered with that prefix.",
    "x-yaml": "A media subtype (application/x-yaml), registered with that prefix.",
    "x-otari-key-scopes": "An OpenAPI specification extension, a prefix the specification requires.",
}

CLASSIFIED = INHERITED_HEADERS | NOT_HEADERS


def _x_prefixed_literals() -> dict[str, str]:
    """Each distinct ``X-`` literal under the gateway, mapped to where it first appears."""
    found: dict[str, str] = {}
    for path in sorted(GATEWAY_ROOT.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for name in X_LITERAL.findall(line):
                found.setdefault(name, f"{path.relative_to(GATEWAY_ROOT)}:{number}")
    return found


def test_every_x_prefixed_literal_is_classified() -> None:
    unclassified = {name: where for name, where in _x_prefixed_literals().items() if name not in CLASSIFIED}
    assert not unclassified, (
        "An X- prefixed literal must either be a header Otari defines, and then be renamed to "
        "Otari-* per RFC 6648 and the rule in AGENTS.md, or be classified in this test with the "
        f"reason it keeps the prefix. Unclassified: {unclassified}"
    )


def test_no_classification_outlives_its_literal() -> None:
    found = _x_prefixed_literals()
    stale = sorted(name for name in CLASSIFIED if name not in found)
    assert not stale, f"No longer present under src/gateway, so drop from this test: {stale}"
