"""A fake OpenRouter for the import tests, served over ``httpx.MockTransport`` from ``fixtures/openrouter/``.

The bearer picks the account: a regular key, a dedicated regular key, an
organization-scoped management key or a workspace-scoped one. Anything else is
a 401. A test queues a response on a path to make that read fail.
"""

import hashlib
import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

FIXTURES = Path(__file__).parent / "fixtures" / "openrouter"
BASE_URL = "https://openrouter.ai/api/v1"

REGULAR_TOKEN = "sk-or-v1-regular-test-a1b2"
DEDICATED_TOKEN = "sk-or-v1-dedicated-test-9c4d"
MANAGEMENT_TOKEN = "sk-or-v1-mgmt-test-77aa"
WORKSPACE_MANAGEMENT_TOKEN = "sk-or-v1-wsmgmt-test-55bb"
TOKENS = (REGULAR_TOKEN, DEDICATED_TOKEN, MANAGEMENT_TOKEN, WORKSPACE_MANAGEMENT_TOKEN)

WS_DEFAULT = "0df9e665-d932-5740-b2c7-b52af166bc11"
WS_RESEARCH = "6a1c3b2e-4f5d-4e6a-9b7c-8d9e0f1a2b3c"


def fixture(name: str) -> Any:
    """One fixture file's JSON."""
    return json.loads((FIXTURES / name).read_text())


def _default_keys(offset: int) -> dict[str, Any]:
    """A page of the default workspace's 103 keys: its named ones, then interchangeable ones with no limit."""
    named = fixture("keys_default_page1.json")["data"]
    bulk = [
        {"hash": hashlib.sha256(f"bulk-{n}".encode()).hexdigest(), "name": f"bulk-{n:03d}", "workspace_id": WS_DEFAULT}
        for n in range(103 - len(named))
    ]
    return {"data": [*named, *bulk][offset : offset + 100]}


def _json(status: int, body: Any) -> httpx.Response:
    return httpx.Response(status, json=body)


def _error(status: int, message: str) -> httpx.Response:
    return _json(status, {"error": {"code": status, "message": message}})


@dataclass
class FakeOpenRouter:
    """The fake account. ``queued`` holds responses served, in order, before the fixtures for a path."""

    requests: list[httpx.Request] = field(default_factory=list)
    queued: dict[str, deque[httpx.Response]] = field(default_factory=lambda: defaultdict(deque))

    def queue(self, path: str, *responses: httpx.Response) -> None:
        self.queued[path].extend(responses)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def paths(self) -> list[str]:
        """Each request's path below the API base, with its query, in order."""
        return [
            request.url.path.removeprefix("/api/v1") + (f"?{request.url.query.decode()}" if request.url.query else "")
            for request in self.requests
        ]

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path.removeprefix("/api/v1")
        if self.queued[path]:
            return self.queued[path].popleft()
        auth = request.headers.get("Authorization", "")
        token = auth.removeprefix("Bearer ") if auth.startswith("Bearer ") else None
        if token not in TOKENS:
            return _error(401, "No auth credentials found")
        query = request.url.params
        if path == "/key":
            return _json(
                200,
                fixture(
                    {
                        REGULAR_TOKEN: "key_regular.json",
                        DEDICATED_TOKEN: "key_dedicated.json",
                        MANAGEMENT_TOKEN: "key_management_org.json",
                        WORKSPACE_MANAGEMENT_TOKEN: "key_management_workspace.json",
                    }[token]
                ),
            )
        if token not in {MANAGEMENT_TOKEN, WORKSPACE_MANAGEMENT_TOKEN}:
            return _error(403, "Only management keys can perform this operation")
        scoped = token == WORKSPACE_MANAGEMENT_TOKEN
        if path in {"/workspaces", "/credits"}:
            if scoped:
                return _error(403, "Workspace-scoped keys cannot do this")
            return _json(200, fixture("workspaces.json" if path == "/workspaces" else "credits.json"))
        workspace = query.get("workspace_id") or WS_DEFAULT
        if scoped and workspace != WS_DEFAULT:
            return _error(403, "This key cannot read another workspace")
        offset = int(query.get("offset") or 0)
        if path == "/keys":
            if workspace == WS_RESEARCH:
                return _json(200, fixture("keys_research.json") if offset == 0 else {"data": []})
            return _json(200, _default_keys(offset))
        if path == "/byok":
            body = fixture("byok_research.json" if workspace == WS_RESEARCH else "byok_default.json")
            return _json(200, body if offset == 0 else {"data": [], "total_count": body["total_count"]})
        return _error(404, "Not found")
