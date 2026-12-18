"""Otari Files: files addressed by path over REST, the MCP endpoint and the dashboard."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.routes import file_tree
from gateway.core.config import API_ROOT
from gateway.models.files import FileObject
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME
from gateway.services.files import _service as file_service_module

from .test_playground import _build_world, _identity

FS = f"{API_ROOT}/fs"
MCP = f"{API_ROOT}/mcp/files"

SKILL = "---\nname: pirate-review\ndescription: Review like a pirate.\n---\nEvery finding starts with Arr!\n"


@pytest.fixture
def tmp_file_store(client: TestClient, tmp_path: Path) -> None:
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))


def _key(client: TestClient, master_key_header: dict[str, str], user_id: str, scopes: list[str]) -> dict[str, str]:
    client.post(f"{API_ROOT}/users", json={"user_id": user_id, "alias": user_id}, headers=master_key_header)
    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": f"{user_id}-{'-'.join(scopes)}", "user_id": user_id, "scopes": scopes},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['key']}"}


@pytest.fixture
def owner(client: TestClient, master_key_header: dict[str, str]) -> dict[str, str]:
    return _key(client, master_key_header, "files-owner", ["files:read", "files:write"])


def _rpc(client: TestClient, headers: dict[str, str], method: str, params: dict[str, Any] | None = None) -> Any:
    body: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        body["params"] = params
    response = client.post(MCP, json=body, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _tool_text(client: TestClient, headers: dict[str, str], name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    result = _rpc(client, headers, "tools/call", {"name": name, "arguments": arguments})["result"]
    return result["content"][0]["text"], result["isError"]


def test_write_read_rewrite_and_delete_by_path(client: TestClient, owner: dict[str, str], tmp_file_store: None) -> None:
    first = client.put(f"{FS}/notes/a.md", content=b"v1", headers=owner)
    assert first.status_code == 200
    rewrite = client.put(f"{FS}/notes/a.md", content=b"v2", headers=owner)
    assert rewrite.json()["path"] == "notes/a.md"
    assert rewrite.json()["created_at"] == first.json()["created_at"]
    assert rewrite.json()["updated_at"] >= first.json()["updated_at"]

    assert client.get(f"{FS}/notes/a.md", headers=owner).content == b"v2"
    listing = client.get(FS, params={"prefix": "notes/"}, headers=owner).json()["data"]
    assert [entry["path"] for entry in listing] == ["notes/a.md"]

    assert client.delete(f"{FS}/notes/a.md", headers=owner).json() == {"path": "notes/a.md", "deleted": True}
    assert client.get(f"{FS}/notes/a.md", headers=owner).status_code == 404


def test_another_user_cannot_reach_a_path(
    client: TestClient, master_key_header: dict[str, str], owner: dict[str, str], tmp_file_store: None
) -> None:
    client.put(f"{FS}/memory/MEMORY.md", content=b"secret", headers=owner)
    other = _key(client, master_key_header, "files-other", ["files:read", "files:write"])
    assert client.get(f"{FS}/memory/MEMORY.md", headers=other).status_code == 404
    assert client.get(FS, headers=other).json()["data"] == []


def test_master_key_and_bad_paths_are_refused(
    client: TestClient, master_key_header: dict[str, str], owner: dict[str, str]
) -> None:
    assert client.get(FS, headers=master_key_header).status_code == 400
    assert client.put(f"{FS}/a//b", content=b"x", headers=owner).status_code == 400


def test_a_read_only_key_cannot_write(
    client: TestClient, master_key_header: dict[str, str], tmp_file_store: None
) -> None:
    reader = _key(client, master_key_header, "files-reader", ["files:read"])
    assert client.put(f"{FS}/a.md", content=b"x", headers=reader).status_code == 403
    text, is_error = _tool_text(client, reader, "write_file", {"path": "a.md", "content": "x"})
    assert is_error and "files:write" in text


def test_mcp_serves_skills_and_memory(client: TestClient, owner: dict[str, str], tmp_file_store: None) -> None:
    client.put(f"{FS}/skills/pirate-review/SKILL.md", content=SKILL.encode(), headers=owner)
    client.put(f"{FS}/skills/pirate-review/checklist.md", content=b"- tests", headers=owner)

    init = _rpc(client, owner, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})["result"]
    assert init["serverInfo"]["name"] == "otari-files"
    assert init["protocolVersion"] == "2025-06-18"
    names = {tool["name"] for tool in _rpc(client, owner, "tools/list")["result"]["tools"]}
    assert {"list_skills", "load_skill", "read_file", "write_file"} <= names

    assert _tool_text(client, owner, "list_skills", {}) == ("- pirate-review: Review like a pirate.", False)
    text, _ = _tool_text(client, owner, "load_skill", {"name": "pirate-review"})
    assert "Arr!" in text and "skills/pirate-review/checklist.md" in text

    assert _tool_text(client, owner, "write_file", {"path": "memory/MEMORY.md", "content": "- likes tabs"})[1] is False
    assert _tool_text(client, owner, "read_file", {"path": "memory/MEMORY.md"}) == ("- likes tabs", False)
    assert _tool_text(client, owner, "read_file", {"path": "missing.md"})[1] is True


def _blobs(root: Path) -> list[Path]:
    return [path for path in root.rglob("*") if path.is_file()]


def test_a_rewrite_or_a_delete_gives_the_old_bytes_back(
    client: TestClient, owner: dict[str, str], tmp_path: Path, tmp_file_store: None
) -> None:
    """A retired version leaves the workspace's usage, so its bytes must not wait for the sweep."""
    for version in (b"v1", b"v2", b"v3"):
        assert client.put(f"{FS}/notes/a.md", content=version, headers=owner).status_code == 200
    assert [blob.read_bytes() for blob in _blobs(tmp_path)] == [b"v3"]

    assert client.delete(f"{FS}/notes/a.md", headers=owner).status_code == 200
    assert _blobs(tmp_path) == []


class _ReclaimingStore(LocalDirFileStore):
    """A store whose next write is overtaken by the sweep claiming its reservation, as a slow upload can be."""

    def __init__(self, root: str, sessions: Callable[[], Session]) -> None:
        super().__init__(root)
        self._sessions = sessions
        self.armed = False

    async def put_stream(self, storage_ref: str, chunks: AsyncIterator[bytes]) -> int:
        size = await super().put_stream(storage_ref, chunks)
        if self.armed:
            session = self._sessions()
            try:
                session.execute(
                    update(FileObject).where(FileObject.storage_ref == storage_ref).values(deleted_at=datetime.now(UTC))
                )
                session.commit()
            finally:
                session.close()
        return size


def test_a_rewrite_whose_reservation_was_reclaimed_leaves_the_old_version_served(
    client: TestClient,
    owner: dict[str, str],
    tmp_path: Path,
    db_session_factory: Callable[[], Session],
) -> None:
    store = _ReclaimingStore(str(tmp_path), db_session_factory)
    cast(Any, client.app).state.file_store = store
    assert client.put(f"{FS}/AGENTS.md", content=b"v1", headers=owner).status_code == 200

    store.armed = True
    rewrite = client.put(f"{FS}/AGENTS.md", content=b"v2", headers=owner)

    assert rewrite.status_code == 500
    assert client.get(f"{FS}/AGENTS.md", headers=owner).content == b"v1"
    assert [blob.read_bytes() for blob in _blobs(tmp_path)] == [b"v1"]


def test_a_listing_pages_by_path(client: TestClient, owner: dict[str, str], tmp_file_store: None) -> None:
    for name in ("a", "b", "c"):
        client.put(f"{FS}/notes/{name}.md", content=b"x", headers=owner)

    first = client.get(FS, params={"limit": 2}, headers=owner).json()
    assert [entry["path"] for entry in first["data"]] == ["notes/a.md", "notes/b.md"]
    assert (first["has_more"], first["next_cursor"]) == (True, "notes/b.md")

    rest = client.get(FS, params={"limit": 2, "cursor": first["next_cursor"]}, headers=owner).json()
    assert [entry["path"] for entry in rest["data"]] == ["notes/c.md"]
    assert (rest["has_more"], rest["next_cursor"]) == (False, None)

    text, _ = _tool_text(client, owner, "list_files", {"prefix": "notes/"})
    assert "notes/c.md" in text and "cursor" not in text


def test_skills_list_past_a_listing_s_cap(
    client: TestClient, owner: dict[str, str], tmp_file_store: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Supporting files must not crowd a SKILL.md out of the skill listing."""
    monkeypatch.setattr(file_service_module, "_MAX_TREE", 2)
    for name in ("a.md", "b.md", "c.md"):
        client.put(f"{FS}/skills/aaa/{name}", content=b"x", headers=owner)
    client.put(f"{FS}/skills/zzz/SKILL.md", content=SKILL.encode(), headers=owner)

    assert _tool_text(client, owner, "list_skills", {}) == ("- zzz: Review like a pirate.", False)
    page = client.get(FS, params={"prefix": "skills/"}, headers=owner).json()
    assert page["has_more"] is True


def test_a_skill_is_named_by_its_folder(client: TestClient, owner: dict[str, str], tmp_file_store: None) -> None:
    """load_skill takes what list_skills gives, so a front matter name cannot be a second identity."""
    client.put(f"{FS}/skills/review/SKILL.md", content=SKILL.encode(), headers=owner)

    assert _tool_text(client, owner, "list_skills", {}) == ("- review: Review like a pirate.", False)
    assert "Arr!" in _tool_text(client, owner, "load_skill", {"name": "review"})[0]
    assert _tool_text(client, owner, "load_skill", {"name": "pirate-review"})[1] is True


def test_a_path_too_long_in_bytes_is_refused(client: TestClient, owner: dict[str, str], tmp_file_store: None) -> None:
    """Characters undercount a multibyte path, and the unique index would refuse it only after the upload."""
    path = "/".join(["é" * 200] * 3)
    response = client.put(f"{FS}/{path}", content=b"x", headers=owner)
    assert response.status_code == 400
    assert "bytes" in response.json()["detail"]


def test_mcp_transport_edges(client: TestClient, owner: dict[str, str]) -> None:
    notification = client.post(MCP, json={"jsonrpc": "2.0", "method": "notifications/initialized"}, headers=owner)
    assert notification.status_code == 202
    assert client.get(MCP, headers=owner).status_code == 405
    unknown = _rpc(client, owner, "resources/list")
    assert unknown["error"]["code"] == -32601


# -- Dashboard (session) routes ------------------------------------------------

SESSION_FILES = f"{API_ROOT}/workspace-files"


def _as(client: TestClient, token: str, method: str, path: str, **kwargs: Any) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, token)
    try:
        return client.request(method, f"{SESSION_FILES}{path}", **kwargs)
    finally:
        client.cookies.clear()


@pytest.fixture
def world(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,
) -> Any:
    return _build_world(client, master_key_header, db_session_factory)


def _ws(world: Any, name: str = "alpha_one") -> dict[str, str]:
    return {"workspace_id": str(world.workspaces[name])}


def test_dashboard_uploads_downloads_and_moves(client: TestClient, world: Any) -> None:
    member = world.sessions["member"]
    pdf = b"%PDF-1.4 not really"
    uploaded = _as(
        client,
        member,
        "PUT",
        "/raw",
        params={**_ws(world), "path": "docs/spec.pdf"},
        content=pdf,
        headers={"content-type": "application/pdf"},
    )
    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["mime_type"] == "application/pdf"

    download = _as(client, member, "GET", "/raw", params={**_ws(world), "path": "docs/spec.pdf"})
    assert download.content == pdf
    assert download.headers["content-disposition"].startswith('attachment; filename="spec.pdf"')
    assert download.headers["x-content-type-options"] == "nosniff"

    text = _as(client, member, "GET", "/content", params={**_ws(world), "path": "docs/spec.pdf"}).json()
    assert text["text"] is None

    moved = _as(client, member, "POST", "/move", params=_ws(world), json={"path": "docs/spec.pdf", "to": "spec.pdf"})
    assert moved.status_code == 200, moved.text
    assert moved.json()["created_at"] == uploaded.json()["created_at"]
    paths = [entry["path"] for entry in _as(client, member, "GET", "", params=_ws(world)).json()["data"]]
    assert paths == ["spec.pdf"]


def test_dashboard_listing_pages_and_an_editor_save_is_bounded(
    client: TestClient, world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = world.sessions["member"]
    for name in ("a", "b"):
        _as(client, member, "PUT", "/content", params={**_ws(world), "path": f"{name}.md"}, json={"content": "x"})

    first = _as(client, member, "GET", "", params={**_ws(world), "limit": 1}).json()
    assert ([e["path"] for e in first["data"]], first["has_more"], first["next_cursor"]) == (["a.md"], True, "a.md")
    rest = _as(client, member, "GET", "", params={**_ws(world), "limit": 1, "cursor": "a.md"}).json()
    assert ([e["path"] for e in rest["data"]], rest["has_more"]) == (["b.md"], False)

    monkeypatch.setattr(file_tree, "_MAX_TEXT_WRITE_BYTES", 64)
    too_big = _as(client, member, "PUT", "/content", params={**_ws(world), "path": "c.md"}, json={"content": "x" * 100})
    assert too_big.status_code == 413
    malformed = _as(client, member, "PUT", "/content", params={**_ws(world), "path": "c.md"}, json={"text": "x"})
    assert malformed.status_code == 422


def test_dashboard_move_replaces_what_is_at_the_destination(client: TestClient, world: Any) -> None:
    member = world.sessions["member"]
    for path, body in (("a.md", "from a"), ("notes/a.md", "old")):
        assert _as(
            client, member, "PUT", "/content", params={**_ws(world), "path": path}, json={"content": body}
        ).is_success
    assert _as(client, member, "POST", "/move", params=_ws(world), json={"path": "a.md", "to": "notes/a.md"}).is_success

    paths = [entry["path"] for entry in _as(client, member, "GET", "", params=_ws(world)).json()["data"]]
    assert paths == ["notes/a.md"]
    read = _as(client, member, "GET", "/content", params={**_ws(world), "path": "notes/a.md"}).json()
    assert read["text"] == "from a"


def test_dashboard_move_of_a_missing_file_or_to_a_bad_path_is_refused(client: TestClient, world: Any) -> None:
    member = world.sessions["member"]
    missing = _as(client, member, "POST", "/move", params=_ws(world), json={"path": "nope.md", "to": "x.md"})
    assert missing.status_code == 404
    _as(client, member, "PUT", "/content", params={**_ws(world), "path": "a.md"}, json={"content": "x"})
    climbing = _as(client, member, "POST", "/move", params=_ws(world), json={"path": "a.md", "to": "../a.md"})
    assert climbing.status_code == 400


def test_dashboard_files_are_the_person_s_own(client: TestClient, world: Any) -> None:
    _as(
        client,
        world.sessions["member"],
        "PUT",
        "/content",
        params={**_ws(world), "path": "AGENTS.md"},
        json={"content": "x"},
    )

    colleague = world.sessions["colleague"]
    assert _as(client, colleague, "GET", "", params=_ws(world)).json()["data"] == []
    assert _as(client, colleague, "GET", "/raw", params={**_ws(world), "path": "AGENTS.md"}).status_code == 404
    moved = _as(client, colleague, "POST", "/move", params=_ws(world), json={"path": "AGENTS.md", "to": "b.md"})
    assert moved.status_code == 404

    outsider = _as(client, world.sessions["outsider"], "GET", "", params=_ws(world))
    assert outsider.status_code in (403, 404)


def test_a_viewer_reads_but_cannot_write(client: TestClient, world: Any) -> None:
    viewer = world.sessions["viewer"]
    assert _as(client, viewer, "GET", "", params=_ws(world)).status_code == 200
    write = _as(client, viewer, "PUT", "/content", params={**_ws(world), "path": "a.md"}, json={"content": "x"})
    assert write.status_code == 403


def test_dashboard_deletes_a_folder_and_everything_in_it(client: TestClient, world: Any) -> None:
    member = world.sessions["member"]
    for path in ("notes/a.md", "notes/deep/b.md", "notes-other.md", "notesx/c.md"):
        _as(client, member, "PUT", "/content", params={**_ws(world), "path": path}, json={"content": "x"})

    gone = _as(client, member, "DELETE", "/folder", params={**_ws(world), "path": "notes"})
    assert gone.json() == {"path": "notes", "files": 2}
    paths = [entry["path"] for entry in _as(client, member, "GET", "", params=_ws(world)).json()["data"]]
    assert paths == ["notes-other.md", "notesx/c.md"]

    assert _as(client, member, "DELETE", "/folder", params={**_ws(world), "path": "notes"}).status_code == 404
    colleague = _as(client, world.sessions["colleague"], "DELETE", "/folder", params={**_ws(world), "path": "notesx"})
    assert colleague.status_code == 404


# -- The workspace's shared tree -----------------------------------------------

SHARED_SKILL = "---\nname: house-style\ndescription: How this team writes code.\n---\nTabs, always.\n"


@pytest.fixture
def team_admin(world: Any, db_session_factory: Callable[[], Session]) -> str:
    """A member of alpha's organization who is an admin of alpha one."""
    session = db_session_factory()
    try:
        _, token = _identity(
            session,
            email="admin@alpha.test",
            organization_id=world.alpha,
            workspace_ids=(world.workspaces["alpha_one"],),
            workspace_role="admin",
        )
    finally:
        session.close()
    return token


def _shared(world: Any, name: str = "alpha_one", **params: str) -> dict[str, str]:
    return {**_ws(world, name), "shared": "true", **params}


def _put_shared(client: TestClient, token: str, world: Any, path: str, content: str) -> Any:
    return _as(client, token, "PUT", "/content", params=_shared(world, path=path), json={"content": content})


def test_a_workspace_admin_shares_files_every_member_reads(client: TestClient, world: Any, team_admin: str) -> None:
    assert _put_shared(client, team_admin, world, "AGENTS.md", "team rules").is_success
    assert _as(client, team_admin, "GET", "", params=_shared(world)).json()["writable"] is True

    member = world.sessions["member"]
    listing = _as(client, member, "GET", "", params=_shared(world)).json()
    assert [entry["path"] for entry in listing["data"]] == ["AGENTS.md"]
    assert listing["writable"] is False
    text = _as(client, member, "GET", "/content", params=_shared(world, path="AGENTS.md")).json()
    assert text["text"] == "team rules"
    assert _as(client, member, "GET", "/raw", params=_shared(world, path="AGENTS.md")).content == b"team rules"

    # The shared tree is apart from each person's own, even at the same path.
    assert _as(client, member, "GET", "", params=_ws(world)).json()["data"] == []
    assert _as(client, member, "GET", "", params=_ws(world)).json()["writable"] is True
    _as(client, member, "PUT", "/content", params={**_ws(world), "path": "AGENTS.md"}, json={"content": "mine"})
    shared_text = _as(client, member, "GET", "/content", params=_shared(world, path="AGENTS.md")).json()["text"]
    assert shared_text == "team rules"

    # Another workspace has a shared tree of its own.
    assert _as(client, team_admin, "GET", "", params=_shared(world, "alpha_two")).status_code in (403, 404)
    outsider = _as(client, world.sessions["outsider"], "GET", "", params=_shared(world))
    assert outsider.status_code in (403, 404)


def test_only_an_owner_or_admin_changes_shared_files(client: TestClient, world: Any, team_admin: str) -> None:
    _put_shared(client, team_admin, world, "notes/a.md", "x")
    for person in ("member", "viewer"):
        token = world.sessions[person]
        assert _put_shared(client, token, world, "b.md", "x").status_code == 403
        move = _as(client, token, "POST", "/move", params=_shared(world), json={"path": "notes/a.md", "to": "a.md"})
        assert move.status_code == 403
        assert _as(client, token, "DELETE", "/content", params=_shared(world, path="notes/a.md")).status_code == 403
        assert _as(client, token, "DELETE", "/folder", params=_shared(world, path="notes")).status_code == 403

    moved = _as(client, team_admin, "POST", "/move", params=_shared(world), json={"path": "notes/a.md", "to": "a.md"})
    assert moved.is_success
    assert _as(client, team_admin, "DELETE", "/content", params=_shared(world, path="a.md")).is_success
    assert _as(client, team_admin, "GET", "", params=_shared(world)).json()["data"] == []


def test_keys_in_the_workspace_read_its_shared_files(client: TestClient, world: Any, team_admin: str) -> None:
    _put_shared(client, team_admin, world, "skills/house-style/SKILL.md", SHARED_SKILL)
    _put_shared(client, team_admin, world, "skills/house-style/examples.md", "- tabs")
    client.cookies.set(SESSION_COOKIE_NAME, world.sessions["member"])
    try:
        response = client.post(
            f"{API_ROOT}/organizations/me/keys",
            json={
                "key_name": "team-key",
                "workspace_id": str(world.workspaces["alpha_one"]),
                "scopes": ["files:read", "files:write"],
            },
        )
    finally:
        client.cookies.clear()
    assert response.status_code in (200, 201), response.text
    key = {"Authorization": f"Bearer {response.json()['key']}"}

    listing = client.get(FS, params={"shared": "true"}, headers=key).json()
    assert sorted(entry["path"] for entry in listing["data"]) == [
        "skills/house-style/SKILL.md",
        "skills/house-style/examples.md",
    ]
    assert listing["writable"] is False
    assert client.get(FS, headers=key).json() == {
        "data": [],
        "writable": True,
        "has_more": False,
        "next_cursor": None,
    }
    shared_read = client.get(f"{FS}/skills/house-style/examples.md", params={"shared": "true"}, headers=key)
    assert shared_read.content == b"- tabs"
    assert client.get(f"{FS}/skills/house-style/examples.md", headers=key).status_code == 404

    listed = _tool_text(client, key, "list_skills", {})
    assert listed == ("- house-style (workspace): How this team writes code.", False)
    text, _ = _tool_text(client, key, "load_skill", {"name": "house-style"})
    assert "Tabs, always." in text and "workspace set to true" in text
    assert _tool_text(client, key, "read_file", {"path": "skills/house-style/examples.md", "workspace": True}) == (
        "- tabs",
        False,
    )
    assert _tool_text(client, key, "read_file", {"path": "skills/house-style/examples.md"})[1] is True

    # A skill of the same name in the key holder's own tree wins.
    own = SHARED_SKILL.replace("How this team writes code.", "Mine.").replace("Tabs", "Spaces")
    client.put(f"{FS}/skills/house-style/SKILL.md", content=own.encode(), headers=key)
    assert _tool_text(client, key, "list_skills", {}) == ("- house-style: Mine.", False)
    assert "Spaces, always." in _tool_text(client, key, "load_skill", {"name": "house-style"})[0]

    # Writing through a key lands in the holder's own tree, never the shared one.
    _tool_text(client, key, "write_file", {"path": "AGENTS.md", "content": "mine"})
    assert client.get(f"{FS}/AGENTS.md", params={"shared": "true"}, headers=key).status_code == 404
