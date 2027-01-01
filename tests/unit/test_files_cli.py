"""`otari files`: paging the tree, and syncing skills into a harness folder one whole skill at a time."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click
import pytest
from click.testing import CliRunner

from otari_agent import files_cli
from otari_agent.files_cli import files_group


class _FakeClient:
    """The Otari Files API as the CLI uses it, answering from two in-memory trees."""

    own: dict[str, bytes] = {}
    shared: dict[str, bytes] = {}
    # Paths whose read fails, as a network or server error would.
    broken: set[str] = set()

    def __init__(self, url: str, api_key: str | None) -> None:
        pass

    def tree(self, prefix: str = "", *, shared: bool = False) -> list[dict[str, Any]]:
        tree = self.shared if shared else self.own
        return [{"path": path, "bytes": len(data)} for path, data in sorted(tree.items()) if path.startswith(prefix)]

    def read(self, path: str, *, shared: bool = False) -> bytes:
        if path in self.broken:
            raise click.ClickException(f"500: could not read {path}")
        return (self.shared if shared else self.own)[path]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> type[_FakeClient]:
    monkeypatch.setattr(_FakeClient, "own", {})
    monkeypatch.setattr(_FakeClient, "shared", {})
    monkeypatch.setattr(_FakeClient, "broken", set())
    monkeypatch.setattr(files_cli, "_Client", _FakeClient)
    return _FakeClient


def _sync(dest: Path) -> Any:
    return CliRunner().invoke(files_group, ["sync-skills", "--dest", str(dest), "--api-key", "k"])


def test_sync_copies_skills_and_your_own_replaces_a_shared_one(fake: type[_FakeClient], tmp_path: Path) -> None:
    fake.shared = {
        "skills/style/SKILL.md": b"shared style",
        "skills/style/extra.md": b"shared only",
        "skills/ops/SKILL.md": b"ops",
        "skills/ops/.keep": b"",
    }
    fake.own = {"skills/style/SKILL.md": b"my style", "skills/README.md": b"not a skill"}

    result = _sync(tmp_path)

    assert result.exit_code == 0, result.output
    assert (tmp_path / "style" / "SKILL.md").read_bytes() == b"my style"
    # Your skill replaces the shared one whole, so none of the shared copy's files come along.
    assert not (tmp_path / "style" / "extra.md").exists()
    assert (tmp_path / "ops" / "SKILL.md").read_bytes() == b"ops"
    assert not (tmp_path / "ops" / ".keep").exists()
    assert not (tmp_path / "README.md").exists()


def _listing(dest: Path) -> list[str]:
    return sorted(p.name for p in dest.iterdir() if p.name != files_cli._MANIFEST)


def test_a_resync_replaces_a_skill_s_old_files(fake: type[_FakeClient], tmp_path: Path) -> None:
    fake.own = {"skills/style/SKILL.md": b"old", "skills/style/stale.md": b"gone upstream"}
    assert _sync(tmp_path).exit_code == 0
    fake.own = {"skills/style/SKILL.md": b"new"}

    assert _sync(tmp_path).exit_code == 0

    assert sorted(p.name for p in (tmp_path / "style").iterdir()) == ["SKILL.md"]
    assert _listing(tmp_path) == ["style"]


def test_a_local_folder_sync_did_not_install_is_skipped_unless_overwrite(
    fake: type[_FakeClient], tmp_path: Path
) -> None:
    mine = tmp_path / "style"
    mine.mkdir()
    (mine / "SKILL.md").write_bytes(b"local only")
    fake.own = {"skills/style/SKILL.md": b"upstream"}

    result = _sync(tmp_path)

    assert result.exit_code == 0, result.output
    assert "skipped 1 local skill(s)" in result.output
    assert "style" in result.output
    assert (mine / "SKILL.md").read_bytes() == b"local only"

    result = CliRunner().invoke(files_group, ["sync-skills", "--dest", str(tmp_path), "--api-key", "k", "--overwrite"])

    assert result.exit_code == 0, result.output
    assert (mine / "SKILL.md").read_bytes() == b"upstream"


def test_an_installed_skill_edited_locally_is_skipped(fake: type[_FakeClient], tmp_path: Path) -> None:
    fake.own = {"skills/style/SKILL.md": b"v1"}
    assert _sync(tmp_path).exit_code == 0
    (tmp_path / "style" / "SKILL.md").write_bytes(b"my edit")
    fake.own = {"skills/style/SKILL.md": b"v2"}

    result = _sync(tmp_path)

    assert result.exit_code == 0, result.output
    assert "skipped 1 local skill(s)" in result.output
    assert (tmp_path / "style" / "SKILL.md").read_bytes() == b"my edit"


def test_a_personal_folder_without_a_skill_file_does_not_hide_a_shared_skill(
    fake: type[_FakeClient], tmp_path: Path
) -> None:
    fake.shared = {"skills/review/SKILL.md": b"shared review"}
    fake.own = {"skills/review/notes.md": b"my notes"}

    assert _sync(tmp_path).exit_code == 0

    assert (tmp_path / "review" / "SKILL.md").read_bytes() == b"shared review"
    assert not (tmp_path / "review" / "notes.md").exists()


def test_a_skill_removed_upstream_is_named_and_left_in_place(fake: type[_FakeClient], tmp_path: Path) -> None:
    fake.shared = {"skills/review/SKILL.md": b"shared review"}
    assert _sync(tmp_path).exit_code == 0
    fake.shared = {}

    result = _sync(tmp_path)

    assert result.exit_code == 0, result.output
    assert "synced 0 file(s)" in result.output
    assert "no longer in Otari Files, left in place: review" in result.output
    assert (tmp_path / "review" / "SKILL.md").read_bytes() == b"shared review"


def test_a_skill_that_fails_is_left_as_it_was_and_the_rest_still_sync(fake: type[_FakeClient], tmp_path: Path) -> None:
    fake.own = {"skills/broken/SKILL.md": b"the copy from last time"}
    assert _sync(tmp_path).exit_code == 0
    kept = tmp_path / "broken"
    fake.own = {
        "skills/broken/SKILL.md": b"new",
        "skills/broken/z-part.md": b"unreadable",
        "skills/fine/SKILL.md": b"fine",
    }
    fake.broken = {"skills/broken/z-part.md"}

    result = _sync(tmp_path)

    assert result.exit_code == 1
    assert "failed to sync skill broken" in result.output
    assert "1 skill(s) failed to sync: broken" in result.output
    assert (kept / "SKILL.md").read_bytes() == b"the copy from last time"
    assert not (kept / "z-part.md").exists()
    assert (tmp_path / "fine" / "SKILL.md").read_bytes() == b"fine"
    # No staging folder is left behind.
    assert _listing(tmp_path) == ["broken", "fine"]


@pytest.mark.parametrize(
    "path",
    ["skills/../escape/SKILL.md", "skills/ok/../../escape.md", "skills/ok/../../../tmp/x", "skills/../SKILL.md"],
)
def test_sync_refuses_a_path_that_climbs_out_of_the_folder(fake: type[_FakeClient], tmp_path: Path, path: str) -> None:
    dest = tmp_path / "skills-dest"
    fake.own = {path: b"x", "skills/ok/SKILL.md": b"ok"}

    result = _sync(dest)

    assert result.exit_code == 1
    assert "refusing to write outside" in result.output
    assert all(p.is_relative_to(dest) for p in tmp_path.rglob("*"))


def test_sync_needs_a_harness_or_a_destination(fake: type[_FakeClient]) -> None:
    result = CliRunner().invoke(files_group, ["sync-skills", "--api-key", "k"])
    assert result.exit_code == 2
    assert "--harness or --dest" in result.output


class _Response:
    def __init__(self, body: dict[str, Any]) -> None:
        self.status_code = 200
        self._body = body

    def json(self) -> dict[str, Any]:
        return self._body


def test_the_client_follows_every_page_of_a_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    pages: dict[str | None, dict[str, Any]] = {
        None: {"data": [{"path": "a.md"}], "has_more": True, "next_cursor": "a.md"},
        "a.md": {"data": [{"path": "b.md"}], "has_more": False, "next_cursor": None},
    }
    seen: list[dict[str, str]] = []

    def request(method: str, url: str, **kwargs: Any) -> _Response:
        params = dict(kwargs["params"])
        seen.append(params)
        return _Response(pages[params.get("cursor")])

    client = files_cli._Client("http://otari.test", "k")
    monkeypatch.setattr(client._client, "request", request)

    assert [entry["path"] for entry in client.tree("", shared=True)] == ["a.md", "b.md"]
    assert seen == [{"shared": "true"}, {"shared": "true", "cursor": "a.md"}]
