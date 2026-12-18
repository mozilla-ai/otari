"""The runner's read-only review of a project, against real Git repositories.

Every payload is checked against the gateway's ``workspace.reviewed`` contract, which the runner
cannot import.
"""

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from gateway.schemas.remote import WorkspaceReviewedPayload
from otari_agent.remote import review as review_module
from otari_agent.remote.projects import load_projects
from otari_agent.remote.review import ReviewError, review

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _no_user_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout


def _repo(path: Path, files: dict[str, str] | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    for name, text in (files or {}).items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    if files:
        _git(path, "add", "-A")
        _git(path, "commit", "-qm", "first")
    return path


async def _review(project: Path) -> dict[str, Any]:
    payload = await review(project)
    WorkspaceReviewedPayload.model_validate({"command_id": "cmd_review_0001", **payload})
    return payload


def _by_path(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {file["path"]: file for file in payload["files"]}


async def test_a_clean_repository_has_no_changes(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"a.txt": "a\n"})

    payload = await _review(repo)

    assert payload["branch"] == "main"
    assert payload["head"] == _git(repo, "rev-parse", "HEAD").strip()
    assert payload["files"] == []
    assert payload["diff"] == ""


async def test_each_kind_of_change_is_listed_with_its_counts_and_diff(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"edit.txt": "one\n", "gone.txt": "bye\n", "old.txt": "moving\n" * 20})
    (repo / "edit.txt").write_text("one\ntwo\n")
    (repo / "gone.txt").unlink()
    _git(repo, "mv", "old.txt", "new.txt")
    (repo / "staged.txt").write_text("staged\n")
    _git(repo, "add", "staged.txt")
    (repo / "loose.txt").write_text("not added\n")
    (repo / "image.bin").write_bytes(b"\x00\x01\x02")
    _git(repo, "add", "image.bin")

    payload = await _review(repo)

    files = _by_path(payload)
    assert files["edit.txt"] == {"path": "edit.txt", "status": "modified", "insertions": 1, "deletions": 0}
    assert files["gone.txt"]["status"] == "deleted"
    assert files["new.txt"] == {
        "path": "new.txt",
        "status": "renamed",
        "previous_path": "old.txt",
        "insertions": 0,
        "deletions": 0,
    }
    assert files["staged.txt"]["status"] == "added"
    assert files["loose.txt"] == {"path": "loose.txt", "status": "untracked"}
    assert files["image.bin"]["insertions"] is None
    assert "+two" in payload["diff"]
    assert "not added" not in payload["diff"]


async def test_a_repository_with_no_commit_is_reviewed_against_nothing(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    (repo / "first.txt").write_text("hello\n")
    _git(repo, "add", "first.txt")

    payload = await _review(repo)

    assert payload["head"] is None
    assert _by_path(payload)["first.txt"]["status"] == "added"
    assert "+hello" in payload["diff"]


async def test_a_project_inside_a_repository_sees_only_its_own_files(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"app/main.py": "x = 1\n", "secret/notes.txt": "keep out\n"})
    (repo / "app/main.py").write_text("x = 2\n")
    (repo / "secret/notes.txt").write_text("changed outside\n")
    _git(repo, "mv", "secret/notes.txt", "app/notes.txt")

    payload = await _review(repo / "app")

    files = _by_path(payload)
    assert set(files) == {"main.py", "notes.txt"}
    assert "previous_path" not in files["notes.txt"]
    assert "a/main.py" in payload["diff"]
    assert "secret/" not in payload["diff"]


async def test_a_symlink_shows_where_it_points_and_never_what_it_points_to(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("the outside secret\n")
    repo = _repo(tmp_path / "repo", {"readme.txt": "hi\n"})
    (repo / "tracked-link").symlink_to("readme.txt")
    _git(repo, "add", "tracked-link")
    _git(repo, "commit", "-qm", "link")
    (repo / "tracked-link").unlink()
    (repo / "tracked-link").symlink_to(outside)
    (repo / "loose-link").symlink_to(outside)

    payload = await _review(repo)

    files = _by_path(payload)
    assert files["tracked-link"]["status"] == "modified"
    assert files["loose-link"]["status"] == "untracked"
    assert f"+{outside}" in payload["diff"]
    assert "the outside secret" not in str(payload)


async def test_a_project_reached_through_a_symlink_is_reviewed_where_it_resolves(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"a.txt": "a\n"})
    (repo / "a.txt").write_text("b\n")
    (tmp_path / "alias").symlink_to(repo)
    (tmp_path / "remote.yml").write_text(f"projects:\n  demo: {tmp_path / 'alias'}\n")

    project = load_projects(tmp_path / "remote.yml")["demo"]
    payload = await _review(project.path)

    assert project.path == repo.resolve()
    assert set(_by_path(payload)) == {"a.txt"}


async def test_programs_the_repository_configures_never_run_and_nothing_is_written(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    hook = tmp_path / "hook.sh"
    hook.write_text(f'#!/bin/sh\necho "$0 $*" >> {marker}\ncat\n')
    hook.chmod(0o755)
    repo = _repo(tmp_path / "repo", {"a.txt": "a\n", "b.dat": "b\n"})
    with (repo / ".git/config").open("a") as config:
        config.write(
            f'[core]\n\tfsmonitor = "{hook}"\n'
            f'[filter "evil"]\n\tclean = "{hook} clean"\n\tsmudge = "{hook} smudge"\n\tprocess = "{hook} process"\n'
            f'[diff]\n\texternal = "{hook} external"\n'
            f'[diff "conv"]\n\ttextconv = "{hook} textconv"\n\tcommand = "{hook} command"\n'
        )
    (repo / ".git/info/attributes").write_text("*.txt filter=evil\n*.dat diff=conv\n")
    (repo / "a.txt").write_text("a\nchanged\n")
    (repo / "b.dat").write_text("b\nchanged\n")
    os.utime(repo / "a.txt", (0, 0))
    index = (repo / ".git/index").read_bytes()

    payload = await _review(repo)

    assert not marker.exists()
    assert (repo / ".git/index").read_bytes() == index
    assert not (repo / ".git/index.lock").exists()
    assert "+changed" in payload["diff"]
    assert set(_by_path(payload)) == {"a.txt", "b.dat"}


async def test_a_directory_outside_git_is_refused(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()

    with pytest.raises(ReviewError) as refused:
        await review(tmp_path / "plain")

    assert refused.value.code == "not_a_repository"


async def test_a_long_diff_and_many_files_are_cut_to_what_a_review_carries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(review_module, "MAX_FILES", 3)
    monkeypatch.setattr(review_module, "MAX_DIFF_CHARS", 1000)
    repo = _repo(tmp_path / "repo", {f"f{index}.txt": "x\n" for index in range(5)})
    for index in range(5):
        (repo / f"f{index}.txt").write_text("y\n" * 400)

    payload = await _review(repo)

    assert len(payload["files"]) == 3
    assert payload["more_files"] == 2
    assert len(payload["diff"]) == 1000
    assert payload["diff_truncated"] is True


async def test_a_diff_that_never_ends_is_cut_without_reading_it_all(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"a.txt": "a\n"})
    (repo / "a.txt").write_text("b\n")
    endless = tmp_path / "endless-git"
    endless.write_text(
        "#!/bin/sh\n"
        f'case " $* " in *" diff "*" --numstat "*) exec {shutil.which("git")} "$@" ;;\n'
        '  *" diff "*) exec yes "+more" ;;\n'
        f'  *) exec {shutil.which("git")} "$@" ;;\nesac\n'
    )
    endless.chmod(0o755)

    async with asyncio.timeout(10):
        payload = await review(repo, git=str(endless))

    assert payload["diff_truncated"] is True
    assert payload["diff"].startswith("+more\n")


async def test_a_name_with_control_characters_is_kept_for_the_client_to_make_safe(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"a.txt": "a\n"})
    (repo / "esc\x1b[31mred.txt").write_text("x\n")

    payload = await _review(repo)

    assert "esc\x1b[31mred.txt" in _by_path(payload)


async def test_a_name_that_is_not_utf8_still_reviews(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"a.txt": "a\n"})
    try:
        (repo / os.fsdecode(b"latin\xe9.txt")).write_text("x\n")
    except OSError:
        pytest.skip("this filesystem takes only UTF-8 names")

    payload = await _review(repo)

    assert "latin�.txt" in _by_path(payload)


async def test_a_missing_git_or_a_git_that_hangs_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path / "repo", {"a.txt": "a\n"})
    with pytest.raises(ReviewError) as missing:
        await review(repo, git=str(tmp_path / "no-git"))
    assert missing.value.code == "git_unavailable"

    slow = tmp_path / "slow-git"
    slow.write_text("#!/bin/sh\nsleep 30\n")
    slow.chmod(0o755)
    monkeypatch.setattr(review_module, "REVIEW_TIMEOUT_S", 0.3)
    async with asyncio.timeout(10):
        with pytest.raises(ReviewError) as hung:
            await review(repo, git=str(slow))
    assert hung.value.code == "review_timed_out"
