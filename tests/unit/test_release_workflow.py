"""The shell steps of the release workflows, run with bash as a GitHub runner runs them."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"

_BREAKING_NOTES = "- **BREAKING:** **ports:** Add a required port method\n"
_PLAIN_NOTES = "- **ports:** Add an optional port method\n"


def _run_step(
    name: str, cwd: Path, env: dict[str, str], *, workflow: str = "otari-release.yml"
) -> subprocess.CompletedProcess[str]:
    jobs = yaml.safe_load((_WORKFLOWS / workflow).read_text())["jobs"].values()
    script = next(step["run"] for job in jobs for step in job.get("steps", []) if step.get("name") == name)
    return subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=cwd,
        env={"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=repo,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
        capture_output=True,
        check=True,
    )


@pytest.mark.parametrize("version", ["0.7.0", "0.7.0-rc.1", "0.7.0-rc-1"])
def test_a_semver_version_is_accepted(tmp_path: Path, version: str) -> None:
    result = _run_step("Validate version format", tmp_path, {"VERSION": version})

    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    "version",
    [
        "v0.7.0",
        "0.7",
        "0.7.0-",
        "0.7.0-.",
        "0.7.0-rc.",
        "0.7.0-rc..1",
        "0.7.0\n",
        "0.7.0\nextra",
        "a[$(touch pwned)]\n0.7.0",
    ],
)
def test_a_version_that_is_not_exactly_semver_is_refused(tmp_path: Path, version: str) -> None:
    result = _run_step("Validate version format", tmp_path, {"VERSION": version})

    assert result.returncode == 1
    assert not (tmp_path / "pwned").exists()


def _check_version(tmp_path: Path, *, tags: list[str], version: str, notes: str) -> str | None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    for tag in tags:
        _git(repo, "commit", "--quiet", "--allow-empty", "--message", tag)
        _git(repo, "tag", tag)
    _git(repo, "commit", "--quiet", "--allow-empty", "--message", "an unreleased change")
    notes_path = tmp_path / "notes.md"
    notes_path.write_text(notes)
    output_path = tmp_path / "output"
    output_path.touch()

    result = _run_step(
        "Check the version against breaking changes",
        repo,
        {"VERSION": version, "NOTES": str(notes_path), "GITHUB_OUTPUT": str(output_path)},
    )

    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    return outputs.get("warning")


@pytest.mark.parametrize(
    ("tags", "version"),
    [
        (["v0.6.3"], "0.7.0"),
        (["v0.6.3"], "1.0.0"),
        (["v1.2.3"], "2.0.0"),
        (["v0.6.3", "v0.7.0-rc.1"], "0.7.0"),
    ],
)
def test_a_breaking_release_that_raises_the_version_has_no_warning(
    tmp_path: Path, tags: list[str], version: str
) -> None:
    assert _check_version(tmp_path, tags=tags, version=version, notes=_BREAKING_NOTES) is None


@pytest.mark.parametrize(
    ("tags", "version", "part"),
    [
        (["v0.6.3"], "0.6.4", "minor"),
        (["v1.2.3"], "1.3.0", "major"),
        (["v0.6.3", "v0.7.0-rc.1"], "0.6.4", "minor"),
    ],
)
def test_a_breaking_release_that_does_not_raise_the_version_has_a_warning(
    tmp_path: Path, tags: list[str], version: str, part: str
) -> None:
    warning = _check_version(tmp_path, tags=tags, version=version, notes=_BREAKING_NOTES)

    assert warning is not None
    assert f"raises the {part} version, but v{version} does not raise it over {tags[0]}" in warning


def test_a_release_without_a_breaking_change_has_no_warning(tmp_path: Path) -> None:
    assert _check_version(tmp_path, tags=["v0.6.3"], version="0.6.4", notes=_PLAIN_NOTES) is None


def test_the_version_is_not_evaluated_as_an_expression(tmp_path: Path) -> None:
    _check_version(tmp_path, tags=["v0.6.3"], version="a[$(touch pwned)]", notes=_BREAKING_NOTES)

    assert not (tmp_path / "repo" / "pwned").exists()


def _path_with(tmp_path: Path, command: str, script: str) -> str:
    """A PATH where ``command`` is ``script``."""
    stub = tmp_path / "bin" / command
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(f"#!/bin/sh\n{script}\n")
    stub.chmod(0o755)
    return f"{stub.parent}{os.pathsep}{os.environ['PATH']}"


def test_a_failed_changelog_run_prints_why(tmp_path: Path) -> None:
    path = _path_with(tmp_path, "uvx", 'echo "malformed tag" >&2; exit 2')

    result = _run_step("Regenerate CHANGELOG.md", tmp_path, {"PATH": path, "VERSION": "1.2.3"})

    assert result.returncode == 1
    assert "malformed tag" in result.stdout


@pytest.mark.parametrize(
    ("tag", "existing_draft", "flags"),
    [
        ("v1.2.0-rc.1", "", "--prerelease"),
        ("v1.2.0-rc.1", "true", "--prerelease"),
        ("v1.2.0", "", ""),
        ("v1.2.0", "true", ""),
    ],
)
def test_the_draft_of_a_prerelease_is_marked_as_one(tmp_path: Path, tag: str, existing_draft: str, flags: str) -> None:
    view = f"echo {existing_draft}" if existing_draft else 'echo "release not found"; exit 1'
    path = _path_with(
        tmp_path, "gh", f'case "$1 $2" in api*) exit 0 ;; "release view") {view} ;; *) echo "gh $*" ;; esac'
    )

    result = _run_step(
        "Create the tag and a draft Release",
        tmp_path,
        {"PATH": path, "TAG": tag, "VERSION": tag[1:], "SHA": "a" * 40, "GITHUB_REPOSITORY": "owner/repo"},
        workflow="otari-tag-release.yml",
    )

    verb = "edit" if existing_draft else "create"
    (call,) = [line for line in result.stdout.splitlines() if line.startswith("gh release")]
    assert call.startswith(f"gh release {verb} {tag} ")
    assert call.endswith(f"--notes-file /tmp/notes.md {flags}".rstrip())


@pytest.mark.parametrize(("tag", "flags"), [("v1.2.0-rc.1", "--prerelease --latest=false"), ("v1.2.0", "--latest")])
def test_only_a_final_release_becomes_the_latest(tmp_path: Path, tag: str, flags: str) -> None:
    path = _path_with(tmp_path, "gh", 'echo "gh $*"')

    result = _run_step(
        "Publish the draft Release",
        tmp_path,
        {"PATH": path, "TAG": tag, "GITHUB_REPOSITORY": "owner/repo"},
        workflow="otari-tag-release.yml",
    )

    assert result.stdout == f"gh release edit {tag} --repo owner/repo --draft=false {flags}\n"


def test_a_failed_pull_request_lookup_fails_the_labeling(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    for message in ("first", "second", "third"):
        _git(repo, "commit", "--quiet", "--allow-empty", "--message", message)
    _git(repo, "tag", "v1.0.0")
    # Only the first lookup fails, since a failed last one always ended the step.
    path = _path_with(tmp_path, "gh", f"[ -f {tmp_path}/called ] || {{ touch {tmp_path}/called; exit 1; }}; echo 7")

    result = _run_step(
        "Label merged PRs with the release tag",
        repo,
        {"PATH": path, "TAG": "v1.0.0", "GITHUB_REPOSITORY": "owner/repo"},
        workflow="otari-release-labels.yml",
    )

    assert result.returncode == 1
    assert "Labeling #7" not in result.stdout
