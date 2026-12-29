"""The dashboard workflow's lockfile check, run with bash as a GitHub runner runs it."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "otari-dashboard.yml"
_STEP = "Check the lockfile names only the pinned package manager"

_HEAD = """---
lockfileVersion: '9.0'

importers:

  .:
    configDependencies: {}
"""

_TAIL = """
packages:

  pnpm@12.4.0:
    resolution: {integrity: sha512-x}
"""


def _section(*entries: str) -> str:
    if not entries:
        return "    packageManagerDependencies: {}\n"
    body = "".join(f"      {entry}:\n        specifier: 12.4.0\n        version: 12.4.0\n" for entry in entries)
    return f"    packageManagerDependencies:\n{body}"


def _run(tmp_path: Path, lockfile: str, *, pinned: str = "pnpm@12.4.0") -> subprocess.CompletedProcess[str]:
    (tmp_path / "package.json").write_text(json.dumps({"packageManager": pinned}))
    (tmp_path / "pnpm-lock.yaml").write_text(lockfile)
    steps = yaml.safe_load(_WORKFLOW.read_text())["jobs"]["dashboard"]["steps"]
    script = next(step["run"] for step in steps if step.get("name") == _STEP)
    return subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_the_pinned_manager_alone_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, _HEAD + _section("pnpm") + _TAIL)

    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    "section",
    [
        pytest.param(_section(), id="empty-section"),
        pytest.param("", id="no-section"),
    ],
)
def test_a_lockfile_that_records_no_manager_passes(tmp_path: Path, section: str) -> None:
    result = _run(tmp_path, _HEAD + section + _TAIL)

    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    "section",
    [
        pytest.param(_section("'@pnpm/exe'", "pnpm"), id="exe-alongside-pnpm"),
        pytest.param(_section("'@pnpm/exe'"), id="exe-alone"),
    ],
)
def test_the_standalone_exe_entry_fails_and_names_the_fix(tmp_path: Path, section: str) -> None:
    result = _run(tmp_path, _HEAD + section + _TAIL)

    assert result.returncode == 1
    assert "@pnpm/exe" in result.stdout
    assert "packageManagerDependencies" in result.stdout


def test_a_different_pin_is_read_from_package_json(tmp_path: Path) -> None:
    lockfile = _HEAD + _section("pnpm") + _TAIL

    assert _run(tmp_path, lockfile, pinned="pnpm@12.5.0").returncode == 0
    assert _run(tmp_path, lockfile, pinned="@pnpm/exe@12.4.0").returncode == 1
